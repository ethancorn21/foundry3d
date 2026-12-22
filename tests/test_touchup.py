import base64
import io
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import build_glb
from foundry3d import touchup
from foundry3d.finish_mesh import FinishSettings, scene_spec
from foundry3d.materials import MATERIALS, list_materials, resolve_material
from foundry3d.pipeline import Foundry
from foundry3d.web.server import FINISHED, make_server
from test_web import fetch

sys.path.insert(0, str(Path(touchup.__file__).parent / 'blender'))
import touchup_math as tm

FRONT = {'position': [0.0, 0.0, 5.0], 'target': [0.0, 0.0, 0.0], 'up': [0.0, 1.0, 0.0], 'fov': 30.0, 'aspect': 1.0}


def plane(side=41, reach=1.0, normal=(0.0, -1.0, 0.0)):
    xs, zs = np.meshgrid(np.linspace(-reach, reach, side), np.linspace(-reach, reach, side))
    spots = np.stack([xs.ravel(), np.zeros(xs.size), zs.ravel()], axis=-1).astype(np.float32)
    return spots, np.tile(np.asarray(normal, dtype=np.float32), (len(spots), 1))


def full_view(camera=FRONT, resolution=64):
    return tm.touchup_camera(camera, (0.0, 0.0, 1.0, 1.0), resolution)


def red_crop(resolution=64):
    picture = np.zeros((resolution, resolution, 4), dtype=np.float32)
    picture[...] = (1.0, 0.0, 0.0, 1.0)
    return picture


def projected(spots, wnorm, camera, depth=5.0, mask=None, resolution=64):
    brush = np.ones((resolution, resolution), dtype=np.float32) if mask is None else mask
    return tm.project_perspective(spots, wnorm, camera, np.full((resolution, resolution), depth, dtype=np.float32), red_crop(resolution), brush)


def everywhere(projection, count):
    weight = np.zeros(count, dtype=np.float32)
    weight[projection.index] = projection.weight
    return weight


def test_three_and_blender_axes_round_trip():
    points = np.random.default_rng(3).normal(size=(50, 3))
    assert np.allclose(tm.blender_to_three(tm.three_to_blender(points)), points)
    assert np.allclose(tm.three_to_blender([1.0, 2.0, 3.0]), [1.0, -3.0, 2.0])
    assert np.allclose(tm.three_to_blender([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])


def test_camera_basis_is_right_handed_and_orthonormal():
    right, up, forward = tm.blender_camera_basis([3.0, -4.0, 2.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0])
    for axis in (right, up, forward):
        assert math.isclose(np.linalg.norm(axis), 1.0, abs_tol=1e-9)
    assert abs(right @ up) < 1e-9 and abs(right @ forward) < 1e-9 and abs(up @ forward) < 1e-9
    assert np.allclose(np.cross(right, up), -forward) and up[2] > 0
    straight = tm.blender_camera_basis([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    assert all(np.isfinite(axis).all() for axis in straight)


def test_crop_box_is_square_in_pixels_padded_and_inside_the_view():
    mask = np.zeros((300, 480), dtype=np.float32)
    mask[100:140, 200:260] = 1.0
    u0, v0, u1, v1 = tm.mask_crop_box(mask)
    assert math.isclose((u1 - u0) * 480, (v1 - v0) * 300, rel_tol=1e-9)
    assert u0 * 480 < 200 and u1 * 480 > 260 and v0 * 300 < 100 and v1 * 300 > 140
    assert 0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0
    dot = np.zeros((300, 480), dtype=np.float32)
    dot[5:7, 470:472] = 1.0
    u0, v0, u1, v1 = tm.mask_crop_box(dot)
    assert math.isclose(v1 - v0, 0.22, rel_tol=1e-9) and u1 == pytest.approx(1.0) and v0 == pytest.approx(0.0)
    wide = np.zeros((300, 480), dtype=np.float32)
    wide[140:160, :] = 1.0
    u0, v0, u1, v1 = tm.mask_crop_box(wide)
    assert (v0, v1) == pytest.approx((0.0, 1.0)) and math.isclose((u1 - u0) * 480, 300, rel_tol=1e-9)
    with pytest.raises(ValueError):
        tm.mask_crop_box(np.zeros((10, 10)))


def test_subfrustum_maps_the_crop_onto_the_whole_close_up():
    rng = np.random.default_rng(7)
    camera = {**FRONT, 'position': [1.2, 0.8, 4.0], 'target': [0.1, -0.2, 0.0], 'aspect': 1.6, 'fov': 38.0}
    mask = np.zeros((200, 320), dtype=np.float32)
    mask[60:90, 150:210] = 1.0
    crop = tm.mask_crop_box(mask, aspect=camera['aspect'])
    whole = tm.touchup_camera(camera, (0.0, 0.0, 1.0, 1.0), 1024)
    whole['tan_x'], whole['tan_y'] = math.tan(math.radians(camera['fov']) / 2) * camera['aspect'], math.tan(math.radians(camera['fov']) / 2)
    whole['shift_x'] = whole['shift_y'] = 0.0
    close = tm.touchup_camera(camera, crop, 1024)
    points = rng.uniform(-0.6, 0.6, size=(200, 3))
    big_u, big_v, _ = tm.image_coords(points, whole)
    u, v, _ = tm.image_coords(points, close)
    u0, v0, u1, v1 = crop
    assert np.allclose(u, (big_u - u0) / (u1 - u0), atol=1e-4) and np.allclose(v, (big_v - v0) / (v1 - v0), atol=1e-4)
    params = tm.subfrustum_params(camera['fov'], camera['aspect'], crop)
    assert math.isclose(params['tan_x'], params['tan_y']) and params['fov_y_rad'] < math.radians(camera['fov'])
    lens = tm.lens_settings(params)
    assert math.isclose(2 * math.atan(lens['sensor_width'] / (2 * lens['lens'])), params['fov_y_rad'], rel_tol=1e-9)


def test_centred_crop_has_no_shift_and_offset_crop_shifts_toward_it():
    params = tm.subfrustum_params(30.0, 1.0, (0.25, 0.25, 0.75, 0.75))
    assert params['shift_x'] == pytest.approx(0.0) and params['shift_y'] == pytest.approx(0.0)
    assert params['tan_x'] == pytest.approx(0.5 * math.tan(math.radians(15)))
    top_right = tm.subfrustum_params(30.0, 1.0, (0.5, 0.0, 1.0, 0.5))
    assert top_right['shift_x'] == pytest.approx(0.5) and top_right['shift_y'] == pytest.approx(0.5)


def test_resampled_mask_feathers_inward_and_never_leaks_outside_the_stroke():
    mask = np.zeros((200, 200), dtype=np.float32)
    mask[50:150, 50:150] = 1.0
    crop = (0.0, 0.0, 1.0, 1.0)
    weight = tm.resample_mask_to_crop(mask, crop, resolution=400, feather_px=18)
    assert weight.shape == (400, 400) and weight.dtype == np.float32
    assert weight.min() >= 0.0 and weight.max() <= 1.0
    outside = np.ones((400, 400), dtype=bool)
    outside[100:300, 100:300] = False
    assert weight[outside].max() == 0.0
    assert weight[200, 200] == pytest.approx(1.0) and 0.0 < weight[200, 103] < 0.5 and weight[200, 99] == 0.0
    assert np.all(np.diff(weight[200, 100:200]) >= -1e-6)
    thin = np.zeros((200, 200), dtype=np.float32)
    thin[99:102, 20:180] = 1.0
    kept = tm.resample_mask_to_crop(thin, crop, resolution=200, feather_px=18)
    assert kept.max() > 0.5 and kept[:90].max() == 0.0 and kept[112:].max() == 0.0


def test_resampled_mask_reads_the_cropped_window_only():
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[:, :50] = 1.0
    right = tm.resample_mask_to_crop(mask, (0.5, 0.0, 1.0, 0.5), resolution=64, feather_px=4)
    left = tm.resample_mask_to_crop(mask, (0.0, 0.0, 0.5, 0.5), resolution=64, feather_px=4)
    assert right.max() == 0.0 and left[32, 32] == pytest.approx(1.0)


def test_projection_updates_only_brushed_texels():
    spots, wnorm = plane()
    camera = full_view()
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[:, :28] = 1.0
    seen = projected(spots, wnorm, camera, mask=mask)
    base = np.full((len(spots), 3), 0.25, dtype=np.float32)
    colour, touched = tm.blended(base, seen)
    u = 0.5 + spots[:, 0] / 5.0 / (2 * camera['tan_x'])
    left, right = u < 0.4, u > 0.45
    assert touched > 0 and np.all(colour[left & (np.abs(spots[:, 2]) < 0.8)][:, 0] > 0.9)
    assert np.array_equal(colour[right], base[right])
    assert np.all(everywhere(seen, len(spots))[right] == 0.0)


def test_projection_rejects_back_faces_and_occluded_texels():
    spots, wnorm = plane()
    camera = full_view()
    assert projected(spots, -wnorm, camera).weight.max() == 0.0
    assert projected(spots, wnorm, camera, depth=4.0).weight.max() == 0.0
    assert projected(spots, wnorm, camera, depth=5.0).weight.max() > 0.9
    middle = (np.abs(spots[:, 0]) < 0.06) & (np.abs(spots[:, 2]) < 0.06)
    grazing = np.tile(tm.rm.unit(np.array([[1.0, -0.05, 0.0]], dtype=np.float32)), (int(middle.sum()), 1))
    tilted = np.tile(tm.rm.unit(np.array([[1.0, -0.33, 0.0]], dtype=np.float32)), (int(middle.sum()), 1))
    assert projected(spots[middle], tilted, camera).weight.min() > 0.95
    assert middle.sum() >= 4 and projected(spots[middle], grazing, camera).weight.max() == 0.0
    cut = red_crop()
    cut[..., 3] = 0.0
    hidden = tm.project_perspective(spots, wnorm, camera, np.full((64, 64), 5.0, dtype=np.float32), cut, np.ones((64, 64), dtype=np.float32))
    assert hidden.weight.max() == 0.0


def test_projection_feathers_smoothly_toward_the_frustum_edge():
    camera = full_view()
    edge = 5.0 * 2 * camera['tan_x'] * 0.5
    xs = np.linspace(0.0, edge * 0.999, 2000)
    spots = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=-1).astype(np.float32)
    wnorm = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float32), (len(xs), 1))
    weight = everywhere(projected(spots, wnorm, camera), len(xs))
    assert weight[0] > 0.99 and weight[-1] < 0.05
    assert np.all(np.diff(weight) <= 1e-6) and np.max(np.abs(np.diff(weight))) < 0.05


def test_projection_ignores_points_behind_the_camera():
    camera = full_view()
    spots = np.array([[0.0, -6.0, 0.0], [0.0, -5.0, 0.0]], dtype=np.float32)
    wnorm = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    assert len(projected(spots, wnorm, camera).index) == 0


def test_reprojection_error_is_zero_for_points_on_their_pixel_centres():
    camera = full_view(resolution=16)
    rows, columns = np.mgrid[:16, :16]
    u, v = (columns + 0.5) / 16, (rows + 0.5) / 16
    x = (u - 0.5) * 2 * camera['tan_x'] * 5.0
    z = (0.5 - v) * 2 * camera['tan_y'] * 5.0
    positions = np.stack([x, np.zeros_like(x), z], axis=-1)
    assert tm.reprojection_error(positions, np.ones((16, 16), dtype=bool), camera) < 1e-3
    assert tm.reprojection_error(positions + np.array([0.3, 0.0, 0.0]), np.ones((16, 16), dtype=bool), camera) > 1.0


def test_glass_is_a_real_clear_preset():
    glass = resolve_material('Glass')
    assert glass.name == 'glass' and glass.transmission == 0.92 and glass.ior == 1.5 and glass.metallic == 0.0
    assert all(MATERIALS[name].transmission == 0.0 and MATERIALS[name].ior == 1.45 for name in MATERIALS if name != 'glass')
    listed = {entry['name']: entry for entry in list_materials()}
    assert listed['glass']['transmission'] == 0.92 and listed['bronze']['transmission'] == 0.0
    assert [entry['name'] for entry in list_materials()][:4] == ['native', 'bronze', 'marble', 'terracotta']
    look = scene_spec(FinishSettings(material='glass'), Path('raw.glb'), 'vase', Path('out'), '', None)['look']
    assert look['transmission'] == 0.92 and look['ior'] == 1.5
    plain = scene_spec(FinishSettings(material='marble'), Path('raw.glb'), 'vase', Path('out'), '', None)['look']
    assert plain['transmission'] == 0.0


def test_edit_prompt_leads_with_the_wish_or_sharpens_without_one():
    said = touchup.edit_prompt(' crisp etched glass keys. ', 'an ornate laptop')
    assert said.startswith('crisp etched glass keys. Macro studio product photograph of an ornate laptop') and 'preserve exact surrounding layout and perspective' in said
    assert touchup.edit_prompt('', 'an ornate laptop') == touchup.sharpen_prompt('an ornate laptop')


def png_of(alpha, mode='RGBA'):
    out = io.BytesIO()
    picture = np.zeros(alpha.shape + (4,), dtype=np.uint8)
    picture[..., :3] = 255
    picture[..., 3] = alpha
    Image.fromarray(picture, 'RGBA').convert(mode).save(out, 'PNG')
    return out.getvalue()


def stroke(wide=400, tall=300):
    alpha = np.zeros((tall, wide), dtype=np.uint8)
    yy, xx = np.mgrid[:tall, :wide]
    alpha[(xx - wide / 2) ** 2 + (yy - tall / 2) ** 2 < 40 ** 2] = 255
    return alpha


def data_url(png):
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def test_brush_masks_are_read_from_alpha_and_refused_when_empty():
    mask = touchup.brush_mask(png_of(stroke()))
    assert mask.shape == (300, 400) and mask.max() == 1.0 and mask[0, 0] == 0.0
    with pytest.raises(ValueError):
        touchup.brush_mask(png_of(np.zeros((300, 400), dtype=np.uint8)))
    with pytest.raises(ValueError):
        touchup.mask_png('data:image/jpeg;base64,AAAA')
    with pytest.raises(ValueError):
        touchup.mask_png('data:image/png;base64,***')
    with pytest.raises(ValueError):
        touchup.checked_mask(png_of(stroke()), touchup.camera_state({**FRONT, 'aspect': 2.0}))
    for broken in ({**FRONT, 'fov': 0}, {**FRONT, 'position': [0, 0]}, {**FRONT, 'target': FRONT['position']}, {**FRONT, 'aspect': float('nan')}, None):
        with pytest.raises((ValueError, TypeError)):
            touchup.camera_state(broken)


class FakeTouchup:
    def __init__(self):
        self.calls = []

    def __call__(self, config, mode, spec, scratch, log):
        self.calls.append((mode, json.loads(json.dumps(spec))))
        return self.capture(spec) if mode == 'capture' else self.project(spec)

    def capture(self, spec):
        side, folder = spec['resolution'], Path(spec['scratch'])
        mask = np.load(spec['mask'])
        crop = tm.mask_crop_box(mask, aspect=spec['camera']['aspect'])
        albedo = np.zeros((side, side, 4), dtype=np.uint8)
        albedo[side // 8: 7 * side // 8, side // 8: 7 * side // 8] = (150, 110, 60, 255)
        Image.fromarray(albedo, 'RGBA').save(folder / 'crop_albedo.png')
        np.save(folder / 'crop_depth.npy', np.full((side, side), 5.0, dtype=np.float32))
        np.save(folder / 'crop_mask.npy', tm.resample_mask_to_crop(mask, crop, side, spec['feather']))
        camera = tm.touchup_camera(spec['camera'], crop, side)
        Path(spec['report']).write_text(json.dumps({'camera': camera, 'crop': list(crop), 'resolution': side}))
        return []

    def project(self, spec):
        self.sharp = Image.open(spec['sharp']).size
        out, name = Path(spec['out']), spec['name']
        build_glb(out / f'{name}.glb')
        Image.new('RGB', (8, 8), (250, 10, 200)).save(out / f'{name}_basecolor.jpg')
        Path(spec['views']).mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (32, 32), (250, 10, 200)).save(Path(spec['views']) / f'{name}_quarter.jpg')
        Path(spec['report']).write_text(json.dumps({'textureSize': 2048, 'covered': 900, 'touched': 321, 'textures': {'colour': f'{name}_basecolor.jpg'}, 'views': [f'{name}_quarter.jpg'], 'device': 'CPU'}))
        return []


@pytest.fixture
def touching(ready, monkeypatch, tmp_path):
    (tmp_path / 'blender').write_text('')
    fake = FakeTouchup()
    monkeypatch.setattr(touchup, 'run_blender', fake)
    server, app = make_server(ready, '127.0.0.1', 0, foundry_factory=lambda on_log: Foundry(ready, on_log=on_log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}', fake, ready
    server.shutdown()
    server.server_close()


def settled(base, ident, wanted):
    for _ in range(600):
        job = json.loads(fetch(f'{base}/api/jobs/{ident}')[2])
        if job['status'] in wanted:
            return job
        time.sleep(0.05)
    raise AssertionError(f'job never reached {wanted}')


def made_asset(base, prompt='a brass desk lamp'):
    job = settled(base, json.loads(fetch(base + '/api/jobs', {'prompt': prompt})[2])['id'], FINISHED)
    assert job['status'] == 'done'
    return job['asset']['name']


def edits(fake_comfy):
    return [graph for graph in fake_comfy.prompts if graph.get('save_sharp', {}).get('inputs', {}).get('filename_prefix', '').startswith('foundry3d/touchup_')]


def asking(name, prompt='crisp etched glass keys', mask=None, camera=None):
    return {'camera': camera or {**FRONT, 'aspect': 400 / 300}, 'mask': data_url(mask or png_of(stroke())), 'prompt': prompt}


def test_touchup_previews_retries_and_applies(touching, fake_comfy):
    base, blender, config = touching
    name = made_asset(base)
    status, _, body = fetch(f'{base}/api/assets/{name}/touchup', asking(name))
    assert status == 202
    job = json.loads(body)
    ident = job['id']
    assert job['kind'] == 'touchup' and job['asset_name'] == name and [stage['key'] for stage in job['stages']] == ['capture', 'synthesize', 'apply']
    job = settled(base, ident, ('awaiting_approval', 'failed'))
    assert job['status'] == 'awaiting_approval' and job['error'] is None, job['error']
    assert job['touchup_preview'] == f'/api/jobs/{ident}/reference?v=1' and job['touchup_before'].startswith(f'/api/jobs/{ident}/before')
    status, headers, png = fetch(base + job['touchup_preview'])
    assert status == 200 and headers['Content-Type'] == 'image/png' and Image.open(io.BytesIO(png)).size == (1024, 1024)
    assert fetch(base + job['touchup_before'])[0] == 200
    assert [mode for mode, _ in blender.calls] == ['capture']
    sent = edits(fake_comfy)
    assert len(sent) == 1 and sent[0]['words']['inputs']['prompt'].startswith('crisp etched glass keys. Macro studio product photograph of a brass desk lamp')
    assert sent[0]['noise']['inputs']['noise_seed'] == 42 and fake_comfy.problems == []
    scratch = Path(blender.calls[0][1]['scratch'])
    preview = np.asarray(Image.open(scratch / 'preview.png').convert('RGB'), dtype=np.int16)
    before = np.asarray(Image.open(scratch / 'before.png').convert('RGB'), dtype=np.int16)
    weight = np.load(scratch / 'crop_mask.npy')
    assert np.array_equal(preview[weight == 0], before[weight == 0]) and np.abs(preview[weight > 0.99] - before[weight > 0.99]).max() > 0

    status, _, body = fetch(f'{base}/api/jobs/{ident}/retry', {})
    assert status == 200
    job = settled(base, ident, ('awaiting_approval', 'failed'))
    assert job['status'] == 'awaiting_approval' and job['touchup_preview'] == f'/api/jobs/{ident}/reference?v=2'
    assert [mode for mode, _ in blender.calls] == ['capture'] and edits(fake_comfy)[-1]['noise']['inputs']['noise_seed'] == 43

    status, _, body = fetch(f'{base}/api/jobs/{ident}/approve', {})
    assert status == 200 and json.loads(body)['approved'] is True
    job = settled(base, ident, FINISHED)
    assert job['status'] == 'done' and job['error'] is None, job['error']
    assert [mode for mode, _ in blender.calls] == ['capture', 'project'] and blender.sharp == (1024, 1024)
    asset = job['asset']
    assert asset['name'] == name and asset['revision'] > 0 and asset['glb'] == f'/files/{name}/{name}.glb' and asset['views']['quarter'] == f'/files/{name}/views/{name}_quarter.jpg'
    assert fetch(base + asset['glb'])[0] == 200 and fetch(base + asset['glb'] + '?v=' + str(asset['revision']))[0] == 200
    assert fetch(base + asset['glb'] + '?v=1&download=1')[1]['Content-Disposition'].startswith('attachment')
    manifest = json.loads((Path(config.output_dir) / name / 'asset.json').read_text())
    assert len(manifest['touchups']) == 1 and manifest['touchups'][0]['texels'] == 321 and manifest['touchups'][0]['seed'] == 43 and manifest['touchups'][0]['prompt'] == 'crisp etched glass keys'
    assert manifest['qa_report']['touchups'][0]['texels'] == 321
    assert not scratch.exists() and fetch(f'{base}/api/jobs/{ident}/reference')[0] == 404
    assert fetch(f'{base}/api/jobs/{ident}/approve', {})[0] == 409 and fetch(f'{base}/api/jobs/{ident}/retry', {})[0] == 409
    assert json.loads(fetch(f'{base}/api/assets/{name}')[2])['revision'] == asset['revision']


def test_touchup_without_words_sharpens_the_existing_detail(touching, fake_comfy):
    base, blender, _ = touching
    name = made_asset(base, 'a carved jade box')
    ident = json.loads(fetch(f'{base}/api/assets/{name}/touchup', asking(name, prompt='  '))[2])['id']
    assert settled(base, ident, ('awaiting_approval', 'failed'))['status'] == 'awaiting_approval'
    assert edits(fake_comfy)[-1]['words']['inputs']['prompt'] == touchup.sharpen_prompt('a carved jade box')


def test_a_waiting_touchup_can_be_cancelled_and_leaves_no_scratch(touching, fake_comfy):
    base, blender, config = touching
    name = made_asset(base)
    before = (Path(config.output_dir) / name / f'{name}_basecolor.jpg').read_bytes()
    ident = json.loads(fetch(f'{base}/api/assets/{name}/touchup', asking(name))[2])['id']
    settled(base, ident, ('awaiting_approval',))
    scratch = Path(blender.calls[0][1]['scratch'])
    assert scratch.is_dir()
    status, _, body = fetch(f'{base}/api/jobs/{ident}/cancel', {})
    assert status == 200 and json.loads(body)['status'] == 'cancelled'
    assert not scratch.exists() and fetch(f'{base}/api/jobs/{ident}/reference')[0] == 404 and fetch(f'{base}/api/jobs/{ident}/before')[0] == 404
    assert [mode for mode, _ in blender.calls] == ['capture']
    assert (Path(config.output_dir) / name / f'{name}_basecolor.jpg').read_bytes() == before


def test_bad_touchup_requests_are_refused(touching):
    base, blender, _ = touching
    name = made_asset(base)
    route = f'{base}/api/assets/{name}/touchup'
    assert fetch(route, asking(name, mask=png_of(np.zeros((300, 400), dtype=np.uint8))))[0] == 400
    assert fetch(route, {**asking(name), 'mask': 'data:image/png;base64,AAAA'})[0] == 400
    assert fetch(route, {**asking(name), 'mask': None})[0] == 400
    assert fetch(route, {**asking(name), 'camera': None})[0] == 400
    assert fetch(route, asking(name, camera={**FRONT, 'aspect': 2.5}))[0] == 400
    assert fetch(route, {**asking(name), 'prompt': 'x' * 500})[0] == 400
    assert fetch(route, {**asking(name), 'seed': 'abc'})[0] == 400
    assert fetch(f'{base}/api/assets/no-such-thing/touchup', asking(name))[0] == 404
    assert fetch(route, asking(name), {'Origin': 'https://elsewhere.example'})[0] == 403
    assert blender.calls == []


def test_brushing_the_empty_background_fails_the_job_cleanly(touching, monkeypatch):
    base, blender, _ = touching
    name = made_asset(base)
    original = blender.capture

    def empty(spec):
        original(spec)
        Image.new('RGBA', (spec['resolution'], spec['resolution']), (0, 0, 0, 0)).save(Path(spec['scratch']) / 'crop_albedo.png')
        return []

    monkeypatch.setattr(blender, 'capture', empty)
    ident = json.loads(fetch(f'{base}/api/assets/{name}/touchup', asking(name))[2])['id']
    job = settled(base, ident, FINISHED)
    assert job['status'] == 'failed' and 'paint over the object' in job['error'] and not Path(blender.calls[0][1]['scratch']).exists()
    assert [stage['status'] for stage in job['stages']] == ['failed', 'pending', 'pending']


def test_touchup_needs_blender(ready, tmp_path):
    with pytest.raises(touchup.ConfigError):
        touchup.capture_touchup(ready, tmp_path, FRONT, png_of(stroke(64, 64)), tmp_path / 'scratch')
