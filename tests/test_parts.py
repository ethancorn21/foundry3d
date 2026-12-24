import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import build_glb, fake_finish
from foundry3d import parts
from foundry3d.comfy import gpu_environment
from foundry3d.config import Config
from foundry3d.inspect_glb import read_glb
from foundry3d.pipeline import Foundry, GenerateOptions
from foundry3d.web.server import FINISHED, make_server
from test_touchup import FRONT, data_url, made_asset, png_of, settled, stroke
from test_web import fetch

sys.path.insert(0, str(Path(parts.__file__).parent / 'blender'))
import part_math as pm

FACE_ON = {'anchor': [0.2, -0.35, 0.5], 'normal': [0.0, -1.0, 0.0], 'right': [1.0, 0.0, 0.0], 'up': [0.0, 0.0, 1.0], 'span_u': 0.2, 'span_v': 0.3}


def slab(wide=2.0, deep=0.3, tall=3.0, plate_back=True, count=2000, seed=4):
    rng = np.random.default_rng(seed)
    plate = rng.uniform((-wide / 2, 0.0, -tall / 2), (wide / 2, deep * 0.3, tall / 2), size=(count, 3))
    knob = rng.uniform((-wide / 8, deep * 0.3, -tall / 8), (wide / 8, deep, tall / 8), size=(count // 4, 3))
    points = np.concatenate([plate, knob])
    if not plate_back:
        return points
    points[:, 1] = deep - points[:, 1]
    return points


def flat_hits(normal=(0.0, -1.0, 0.0), count=400):
    xs, zs = np.meshgrid(np.linspace(-0.2, 0.2, 20), np.linspace(0.1, 0.5, count // 20))
    points = np.stack([xs.ravel(), np.zeros(xs.size), zs.ravel()], axis=-1)
    return points, np.tile(np.asarray(normal, dtype=np.float64), (len(points), 1)), np.tile((0.0, 1.0, 0.0), (len(points), 1))


def test_viewer_rays_leave_the_camera_through_each_pixel():
    camera = {**FRONT, 'aspect': 2.0, 'fov': 40.0}
    rows, columns = np.array([50, 0, 99]), np.array([100, 0, 199])
    origins, directions = pm.view_rays(camera, rows, columns, (100, 200))
    assert np.allclose(origins, (0.0, -5.0, 0.0)) and np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert directions[0] == pytest.approx((0.005 * math.tan(math.radians(20)) * 2.0 / 1.0, 1.0, -0.01 * math.tan(math.radians(20))), abs=2e-3)
    corner = directions[1]
    assert corner[0] < 0 and corner[2] > 0 and math.isclose(corner[2] / corner[1], math.tan(math.radians(20)) * 0.99, rel_tol=0.01)
    assert math.isclose(-corner[0] / corner[1], math.tan(math.radians(20)) * 2.0 * (1 - 1 / 200), rel_tol=0.01)


def test_brushed_pixels_are_thinned_evenly():
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[10:90, 10:90] = 1.0
    rows, columns = pm.brushed_pixels(mask, most=500)
    assert len(rows) == 500 and rows.min() >= 10 and columns.max() < 90 and len(set(rows.tolist())) > 60


def test_a_flat_brushed_patch_gives_a_centred_anchor_and_its_physical_span():
    points, normals, directions = flat_hits()
    anchor = pm.surface_anchor(points, normals, directions, (1.0, 0.0, 0.0))
    assert anchor['anchor'] == pytest.approx((0.0, 0.0, 0.3), abs=0.02)
    assert anchor['normal'] == pytest.approx((0.0, -1.0, 0.0)) and anchor['right'] == pytest.approx((1.0, 0.0, 0.0)) and anchor['up'] == pytest.approx((0.0, 0.0, 1.0))
    assert anchor['span_u'] == pytest.approx(0.36, abs=0.02) and anchor['span_v'] == pytest.approx(0.36, abs=0.02) and anchor['flatness'] == pytest.approx(1.0)
    flipped = pm.surface_anchor(points, -normals, directions, (1.0, 0.0, 0.0))
    assert flipped['normal'] == pytest.approx((0.0, -1.0, 0.0))
    with pytest.raises(ValueError):
        pm.surface_anchor(points[:5], normals[:5], directions[:5], (1.0, 0.0, 0.0))


def test_the_mount_basis_is_a_proper_rotation_for_any_surface():
    rng = np.random.default_rng(9)
    for _ in range(20):
        normal = pm.unit(rng.normal(size=3))
        right, up = pm.tangent_axes(normal, rng.normal(size=3))
        basis = pm.mount_basis(normal, right, up)
        assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-9) and math.isclose(np.linalg.det(basis), 1.0, abs_tol=1e-9)
        assert np.allclose(basis @ (0.0, 1.0, 0.0), -normal)


def test_the_flat_mounting_plate_ends_up_against_the_surface():
    assert not pm.mount_flip(slab(plate_back=True))
    assert pm.mount_flip(slab(plate_back=False))


def test_part_scale_keeps_its_shape_and_stays_sensible():
    assert pm.fit_scale(2.0, 3.0, 0.2, 0.3, 1.0) == pytest.approx(0.1)
    assert pm.fit_scale(2.0, 3.0, 0.6, 0.3, 1.0) == pytest.approx(0.1)
    assert pm.fit_scale(2.0, 3.0, 0.001, 0.001, 1.0) * 3.0 == pytest.approx(pm.SMALLEST)
    assert pm.fit_scale(2.0, 3.0, 9.0, 9.0, 1.0) * 3.0 == pytest.approx(pm.LARGEST)
    assert pm.fit_scale(2.0, 3.0, 9.0, 9.0, 0.2) * 3.0 == pytest.approx(pm.LARGEST * 0.2)


def test_the_part_seats_flush_into_the_brushed_spot():
    points = slab(plate_back=True)
    matrix, fit = pm.mount_matrix(points, FACE_ON, 1.0)
    placed = pm.moved(points, matrix)
    assert not fit['flipped'] and fit['scale'] == pytest.approx(0.1, rel=0.01)
    assert np.ptp(placed[:, 0]) == pytest.approx(0.2, rel=0.01) and np.ptp(placed[:, 2]) == pytest.approx(0.3, rel=0.01)
    assert (placed[:, 0].min() + placed[:, 0].max()) / 2 == pytest.approx(0.2, abs=1e-6) and (placed[:, 2].min() + placed[:, 2].max()) / 2 == pytest.approx(0.5, abs=1e-6)
    back = np.percentile(placed[:, 1], pm.MOUNT_PERCENTILE)
    assert back == pytest.approx(-0.35 + pm.EMBED, abs=1e-6) and placed[:, 1].min() < -0.35
    turned = slab(plate_back=False)
    matrix, fit = pm.mount_matrix(turned, FACE_ON, 1.0)
    placed = pm.moved(turned, matrix)
    assert fit['flipped'] and np.percentile(placed[:, 1], pm.MOUNT_PERCENTILE) == pytest.approx(-0.35 + pm.EMBED, abs=1e-6)
    assert placed[:, 1].min() == pytest.approx(-0.35 + pm.EMBED - 0.03, abs=0.005)


def test_a_part_on_a_slanted_surface_follows_its_normal():
    normal = pm.unit((0.6, -0.8, 0.0))
    right, up = pm.tangent_axes(normal, (1.0, 0.0, 0.0))
    anchor = {'anchor': [0.0, 0.0, 0.4], 'normal': normal.tolist(), 'right': right.tolist(), 'up': up.tolist(), 'span_u': 0.2, 'span_v': 0.3}
    points = slab()
    placed = pm.moved(points, pm.mount_matrix(points, anchor, 1.0)[0])
    depth = (placed - anchor['anchor']) @ normal
    assert np.percentile(-depth, pm.MOUNT_PERCENTILE) == pytest.approx(pm.EMBED, abs=1e-6) and depth.max() > 0.02
    assert np.ptp((placed - anchor['anchor']) @ up) == pytest.approx(0.3, rel=0.02)


def test_floor_lift_and_side_choice():
    assert pm.floor_lift(np.array([[0, 0, -0.02], [0, 0, 0.3]]), 0.0) == pytest.approx(0.02)
    assert pm.floor_lift(np.array([[0, 0, 0.1]]), 0.0) == 0.0
    front, back = {'hits': 400, 'flatness': 0.9}, {'hits': 400, 'flatness': 0.99}
    assert pm.chosen_side(front, back)[1] == 'back' and pm.chosen_side(front, {'hits': 400, 'flatness': 0.93})[1] == 'front'
    assert pm.chosen_side(None, back)[1] == 'back' and pm.chosen_side(front, None)[1] == 'front' and pm.chosen_side(front, {'hits': 3, 'flatness': 1.0})[1] == 'front'


def test_front_rays_cover_the_box_from_either_side():
    origins, directions, right, _ = pm.front_rays((0.25, 0.0, 0.75, 0.5), (-1, -1, 0), (1, 1, 2), count=5)
    assert np.allclose(directions, (0, 1, 0)) and origins[:, 1].max() < -1 and origins[:, 0].min() == pytest.approx(-0.5) and origins[:, 2].min() == pytest.approx(1.0)
    back, towards, mirrored, _ = pm.front_rays((0.0, 0.0, 0.25, 1.0), (-1, -1, 0), (1, 1, 2), count=5, back=True)
    assert np.allclose(towards, (0, -1, 0)) and back[:, 1].min() > 1 and back[:, 0].min() == pytest.approx(0.5) and np.allclose(mirrored, (-1, 0, 0))


def test_the_removed_part_is_found_by_differencing():
    before = np.full((200, 300, 3), 120, dtype=np.uint8)
    before[60:110, 140:190] = (220, 180, 40)
    after = np.full((200, 300, 3), 120, dtype=np.uint8)
    after[5:7, 5:7] = 0
    box = parts.removed_box(Image.fromarray(before), Image.fromarray(after).resize((150, 100)))
    assert box is not None and abs(box[0] - 140) <= 6 and abs(box[1] - 60) <= 6 and abs(box[2] - 190) <= 6 and abs(box[3] - 110) <= 6
    assert parts.removed_box(Image.fromarray(after), Image.fromarray(after)) is None
    assert parts.within((140, 60, 190, 110), (100, 50, 300, 150)) == pytest.approx((0.2, 0.1, 0.45, 0.6))
    crop = parts.squared_crop(Image.fromarray(before), (280, 60, 330, 110))
    assert crop.size == (1024, 1024) and crop.getpixel((1000, 500)) == parts.STUDIO_GREY


def test_the_part_prompt_names_the_part_and_its_object():
    words = parts.isolate_prompt(' brass lock clasp. ', 'an oak chest')
    assert 'ONLY the isolated brass lock clasp shown in Image 1, completely separated from an oak chest, centered' in words
    assert parts.DEFAULT_PART in parts.isolate_prompt('', None) and 'separated from the object,' in parts.isolate_prompt(None, '')


def test_part_names_never_collide_with_parts_already_attached(tmp_path):
    glb = build_glb(tmp_path / 'chest.glb')
    assert parts.next_part_name(glb) == 'attached_part_1'
    document, binary = read_glb(glb)
    document['nodes'].append({'name': 'attached_part_3'})
    from foundry3d.inspect_glb import write_glb
    write_glb(glb, document, binary)
    assert parts.next_part_name(glb) == 'attached_part_4'


def test_blender_runs_on_the_chosen_gpu(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    chosen = gpu_environment(Config(gpu='2', sources={}))
    assert chosen['CUDA_VISIBLE_DEVICES'] == '2' and chosen['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
    cards = [{'index': 0, 'name': 'busy', 'free_gb': 0.6}, {'index': 2, 'name': 'idle', 'free_gb': 23.5}]
    assert gpu_environment(Config(sources={}), cards=cards)['CUDA_VISIBLE_DEVICES'] == '2'
    assert 'CUDA_VISIBLE_DEVICES' not in gpu_environment(Config(sources={}), cards=cards[:1])
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    assert gpu_environment(Config(sources={}), cards=cards)['CUDA_VISIBLE_DEVICES'] == '1'
    for module in ('finish_mesh', 'refine', 'touchup', 'parts'):
        assert 'env=gpu_environment(config)' in (Path(parts.__file__).parent / f'{module}.py').read_text(), module


def test_touchup_and_refine_carry_attached_parts_through():
    folder = Path(parts.__file__).parent / 'blender'
    assert "bring_in(path, 0.0, apart=True)" in (folder / 'refine_scene.py').read_text()
    for scene in ('refine_scene.py', 'touchup_scene.py'):
        text = (folder / scene).read_text()
        assert 'extras, least, most = finish.with_parts(least, most)' in text and 'finish.activate(obj, extras)' in text, scene
    assert "PART_TAG = 'attached_part_'" in (folder / 'finish_scene.py').read_text() and parts.PART_TAG == 'attached_part_'


class FakePart:
    def __init__(self):
        self.calls = []

    def __call__(self, config, mode, spec, scratch, log):
        self.calls.append((mode, json.loads(json.dumps(spec))))
        log(f'fake {mode}')
        return getattr(self, mode)(spec)

    def capture(self, spec):
        folder = Path(spec['scratch'])
        for name in ('capture.png', 'crop.png'):
            picture = np.zeros((64, 64, 4), dtype=np.uint8)
            picture[16:48, 16:48] = (180, 140, 60, 255)
            Image.fromarray(picture, 'RGBA').save(folder / name)
        Path(spec['report']).write_text(json.dumps({**FACE_ON, 'hits': 400, 'flatness': 1.0, 'crop_box': [0.3, 0.3, 0.7, 0.7], 'model_size': 1.0, 'side': 'view'}))
        return []

    def locate(self, spec):
        self.box = spec['box']
        Path(spec['report']).write_text(json.dumps({**FACE_ON, 'hits': 400, 'flatness': 1.0, 'model_size': 1.0, 'side': 'front'}))
        return []

    def attach(self, spec):
        build_glb(spec['out'], tangents=True)
        if spec['views']:
            Path(spec['views']).mkdir(parents=True, exist_ok=True)
            for view in (('quarter',) if spec['views_mode'] == 'thumb' else parts.VIEW_NAMES):
                Image.new('RGB', (32, 32), (10, 200, 90)).save(Path(spec['views']) / f"{spec['name']}_{view}.jpg")
        Path(spec['report']).write_text(json.dumps({'flipped': True, 'scale': 0.1, 'seat': [0, 0, 0], 'size': [0.2, 0.05, 0.3], 'embed': 0.004, 'lift': 0.0}))
        return []


@pytest.fixture
def building(ready, monkeypatch, tmp_path):
    (tmp_path / 'blender').write_text('')
    fake = FakePart()
    monkeypatch.setattr(parts, 'run_blender', fake)
    monkeypatch.setattr(parts, 'finish_mesh', fake_finish)
    server, app = make_server(ready, '127.0.0.1', 0, foundry_factory=lambda on_log: Foundry(ready, on_log=on_log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}', fake, ready
    server.shutdown()
    server.server_close()


def picturing(fake_comfy):
    return [graph for graph in fake_comfy.prompts if 'save_part' in graph]


def asking(prompt='antique brass lock clasp', camera=None):
    return {'camera': camera or {**FRONT, 'aspect': 400 / 300}, 'mask': data_url(png_of(stroke())), 'prompt': prompt}


def test_a_brushed_part_is_pictured_regenerated_built_and_attached(building, fake_comfy):
    base, blender, config = building
    name = made_asset(base, 'an oak treasure chest')
    folder = Path(config.output_dir) / name
    before = json.loads((folder / 'asset.json').read_text())
    status, _, body = fetch(f'{base}/api/assets/{name}/part', asking())
    assert status == 202
    job = json.loads(body)
    ident = job['id']
    assert job['kind'] == 'part' and job['label'] == 'antique brass lock clasp' and [stage['key'] for stage in job['stages']] == ['capture', 'synthesize', 'build', 'attach']
    job = settled(base, ident, ('awaiting_approval', 'failed'))
    assert job['status'] == 'awaiting_approval' and job['error'] is None, job['error']
    assert job['touchup_preview'] == f'/api/jobs/{ident}/reference?v=1' and fetch(base + job['touchup_before'])[0] == 200
    picture = Image.open(__import__('io').BytesIO(fetch(base + job['touchup_preview'])[2]))
    assert picture.size == (1024, 1024)
    sent = picturing(fake_comfy)
    assert len(sent) == 1 and 'ONLY the isolated antique brass lock clasp' in sent[0]['words']['inputs']['prompt'] and 'an oak treasure chest' in sent[0]['words']['inputs']['prompt']
    assert sent[0]['noise']['inputs']['noise_seed'] == 42 and fake_comfy.problems == []
    scratch = Path(blender.calls[0][1]['scratch'])
    assert Image.open(scratch / 'crop.png').mode == 'RGB' and Image.open(scratch / 'crop.png').getpixel((0, 0)) == parts.STUDIO_GREY

    assert fetch(f'{base}/api/jobs/{ident}/retry', {})[0] == 200
    job = settled(base, ident, ('awaiting_approval', 'failed'))
    assert job['status'] == 'awaiting_approval' and job['touchup_preview'].endswith('v=2') and picturing(fake_comfy)[-1]['noise']['inputs']['noise_seed'] == 43
    assert [mode for mode, _ in blender.calls] == ['capture']

    assert fetch(f'{base}/api/jobs/{ident}/approve', {})[0] == 200
    job = settled(base, ident, FINISHED)
    assert job['status'] == 'done' and job['error'] is None, job['error']
    assert [stage['status'] for stage in job['stages']] == ['done'] * 4 and all(stage['seconds'] is not None for stage in job['stages'])
    assert [mode for mode, _ in blender.calls] == ['capture', 'attach']
    attach = blender.calls[-1][1]
    assert attach['part_name'] == 'attached_part_1' and attach['views_mode'] == 'thumb' and attach['anchor'].endswith('anchor.json')
    manifest = json.loads((folder / 'asset.json').read_text())
    record = manifest['parts'][0]
    assert len(manifest['parts']) == 1 and record['prompt'] == 'antique brass lock clasp' and record['pictureSeed'] == 43 and record['flipped'] is True
    assert manifest['revision'] > before.get('revision', 0) and manifest['qa_report']['parts'][0]['name'] == 'attached_part_1'
    card = manifest['qa_report']
    assert card['bodyTriangleBudget'] == before['qa_report']['triangleBudget'] and card['triangleBudget'] == card['bodyTriangleBudget'] + parts.PART_TRIS
    assert (folder / 'parts' / 'attached_part_1' / 'attached_part_1.glb').is_file() and (folder / 'parts' / 'attached_part_1' / 'part_ref.png').is_file()
    assert read_glb(folder / f'{name}.glb')[0]['meshes'][0]['primitives'][0]['attributes'].get('TANGENT') is not None
    asset = job['asset']
    assert asset['revision'] == manifest['revision'] and asset['views']['quarter'] == f'/files/{name}/views/{name}_quarter.jpg'
    assert np.abs(np.subtract(Image.open(folder / 'views' / f'{name}_quarter.jpg').getpixel((1, 1)), (10, 200, 90))).max() < 6
    assert not scratch.exists() and fetch(f'{base}/api/jobs/{ident}/reference')[0] == 404
    built = [graph for graph in fake_comfy.prompts if 'seen' in graph]
    assert built[-1]['seen']['class_type'] == 'Trellis2Conditioning' and built[-1]['upsample_stage']['inputs']['target_resolution'] == 1536


def test_a_second_part_gets_its_own_name(building, fake_comfy, monkeypatch):
    base, blender, config = building
    name = made_asset(base, 'an oak treasure chest')
    original = blender.attach

    def tagged(spec):
        original(spec)
        document, binary = read_glb(spec['out'])
        document['nodes'][0]['name'] = spec['part_name']
        from foundry3d.inspect_glb import write_glb
        write_glb(Path(spec['out']), document, binary)
        return []

    monkeypatch.setattr(blender, 'attach', tagged)
    for round_ in range(2):
        ident = json.loads(fetch(f'{base}/api/assets/{name}/part', asking(f'handle {round_}'))[2])['id']
        settled(base, ident, ('awaiting_approval',))
        fetch(f'{base}/api/jobs/{ident}/approve', {})
        assert settled(base, ident, FINISHED)['status'] == 'done'
    names = [call[1]['part_name'] for call in blender.calls if call[0] == 'attach']
    assert names == ['attached_part_1', 'attached_part_2']
    manifest = json.loads((Path(config.output_dir) / name / 'asset.json').read_text())
    assert [record['name'] for record in manifest['parts']] == names
    assert manifest['qa_report']['triangleBudget'] == manifest['qa_report']['bodyTriangleBudget'] + 2 * parts.PART_TRIS


def test_a_part_that_breaks_the_model_leaves_it_untouched(building, fake_comfy, monkeypatch):
    base, blender, config = building
    name = made_asset(base, 'an oak treasure chest')
    glb = Path(config.output_dir) / name / f'{name}.glb'
    kept = glb.read_bytes()

    def torn(spec):
        from conftest import CUBE_FACES
        build_glb(spec['out'], faces=CUBE_FACES[:-2])
        Path(spec['report']).write_text(json.dumps({'flipped': False, 'scale': 0.1, 'size': [0.1, 0.1, 0.1], 'lift': 0.0}))
        return []

    monkeypatch.setattr(blender, 'attach', torn)
    ident = json.loads(fetch(f'{base}/api/assets/{name}/part', asking())[2])['id']
    settled(base, ident, ('awaiting_approval',))
    fetch(f'{base}/api/jobs/{ident}/approve', {})
    job = settled(base, ident, FINISHED)
    assert job['status'] == 'failed' and 'failed its checks' in job['error']
    assert glb.read_bytes() == kept and 'parts' not in json.loads((Path(config.output_dir) / name / 'asset.json').read_text())


def test_part_requests_are_checked_and_cancellable(building, fake_comfy):
    base, blender, _ = building
    name = made_asset(base, 'an oak treasure chest')
    route = f'{base}/api/assets/{name}/part'
    assert fetch(route, {**asking(), 'camera': None})[0] == 400
    assert fetch(route, {**asking(), 'prompt': 'x' * 500})[0] == 400
    assert fetch(f'{base}/api/assets/nothing-here/part', asking())[0] == 404
    assert fetch(route, asking(), {'Origin': 'https://elsewhere.example'})[0] == 403
    assert blender.calls == []
    ident = json.loads(fetch(route, asking(''))[2])['id']
    job = settled(base, ident, ('awaiting_approval',))
    assert job['label'] == 'Rebuild part' and parts.DEFAULT_PART in picturing(fake_comfy)[-1]['words']['inputs']['prompt']
    scratch = Path(blender.calls[0][1]['scratch'])
    assert json.loads(fetch(f'{base}/api/jobs/{ident}/cancel', {})[2])['status'] == 'cancelled' and not scratch.exists()


def test_brushing_empty_space_fails_cleanly(building, monkeypatch):
    base, blender, _ = building
    name = made_asset(base, 'an oak treasure chest')

    def missed(spec):
        raise parts.FoundryError('the painted area does not cover the model; paint over the object itself')

    monkeypatch.setattr(blender, 'capture', missed)
    ident = json.loads(fetch(f'{base}/api/assets/{name}/part', asking())[2])['id']
    job = settled(base, ident, FINISHED)
    assert job['status'] == 'failed' and 'paint over the object' in job['error'] and [stage['status'] for stage in job['stages']] == ['failed', 'pending', 'pending', 'pending']


def test_generate_with_a_named_part_builds_the_body_and_attaches_the_part(ready, monkeypatch, fake_comfy, tmp_path):
    (tmp_path / 'blender').write_text('')
    fake = FakePart()
    monkeypatch.setattr(parts, 'run_blender', fake)
    monkeypatch.setattr(parts, 'finish_mesh', fake_finish)

    def erased(get_client, picture_path, part, seed, out_path):
        picture = np.asarray(Image.open(picture_path).convert('RGB')).copy()
        tall, wide = picture.shape[:2]
        picture[tall // 3: tall // 2, wide // 3: wide // 2] = (5, 5, 5)
        Image.fromarray(picture).save(out_path)
        return Path(out_path)

    monkeypatch.setattr(parts, 'removed_part', erased)
    with Foundry(ready) as foundry:
        result = foundry.generate('an oak treasure chest', part='antique brass lock clasp', views='all')
    folder = result.out_dir
    manifest = json.loads((folder / 'asset.json').read_text())
    assert result.name == 'an-oak-treasure-chest' and manifest['prompt'] == 'an oak treasure chest' and manifest['parts'][0]['prompt'] == 'antique brass lock clasp'
    assert manifest['reference'] == 'reference.png' and (folder / 'parts' / 'body_reference.png').is_file()
    assert [mode for mode, _ in fake.calls] == ['locate', 'attach'] and fake.calls[1][1]['views_mode'] == 'all'
    u0, v0, u1, v1 = fake.box
    assert 0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0
    assert result.preview_sheet and result.preview_sheet.is_file() and len(result.views) == len(parts.VIEW_NAMES)
    pictured = [graph for graph in fake_comfy.prompts if 'save_part' in graph]
    assert len(pictured) == 1 and 'antique brass lock clasp' in pictured[0]['words']['inputs']['prompt']
    assert not any((Path(ready.cache_dir) / 'parts').iterdir())
    with Foundry(ready) as foundry:
        again = foundry.generate('an oak treasure chest', part='antique brass lock clasp', views='all')
    assert again.out_dir == folder and len(json.loads((folder / 'asset.json').read_text())['parts']) == 1


def test_a_part_option_changes_the_request_but_no_part_keeps_old_keys():
    plain = GenerateOptions(prompt='a chest')
    assert plain.request_key() == GenerateOptions(prompt='a chest', part=None).request_key() == GenerateOptions(prompt='a chest', part='').request_key()
    assert GenerateOptions(prompt='a chest', part='clasp').request_key() != plain.request_key()


def test_the_cli_passes_the_part_through(monkeypatch, tmp_path):
    from foundry3d import cli
    seen = {}

    class Recorder:
        def __init__(self, config, on_log=None):
            pass

        def generate(self, **kwargs):
            seen.update(kwargs)
            raise parts.FoundryError('stop here')

        def close(self):
            pass

    monkeypatch.setattr('foundry3d.pipeline.Foundry', Recorder)
    code = cli.main(['generate', 'an oak chest', '--part', 'brass clasp', '--out', str(tmp_path)])
    assert code != 0 and seen['part'] == 'brass clasp' and seen['prompt'] == 'an oak chest'


def test_the_part_toggle_lives_only_inside_brush_mode():
    static = Path(parts.__file__).parent / 'web' / 'static'
    page = (static / 'index.html').read_text()
    script = (static / 'app.js').read_text()
    tools = page.index('id="brush-tools" hidden')
    for ident in ('kind-surface', 'kind-part'):
        assert page.count(f'id="{ident}"') == 1 and page.index(f'id="{ident}"') > tools
    assert page.index('id="kind-part"') < page.index('id="go"') and '>Surface</button>' in page and '>Part</button>' in page
    assert 'id="kind-surface" data-kind="touchup" aria-pressed="true"' in page and 'data-kind="part" aria-pressed="false"' in page
    assert page[:tools].count('<button') == page[:page.index('id="brush-tools"')].count('<button')
    for words in ("'Describe this part (optional)…'", "'Rebuild part'", "'Happy with this part?'", "'Attach'", "mode: 'touchup'"):
        assert words in script, words
    assert '/${kind}`' in script and 'scanOver(viewer.model)' in script and "build: 40, attach: 4" in script
    style = (static / 'style.css').read_text().lower()
    for yellow in ('#ffd', '#ff0', '#fc0', '#fd0', '#ffeb', '#f5c', 'yellow', 'gold;'):
        assert yellow not in style, yellow
    assert '#6b9eff' in style
