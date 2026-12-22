import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from conftest import build_glb
from foundry3d import cli, refine
from foundry3d.cli import build_parser, forwards_over_ssh, main
from foundry3d.config import Config
from foundry3d.errors import ConfigError, FoundryError
from foundry3d.graphs import MODELS, TURBO_SIGMAS, detail_sharpen_graph, normal_map_graph, validate_graph
from foundry3d.refine import refine_asset, resolve_target, sharpen_prompt, staged, validated

sys.path.insert(0, str(Path(refine.__file__).parent / 'blender'))
import refine_math as rm

INFO = json.loads((Path(__file__).parent / 'fixtures' / 'object_info.json').read_text())
FRONT = {'origin': [0.0, -5.0, 0.0], 'right': [1.0, 0.0, 0.0], 'up': [0.0, 0.0, 1.0], 'forward': [0.0, 1.0, 0.0], 'ortho_scale': 2.0}


def test_sharpen_graph_matches_the_recorded_schemas_and_samples_the_pixel_aligned_latent():
    graph = detail_sharpen_graph('zone.png', 'a laptop', 'blur', 9, 1024, 'foundry3d/r', 1.5)
    assert validate_graph(graph, INFO) == []
    words = graph['words']['inputs']
    assert words['images.image_1'] == ['source', 0] and words['vae'] == ['vae', 0] and words['clip'] == ['reader', 0]
    assert (words['prompt'], words['negative_prompt'], words['resolution']) == ('a laptop', 'blur', 1024)
    assert graph['sample']['inputs']['latent_image'] == ['words', 2]
    assert graph['source']['inputs']['image'] == 'zone.png' and graph['noise']['inputs']['noise_seed'] == 9
    assert graph['guider']['inputs'] == {'model': ['cached', 0], 'positive': ['words', 0], 'negative': ['words', 1], 'cfg': 1.5}
    assert graph['schedule']['inputs']['sigmas'] == TURBO_SIGMAS and graph['stepper']['inputs']['sampler_name'] == 'euler'
    assert graph['model']['inputs']['unet_name'] == MODELS['image'] and graph['reader']['inputs']['type'] == 'qwen_image'
    assert not any(node['class_type'] == 'EmptyLatentImage' for node in graph.values())


def test_normal_graph_runs_moge_without_projection_and_renders_opengl_normals():
    graph = normal_map_graph('sharp.png', 'foundry3d/n')
    assert validate_graph(graph, INFO) == []
    assert validate_graph(graph, {k: v for k, v in INFO.items() if k != 'MoGeRender'}) == ['normals: node class MoGeRender is not installed']
    depth = graph['depth']['inputs']
    assert depth['moge_model'] == ['lens', 0] and depth['image'] == ['source', 0]
    assert (depth['resolution_level'], depth['fov_x_degrees'], depth['batch_size'], depth['force_projection'], depth['apply_mask'], depth['refine_steps']) == (9, 0.0, 1, False, False, 3)
    assert graph['normals'] == {'class_type': 'MoGeRender', 'inputs': {'moge_geometry': ['depth', 0], 'output': 'normal_opengl'}}
    assert graph['save_normals']['inputs'] == {'images': ['normals', 0], 'filename_prefix': 'foundry3d/n'}
    assert graph['lens']['inputs']['model_name'] == MODELS['lens']


def slab(side=128, rows=(16, 112), columns=(12, 116)):
    yy, xx = np.mgrid[:side, :side]
    return (yy >= rows[0]) & (yy < rows[1]) & (xx >= columns[0]) & (xx < columns[1]), yy, xx


def test_sobel_energy_ignores_the_silhouette_and_finds_an_interior_key_grid():
    mask, yy, xx = slab()
    plain = np.where(mask[..., None], 0.8, 0.05).astype(np.float32) * np.ones(3, dtype=np.float32)
    assert rm.sobel_energy(plain, mask).max() < 1e-6
    keys = plain.copy()
    grid = (yy >= 40) & (yy < 80) & (xx >= 60) & (xx < 100)
    keys[grid] = (((yy // 3 + xx // 3) % 2)[grid] * 0.9)[:, None]
    energy = rm.sobel_energy(keys, mask)
    assert energy[grid].mean() > 1.0 and energy[mask & ~grid & (xx < 50)].max() < 1e-6
    assert energy[~rm.eroded(mask, 8)].max() == 0.0


def test_erosion_treats_the_image_border_as_background_instead_of_wrapping():
    solid = np.ones((20, 20), dtype=bool)
    kept = rm.eroded(solid, 3)
    assert kept[3:-3, 3:-3].all() and not kept[:3].any() and not kept[:, -3:].any()


def test_crop_box_localizes_a_detailed_patch_inside_a_smooth_shape():
    mask, yy, xx = slab()
    energy = np.zeros(mask.shape, dtype=np.float32)
    patch = (yy >= 70) & (yy < 100) & (xx >= 80) & (xx < 110)
    energy[patch] = 3.0
    energy[mask & ~patch] = 0.1
    u0, v0, u1, v1, score = rm.detect_crop_box(energy, mask)
    assert u0 <= 95 / 128 <= u1 and v0 <= 85 / 128 <= v1 and score > 1.0
    assert round((u1 - u0) * 128) == round(0.42 * 104)
    assert rm.detect_crop_box(energy, np.zeros_like(mask)) is None


def test_crop_box_needs_enough_foreground_inside_the_window():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:90, 10:90] = True
    energy = np.zeros((100, 100), dtype=np.float32)
    energy[10:14, 10:14] = 50.0
    energy[50:70, 50:70] = 1.0
    u0, v0, u1, v1, _ = rm.detect_crop_box(energy, mask)
    covered = mask[round(v0 * 100):round(v1 * 100), round(u0 * 100):round(u1 * 100)].mean()
    assert covered >= 0.45


def test_crop_candidates_return_separate_boxes_for_separate_patches():
    mask, yy, xx = slab()
    energy = np.full(mask.shape, 0.05, dtype=np.float32) * mask
    energy[(yy >= 20) & (yy < 45) & (xx >= 15) & (xx < 40)] = 2.0
    energy[(yy >= 80) & (yy < 105) & (xx >= 80) & (xx < 105)] = 1.5
    boxes = rm.crop_candidates(energy, mask, count=2)
    assert len(boxes) == 2 and boxes[0][4] > boxes[1][4]
    assert boxes[0][0] < 0.35 and boxes[1][0] > 0.4
    assert all(isinstance(value, float) for value in boxes[0])


def test_bilinear_sample_uses_pixel_centres_with_v_zero_at_the_top_row():
    image = np.zeros((2, 2, 3), dtype=np.float32)
    image[0, :, 0] = 1.0
    image[1, :, 2] = 1.0
    top = rm.bilinear_sample(image, np.array([0.25]), np.array([0.25]))
    assert np.allclose(top, [[1.0, 0.0, 0.0]])
    middle = rm.bilinear_sample(image, np.array([0.5]), np.array([0.5]))
    assert np.allclose(middle, [[0.5, 0.0, 0.5]])
    edge = rm.bilinear_sample(image[..., 0], np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    assert np.allclose(edge, [0.0, 1.0])


def test_match_tone_calibrates_mean_and_spread_over_the_mask_only():
    rng = np.random.default_rng(3)
    orig = rng.uniform(0.2, 0.6, (32, 32, 3)).astype(np.float32)
    sharp = np.clip(orig * 0.5 + 0.35, 0, 1)
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:28, 4:28] = True
    sharp[~mask] = 1.0
    full = rm.match_tone(sharp, orig, mask, strength=1.0)
    assert np.allclose(full[mask].mean(axis=0), orig[mask].mean(axis=0), atol=1e-3)
    assert np.allclose(full[mask].std(axis=0), orig[mask].std(axis=0), atol=1e-3)
    assert np.allclose(rm.match_tone(sharp, orig, mask, strength=0.0)[mask], sharp[mask], atol=1e-5)
    soft = rm.match_tone(sharp, orig, mask)
    assert abs(soft[mask].mean() - orig[mask].mean()) < abs(sharp[mask].mean() - orig[mask].mean())


def front_scene(side=64):
    rgba = np.ones((side, side, 4), dtype=np.float32)
    rgba[: side // 2, :, :3] = (1.0, 0.0, 0.0)
    rgba[side // 2:, :, :3] = (0.0, 0.0, 1.0)
    depth = np.full((side, side), 5.0, dtype=np.float32)
    return rgba, depth


def test_projection_keeps_front_facing_visible_texels_and_samples_the_right_rows():
    rgba, depth = front_scene()
    spots = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, -0.5], [0.3, 0.0, 0.2]])
    facing = np.tile([0.0, -1.0, 0.0], (3, 1))
    seen = rm.project_ortho(spots, facing, FRONT, depth, rgba)
    assert seen.valid.all() and np.allclose(seen.weight, 1.0)
    assert np.allclose(seen.rgb[0], (1.0, 0.0, 0.0)) and np.allclose(seen.rgb[1], (0.0, 0.0, 1.0))
    assert np.allclose(seen.u, [0.5, 0.5, 0.65]) and np.allclose(seen.v, [0.25, 0.75, 0.4])


def test_projection_rejects_back_faces_occluded_texels_and_cut_out_pixels():
    rgba, depth = front_scene()
    spots = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [-0.5, 0.0, -0.5], [0.0, 0.0, 3.0]])
    normals = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]])
    depth[8:24, 40:56] = 4.0
    rgba[40:56, 8:24, 3] = 0.0
    seen = rm.project_ortho(spots, normals, FRONT, depth, rgba)
    assert seen.valid.tolist() == [False, False, False, False]
    assert np.all(seen.weight == 0.0)


def test_projection_feathers_toward_the_crop_border_and_grazing_angles():
    rgba, depth = front_scene()
    spots = np.array([[0.0, 0.0, 0.0], [-0.97, 0.0, 0.0], [0.0, 0.0, 0.0]])
    tilt = np.array([0.0, -0.45, np.sqrt(1 - 0.45 ** 2)])
    normals = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], tilt])
    seen = rm.project_ortho(spots, normals, FRONT, depth, rgba)
    assert seen.valid.all()
    assert seen.weight[0] == pytest.approx(1.0) and 0.0 < seen.weight[1] < 0.5 and 0.0 < seen.weight[2] < 0.5


def blurred_stripes(side=128):
    yy, xx = np.mgrid[:side, :side]
    crisp = np.where((xx // 8) % 2 == 0, 0.25, 0.85).astype(np.float32)
    soft = rm.box_blur(crisp, np.ones((side, side), dtype=bool), 2)
    return crisp, soft, yy, xx


def test_trust_keeps_sharpened_detail_and_rejects_invented_structure():
    crisp, soft, yy, xx = blurred_stripes()
    mask = np.ones(crisp.shape, dtype=bool)
    orig = np.where(xx[..., None] < 64, soft[..., None], 0.9).astype(np.float32) * np.ones(3, dtype=np.float32)
    sharp = orig.copy()
    sharp[xx < 64] = crisp[xx < 64][:, None]
    keys = (xx >= 80) & (yy >= 30) & (yy < 100)
    sharp[keys] = np.where(((xx[keys] // 6) % 2 == 0) | ((yy[keys] // 6) % 2 == 0), 0.3, 0.9)[:, None]
    trust = rm.trust_map(sharp, orig, mask, radius=4)
    assert trust[40:90, 10:50].mean() > 0.9
    assert trust[40:90, 90:120].max() < 0.05
    assert trust.shape == crisp.shape and trust.dtype == np.float32


def test_projection_weight_follows_the_trust_map():
    rgba, depth = front_scene()
    trust = np.ones((64, 64), dtype=np.float32)
    trust[:, 32:] = 0.0
    spots = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    seen = rm.project_ortho(spots, np.tile([0.0, -1.0, 0.0], (2, 1)), FRONT, depth, rgba, trust=trust)
    assert seen.valid.all() and seen.weight[0] == pytest.approx(1.0) and seen.weight[1] == 0.0


def test_rnm_blend_keeps_either_side_when_the_other_is_flat():
    flat = np.array([[0.0, 0.0, 1.0]])
    bumped = rm.unit(np.array([[0.3, -0.2, 0.9]]))
    assert np.allclose(rm.rnm_blend(flat, bumped, np.array([1.0])), bumped, atol=1e-5)
    assert np.allclose(rm.rnm_blend(bumped, flat, np.array([1.0])), bumped, atol=1e-5)
    assert np.allclose(rm.rnm_blend(bumped, rm.unit(np.array([[0.5, 0.5, 0.7]])), np.array([0.0])), bumped, atol=1e-5)
    mixed = rm.rnm_blend(np.repeat(bumped, 4, axis=0), rm.unit(np.random.default_rng(1).normal(size=(4, 3)) * [1, 1, 0] + [0, 0, 2]), np.full(4, 0.6))
    assert np.allclose(np.linalg.norm(mixed, axis=1), 1.0, atol=1e-5) and (mixed[:, 2] > 0).all()


def test_camera_normals_turn_into_each_texels_tangent_frame():
    wnorm, wtan, wbitan = np.array([[0.0, -1.0, 0.0]] * 3), np.array([[1.0, 0.0, 0.0]] * 3), np.array([[0.0, 0.0, 1.0]] * 3)
    pictured = np.array([[0.5, 0.5, 1.0], [1.0, 0.5, 0.5], [0.5, 1.0, 0.5]])
    tangent = rm.camera_normal_to_tangent(pictured, FRONT, wnorm, wtan, wbitan)
    assert np.allclose(tangent[0], [0.0, 0.0, 1.0], atol=1e-6)
    assert tangent[1][0] > 0.99 and tangent[2][1] > 0.99


def test_detail_normals_drop_the_low_frequency_tilt_of_the_estimate():
    wnorm, wtan, wbitan = np.array([[0.0, -1.0, 0.0]] * 2), np.array([[1.0, 0.0, 0.0]] * 2), np.array([[0.0, 0.0, 1.0]] * 2)
    tilt = rm.unit(np.array([0.4, 0.1, 0.9]))
    bump = rm.unit(np.array([0.7, 0.1, 0.7]))
    seen = np.array([tilt, bump]) * 0.5 + 0.5
    mean = np.array([tilt, tilt]) * 0.5 + 0.5
    detail = rm.detail_normal_to_tangent(seen, mean, FRONT, wnorm, wtan, wbitan)
    assert np.allclose(detail[0], [0.0, 0.0, 1.0], atol=1e-6)
    assert detail[1][0] > 0.2 and np.isclose(np.degrees(np.arccos(detail[1][2])), np.degrees(np.arccos(tilt @ bump)), atol=1e-3)
    biased = rm.camera_normal_to_tangent(seen[:1], FRONT, wnorm[:1], wtan[:1], wbitan[:1])
    assert biased[0][2] < 0.95


def test_box_blur_averages_only_inside_the_mask():
    image = np.zeros((20, 20, 3), dtype=np.float32)
    image[:, :10] = (0.2, 0.4, 0.6)
    image[:, 10:] = 9.0
    mask = np.zeros((20, 20), dtype=bool)
    mask[:, :10] = True
    blurred = rm.box_blur(image, mask, 3)
    assert blurred.shape == (20, 20, 3) and np.allclose(blurred[:, :10], (0.2, 0.4, 0.6), atol=1e-6)
    ramp = np.tile(np.arange(9, dtype=np.float32), (9, 1))
    assert np.isclose(rm.box_blur(ramp, np.ones((9, 9), dtype=bool), 1)[4, 4], 4.0)


def test_bitangent_sign_follows_the_uv_direction_of_each_chart():
    side = 6
    rows = np.arange(side, dtype=np.float32)[::-1]
    up = np.zeros((side, side, 3), dtype=np.float32)
    up[..., 1] = rows[:, None]
    down = up.copy()
    down[..., 1] = -rows[:, None]
    normal = np.zeros((side, side, 3), dtype=np.float32)
    normal[..., 2] = 1.0
    tangent = np.zeros((side, side, 3), dtype=np.float32)
    tangent[..., 0] = 1.0
    covered = np.ones((side, side), dtype=bool)
    assert np.allclose(rm.bitangents(up, covered, normal, tangent)[2][..., 1], 1.0)
    assert np.allclose(rm.bitangents(down, covered, normal, tangent)[2][..., 1], -1.0)


def test_cameras_are_right_handed_and_surveys_frame_the_whole_object():
    least, most = np.array([-0.5, -0.2, 0.0]), np.array([0.5, 0.2, 0.6])
    corners = np.array([[x, y, z] for x in (least[0], most[0]) for y in (least[1], most[1]) for z in (least[2], most[2])])
    for turn, rise in rm.SURVEYS.values():
        camera = rm.survey_camera(least, most, turn, rise)
        right, up, forward = (np.array(camera[key]) for key in ('right', 'up', 'forward'))
        assert np.allclose(np.cross(right, up), -forward)
        u, v, z = rm.image_coords(corners, camera)
        assert u.min() > 0 and u.max() < 1 and v.min() > 0 and v.max() < 1 and (z > 0).all()
    top = rm.survey_camera(least, most, 0.0, 90.0)
    assert np.allclose(top['forward'], [0.0, 0.0, -1.0], atol=1e-6) and np.isfinite(top['right']).all()


def test_zone_camera_looks_straight_at_the_patch_and_fits_it():
    survey = rm.survey_camera(np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.0]), 40.0, 22.0)
    xs, zs = np.meshgrid(np.linspace(-0.2, 0.2, 10), np.linspace(0.3, 0.7, 10))
    points = np.stack([xs.ravel(), np.full(100, -1.0), zs.ravel()], axis=1)
    normals = np.tile([0.0, -1.0, 0.0], (100, 1))
    camera = rm.zone_camera(points, normals, survey, reach=3.0)
    assert np.allclose(camera['forward'], [0.0, 1.0, 0.0], atol=1e-6)
    assert 0.4 <= camera['ortho_scale'] <= 0.5
    u, v, _ = rm.image_coords(points, camera)
    assert u.min() >= 0 and u.max() <= 1 and v.min() >= 0 and v.max() <= 1


def test_zone_picking_skips_candidates_crowding_a_stronger_zone():
    candidates = [{'score': 5.0, 'centre': [0, 0, 0]}, {'score': 4.0, 'centre': [0.1, 0, 0]}, {'score': 3.0, 'centre': [0.6, 0, 0]}, {'score': 1.0, 'centre': [0, 0.9, 0]}]
    assert [c['score'] for c in rm.pick_zones(candidates, 1.0, 2)] == [5.0, 3.0]
    assert [c['score'] for c in rm.pick_zones(candidates, 1.0, 4)] == [5.0, 3.0, 1.0]


def test_overlapping_zones_apply_normal_detail_once():
    base = rm.unit(np.array([[0.1, 0.2, 0.95]] * 3))
    detail = rm.unit(np.array([0.4, -0.2, 0.9]))
    once = rm.blend_detail(base[:1], detail[None] * 1.0, np.array([1.0]), 0.6)
    twice = rm.blend_detail(base[1:2], detail[None] * 2.0, np.array([2.0]), 0.6)
    assert np.allclose(once, twice, atol=1e-6)
    assert np.allclose(once, rm.rnm_blend(base[:1], detail[None], np.array([0.6])), atol=1e-6)
    assert np.allclose(rm.blend_detail(base[2:], np.zeros((1, 3)), np.array([0.0]), 0.6), base[2:], atol=1e-6)


def test_colour_blend_leaves_untouched_texels_alone():
    base = np.array([[0.2, 0.2, 0.2], [0.4, 0.4, 0.4]], dtype=np.float32)
    total = np.array([[0.0, 0.0, 0.0], [0.45, 0.45, 0.45]], dtype=np.float32)
    blended = rm.blend_colour(base, total, np.array([0.0, 0.5], dtype=np.float32))
    assert np.allclose(blended[0], 0.2) and np.allclose(blended[1], 0.65)


@pytest.mark.parametrize('bad', [dict(zones=0), dict(zones=5), dict(resolution=1000), dict(resolution=4096), dict(texture_res=3000), dict(normal_strength=1.5), dict(views='many')])
def test_refine_settings_are_checked(bad):
    settings = {'zones': 2, 'resolution': 1024, 'texture_res': None, 'normal_strength': 0.6, 'views': 'all', **bad}
    with pytest.raises(ValueError):
        validated(**settings)


def make_asset(root, name='brass-laptop', prompt='ornate brass laptop with a filigree bezel'):
    folder = root / name
    folder.mkdir(parents=True)
    build_glb(folder / f'{name}.glb')
    for tail, colour in (('_basecolor.jpg', (150, 120, 60)), ('_orm.png', (255, 128, 0)), ('_normal.png', (128, 128, 255))):
        Image.new('RGB', (16, 16), colour).save(folder / f'{name}{tail}')
    Image.new('RGB', (32, 32), (90, 90, 90)).save(folder / 'reference.png')
    card = {'name': name, 'passed': True, 'verdict': 'pass', 'problems': [], 'warnings': [], 'triangles': 12, 'triangleBudget': 15000, 'solids': 1, 'nonManifoldEdges': 0,
            'insideOutSolids': 0, 'size': [1, 1, 1], 'zMin': 0.0, 'material': 'native', 'plinth': 'none', 'textureSize': 2048,
            'textures': {'colour': f'{name}_basecolor.jpg', 'finish': f'{name}_orm.png', 'normal': f'{name}_normal.png'}}
    (folder / f'{name}.json').write_text(json.dumps(card))
    manifest = {'name': name, 'glb': f'{name}.glb', 'sheet': None, 'reference': 'reference.png', 'textures': card['textures'], 'views': {}, 'qa_report': card,
                'timings': {'total': 100.0}, 'prompt': prompt, 'settings': {'tris': 15000}, 'request_key': 'abc', 'created': 1.0, 'build': []}
    (folder / 'asset.json').write_text(json.dumps(manifest))
    return folder


class FakeBlender:
    def __init__(self, zones=2):
        self.zones, self.calls = zones, []

    def __call__(self, config, mode, spec, scratch, log):
        self.calls.append((mode, json.loads(json.dumps(spec))))
        scratch = Path(scratch)
        if mode == 'capture':
            return self.capture(spec, scratch, log)
        return self.project(spec, scratch, log)

    def capture(self, spec, scratch, log):
        side = spec['resolution']
        zones = []
        for index in range(min(self.zones, spec['zones'])):
            picture = np.zeros((side, side, 4), dtype=np.uint8)
            picture[side // 4: 3 * side // 4, side // 4: 3 * side // 4] = (180, 60, 40, 255)
            Image.fromarray(picture, 'RGBA').save(scratch / f'zone_{index}_albedo.png')
            np.save(scratch / f'zone_{index}_depth.npy', np.full((side, side), 5.0, dtype=np.float32))
            zones.append({'index': index, 'view': ('front', 'top')[index % 2], 'score': 2.0 - index, 'box': [0.1, 0.1, 0.5, 0.5], 'centre': [0, 0, 0], 'camera': FRONT,
                          'coverage': 0.25, 'albedo': f'zone_{index}_albedo.png', 'depth': f'zone_{index}_depth.npy', 'scaleShare': 0.42})
        (scratch / 'zones.json').write_text(json.dumps({'zones': zones, 'resolution': side}))
        log('surveyed 3 views')
        return ['surveyed 3 views']

    def project(self, spec, scratch, log):
        self.seen = {}
        for zone in spec['zones']:
            for kind in ('sharp', 'normal', 'albedo'):
                if zone.get(kind):
                    self.seen[(zone['index'], kind)] = Image.open(scratch / zone[kind]).size
        out, name = Path(spec['out']), spec['name']
        build_glb(out / f'{name}.glb')
        side = spec['texture'] or 2048
        files = {'colour': f'{name}_basecolor.jpg'}
        Image.new('RGB', (8, 8), (10, 200, 10)).save(out / files['colour'])
        if spec['normal_strength'] > 0:
            files['normal'] = f'{name}_normal.png'
            Image.new('RGB', (8, 8), (120, 140, 250)).save(out / files['normal'])
        views = []
        if spec['views']:
            Path(spec['views']).mkdir(parents=True, exist_ok=True)
            shots = ('quarter',) if spec['views_mode'] == 'thumb' else ('front', 'quarter', 'side', 'back', 'top', 'detail', 'base_contact')
            for view in shots:
                Image.new('RGB', (32, 32), (70, 80, 90)).save(Path(spec['views']) / f'{name}_{view}.jpg')
                views.append(f'{name}_{view}.jpg')
        report = {'textureSize': side, 'covered': 1000, 'refined': 240, 'textures': files, 'views': views, 'device': 'CPU',
                  'zones': [{'index': zone['index'], 'texels': 120, 'weight': 80.0, 'normal': bool(zone.get('normal'))} for zone in spec['zones']]}
        Path(spec['report']).write_text(json.dumps(report))
        return []


@pytest.fixture
def refining(ready, monkeypatch, tmp_path):
    (tmp_path / 'blender').write_text('')
    fake = FakeBlender()
    monkeypatch.setattr(refine, 'run_blender', fake)
    return ready, fake


def test_refine_writes_an_ab_copy_and_leaves_the_original_untouched(refining, fake_comfy, tmp_path):
    config, blender = refining
    original = make_asset(tmp_path / 'lib')
    before = {path.name: path.read_bytes() for path in original.iterdir() if path.is_file()}
    said = []
    result = refine_asset(config, original, zones=2, resolution=512, texture_res=4096, normal_strength=0.6, out_dir=tmp_path / 'ab' / 'refined', on_log=said.append)
    assert {path.name: path.read_bytes() for path in original.iterdir() if path.is_file()} == before
    assert not (original / 'refine').exists()
    copy = tmp_path / 'ab' / 'refined'
    assert result['copied'] and result['out_dir'] == str(copy) and result['glb_path'] == str(copy / 'brass-laptop.glb')
    assert result['source_glb'] == str(original / 'brass-laptop.glb')
    assert [mode for mode, _ in blender.calls] == ['capture', 'project']
    capture, project = blender.calls[0][1], blender.calls[1][1]
    assert capture['glb'] == str(copy / 'brass-laptop.glb') and capture['zones'] == 2 and capture['resolution'] == 512
    assert project['texture'] == 4096 and project['normal_strength'] == 0.6 and project['out'] == str(copy)
    assert blender.seen[(0, 'sharp')] == (512, 512) and blender.seen[(1, 'normal')] == (512, 512)
    assert len(fake_comfy.prompts) == 4
    assert fake_comfy.problems == []
    sharpen = [graph for graph in fake_comfy.prompts if 'words' in graph]
    assert len(sharpen) == 2 and {graph['noise']['inputs']['noise_seed'] for graph in sharpen} == {42, 43}
    assert sharpen[0]['words']['inputs']['prompt'] == sharpen_prompt('ornate brass laptop with a filigree bezel')
    assert 'ornate brass laptop with a filigree bezel' in result['prompt'] and 'preserve exact layout' in result['prompt']
    assert all(name.startswith('foundry3d_refine_') for name in fake_comfy.uploads)
    assert [zone['texels'] for zone in result['zones']] == [120, 120] and all(zone['normal'] for zone in result['zones'])
    assert set(result['zones'][0]['previews']) == {'before', 'sharp', 'normal'} and all(Path(path).is_file() for path in result['zones'][0]['previews'].values())
    grey = Image.open(result['zones'][0]['previews']['before']).convert('RGB')
    assert grey.getpixel((2, 2)) == (200, 200, 200) and grey.getpixel((256, 256)) == (180, 60, 40)
    card = json.loads((copy / 'brass-laptop.json').read_text())
    assert card['textureSize'] == 4096 and card['refine']['refinedTexels'] == 240 and card['inspection']['triangles'] == 12
    manifest = json.loads((copy / 'asset.json').read_text())
    assert manifest['refined']['settings']['texture_res'] == 4096 and manifest['settings']['tris'] == 15000 and manifest['settings']['refine']['zones'] == 2
    assert manifest['sheet'] == 'brass-laptop_sheet.jpg' and len(manifest['views']) == 7 and 'refine' in manifest['timings']
    assert manifest['qa_report']['refine']['zones'][0]['view'] == 'front'
    assert result['preview_sheet'] == str(copy / 'brass-laptop_sheet.jpg') and Path(result['preview_sheet']).is_file()
    assert result['geometry_drift'] == [] and result['qa_report']['inspection']['nonManifoldEdges'] == 0
    assert 'surveyed 3 views' in said


def test_refine_in_place_without_normals_skips_moge_and_honours_an_explicit_prompt(refining, fake_comfy, tmp_path):
    config, blender = refining
    folder = make_asset(tmp_path / 'lib')
    result = refine_asset(config, str(folder / 'asset.json'), zones=1, resolution=256, prompt='a carved jade box', normal_strength=0.0, views='thumb')
    assert not result['copied'] and result['out_dir'] == str(folder)
    assert len(fake_comfy.prompts) == 1 and 'a carved jade box' in fake_comfy.prompts[0]['words']['inputs']['prompt']
    assert fake_comfy.problems == []
    project = blender.calls[1][1]
    assert project['views_mode'] == 'thumb' and not any('normal' in zone for zone in project['zones'])
    assert set(result['views']) == {'quarter'} and result['preview_sheet'] is None
    assert (folder / 'refine' / 'zone_0_sharp.png').is_file() and not (folder / 'refine' / 'zone_0_normal.png').exists()
    assert json.loads((folder / 'asset.json').read_text())['refined']['settings']['prompt'] == 'a carved jade box'


def test_refine_finds_assets_by_name_glb_or_folder(tmp_path):
    folder = make_asset(tmp_path / 'lib')
    config = Config(output_dir=tmp_path / 'lib', sources={})
    by_name = resolve_target(config, 'brass-laptop')
    assert by_name['glb'] == folder / 'brass-laptop.glb' and by_name['manifest']['prompt'].startswith('ornate')
    assert resolve_target(config, folder / 'brass-laptop.glb')['manifest'] is not None
    loose = tmp_path / 'loose'
    loose.mkdir()
    build_glb(loose / 'lantern_02.glb')
    found = resolve_target(config, loose)
    assert found['name'] == 'lantern_02' and found['manifest'] is None
    with pytest.raises(FoundryError):
        resolve_target(config, 'nothing-here')
    with pytest.raises(FoundryError, match='inside the asset'):
        staged(by_name, folder / 'refined')


def test_a_bare_glb_is_copied_with_its_textures_and_described_by_its_name(refining, fake_comfy, tmp_path):
    config, _ = refining
    loose = tmp_path / 'downloads'
    loose.mkdir()
    build_glb(loose / 'iron_lantern-2.glb')
    Image.new('RGB', (8, 8)).save(loose / 'iron_lantern-2_basecolor.jpg')
    Image.new('RGB', (8, 8)).save(loose / 'unrelated.png')
    result = refine_asset(config, loose / 'iron_lantern-2.glb', zones=1, resolution=256, out_dir=tmp_path / 'copy', views='none')
    copied = {path.name for path in (tmp_path / 'copy').iterdir()}
    assert {'iron_lantern-2.glb', 'iron_lantern-2_basecolor.jpg'} <= copied and 'unrelated.png' not in copied
    assert 'iron lantern' in fake_comfy.prompts[0]['words']['inputs']['prompt']
    assert result['qa_report']['triangles'] == 12 and result['views'] == {}


def test_refine_needs_blender(ready, tmp_path):
    folder = make_asset(tmp_path / 'lib')
    with pytest.raises(ConfigError, match='Blender was not found'):
        refine_asset(ready, folder)


def test_refine_cli_parses_every_flag():
    args = build_parser().parse_args(['refine', 'lamp', '--out', 'ab', '--zones', '3', '--resolution', '768', '--texture-res', '4096', '--prompt', 'a lamp', '--normal-strength', '0', '--seed', '7', '--views', 'thumb', '--json', '--local', '--gpu', '1'])
    assert (args.command, args.target, args.out, args.zones, args.resolution, args.texture_res, args.prompt, args.normal_strength, args.seed, args.views, args.json, args.local, args.gpu) == ('refine', 'lamp', 'ab', 3, 768, 4096, 'a lamp', 0.0, 7, 'thumb', True, True, '1')
    defaults = build_parser().parse_args(['refine', 'lamp'])
    assert (defaults.zones, defaults.resolution, defaults.texture_res, defaults.normal_strength, defaults.seed, defaults.views, defaults.out) == (2, 1024, None, 0.0, 42, 'all', None)
    with pytest.raises(SystemExit):
        build_parser().parse_args(['refine', 'lamp', '--texture-res', '3000'])


def test_refine_cli_json_prints_one_document(refining, capsys, tmp_path):
    config, _ = refining
    folder = make_asset(tmp_path / 'lib')
    code = main(['refine', str(folder), '--out', str(tmp_path / 'ab'), '--resolution', '256', '--zones', '1', '--json', '--comfy-url', config.comfy_url, '--blender', str(config.blender), '--cache-dir', str(config.cache_dir)])
    captured = capsys.readouterr()
    assert code == 0 and captured.err == ''
    result = json.loads(captured.out)
    assert result['ok'] and result['glb_path'] == str(tmp_path / 'ab' / 'brass-laptop.glb') and len(result['zones']) == 1


def test_refine_cli_text_output_names_the_asset(refining, capsys, tmp_path):
    config, _ = refining
    folder = make_asset(tmp_path / 'lib')
    code = main(['refine', str(folder), '--resolution', '256', '--zones', '1', '--views', 'none', '--comfy-url', config.comfy_url, '--blender', str(config.blender), '--cache-dir', str(config.cache_dir)])
    captured = capsys.readouterr()
    assert code == 0 and f"asset      {folder / 'brass-laptop.glb'}" in captured.out and 'zone 0: front view, 42% of the object' in captured.err


def test_refine_errors_are_json_when_asked(capsys, tmp_path):
    code = main(['refine', str(tmp_path / 'absent'), '--json', '--blender', str(tmp_path / 'blender')])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1 and payload['ok'] is False


def test_refine_forwards_over_ssh_when_a_gpu_machine_is_linked():
    linked = Config(remote_host='gpu-box', sources={})
    args = build_parser().parse_args(['refine', 'lamp'])
    assert forwards_over_ssh(args, linked)
    assert not forwards_over_ssh(build_parser().parse_args(['refine', 'lamp', '--local']), linked)
    assert not forwards_over_ssh(args, Config(sources={}))


def test_refine_over_ssh_uploads_runs_remotely_and_copies_the_result_back(tmp_path, capsys):
    from foundry3d import remote
    folder = make_asset(tmp_path / 'lib')
    config = Config(remote_host='gpu-box', output_dir=tmp_path / 'lib', sources={})
    calls = []

    def runner(command, **options):
        calls.append(command)
        if command[0] == 'ssh' and 'mkdir -p' in command[-1]:
            return SimpleNamespace(returncode=0, stdout='/home/someone/.foundry3d/uploads/refine-x\n', stderr='')
        if command[0] == 'scp' and command[-1].startswith('gpu-box:'):
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        if command[0] == 'scp':
            back = Path(command[-1]) / 'refined'
            back.mkdir()
            (back / 'brass-laptop.glb').write_bytes(b'refined')
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        if command[0] == 'ssh' and 'rm -rf' in command[-1]:
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        return SimpleNamespace(returncode=0, stdout=json.dumps({'ok': True, 'glb_path': '/home/someone/.foundry3d/uploads/refine-x/refined/brass-laptop.glb'}), stderr='')

    code = remote.refine_over_ssh(config, ['refine', str(folder), '--zones', '3', '--out', str(tmp_path / 'ab'), '--json'], str(folder), folder, tmp_path / 'ab', quiet=True, runner=runner)
    assert code == 0
    assert calls[1][:3] == ['scp', '-rq', '-o'] and calls[1][-2] == str(folder) and calls[1][-1] == 'gpu-box:/home/someone/.foundry3d/uploads/refine-x/'
    run = calls[2][-1]
    assert 'refine /home/someone/.foundry3d/uploads/refine-x/brass-laptop --zones 3 --json --out /home/someone/.foundry3d/uploads/refine-x/refined' in run and str(tmp_path / 'ab') not in run
    assert (tmp_path / 'ab' / 'brass-laptop.glb').read_bytes() == b'refined'
    assert 'rm -rf' in calls[-1][-1]
    assert json.loads(capsys.readouterr().out)['glb_path'] == str(tmp_path / 'ab' / 'brass-laptop.glb')


def test_refine_through_the_cli_reaches_the_ssh_path(monkeypatch, tmp_path):
    folder = make_asset(tmp_path / 'lib')
    seen = {}
    monkeypatch.setenv('FOUNDRY3D_REMOTE_HOST', 'gpu-box')
    monkeypatch.setattr('foundry3d.remote.refine_over_ssh', lambda config, argv, target, source, destination, quiet=False: seen.update(target=target, source=source, destination=destination) or 0)
    assert main(['refine', str(folder)]) == 0
    assert seen == {'target': str(folder), 'source': folder.resolve(), 'destination': folder.resolve()}
    assert cli.FORWARDED[-1] == 'refine'
