import io
import json
import stat

import pytest
from PIL import Image

from foundry3d.config import Config
from conftest import OPEN_CUBE, build_glb
from foundry3d.errors import ConfigError, FinishError, FoundryError, QualityError
from foundry3d.finish_mesh import SHEET_VERDICTS, VIEW_NAMES, FinishSettings, blender_version, contact_sheet, finish_mesh, judged, open_edges_of, scene_spec, verdict_of
from foundry3d.graphs import CHECKPOINTS, Checkpoint
from foundry3d.materials import MATERIALS, parse_colour, resolve_material
from foundry3d.setup_models import blender_check, doctor, download, gpu_check, present, setup, static_nodes

SMALL = Checkpoint('tiny', 'test file', 'Comfy-Org/Test', 'vae', 'tiny.safetensors', 10, 'MIT')


class Reply(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_dry_run_lists_every_checkpoint_and_downloads_nothing(tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError('a dry run must not open the network')
    report = setup(Config(models_dir=tmp_path / 'models', sources={}), dry_run=True, opener=refuse)
    assert len(report['checkpoints']) == 9 and all(entry['action'] == 'would download' for entry in report['checkpoints'])
    assert report['pending_bytes'] == sum(c.size for c in CHECKPOINTS) and 31.5e9 < report['pending_bytes'] < 32.5e9
    assert not (tmp_path / 'models').exists()


def test_setup_needs_a_models_folder():
    with pytest.raises(ConfigError):
        setup(Config(sources={}), dry_run=True)


def test_download_writes_into_the_comfyui_layout_and_checks_size(tmp_path):
    seen = {}

    def opener(request, timeout):
        seen['url'], seen['range'] = request.full_url, request.get_header('Range')
        return Reply(b'0123456789')
    target = download(SMALL, tmp_path, opener=opener)
    assert target == tmp_path / 'vae' / 'tiny.safetensors' and target.read_bytes() == b'0123456789'
    assert seen == {'url': 'https://huggingface.co/Comfy-Org/Test/resolve/main/vae/tiny.safetensors', 'range': None}
    assert present(SMALL, tmp_path) == 'present'


def test_download_resumes_a_partial_file(tmp_path):
    (tmp_path / 'vae').mkdir()
    (tmp_path / 'vae' / 'tiny.safetensors.part').write_bytes(b'0123')
    seen = {}

    def opener(request, timeout):
        seen['range'] = request.get_header('Range')
        return Reply(b'456789', 206)
    assert download(SMALL, tmp_path, opener=opener).read_bytes() == b'0123456789' and seen['range'] == 'bytes=4-'


def test_short_download_is_an_error_and_keeps_the_part(tmp_path):
    with pytest.raises(FoundryError, match='run setup again'):
        download(SMALL, tmp_path, opener=lambda request, timeout: Reply(b'0123'))
    assert present(SMALL, tmp_path) == 'missing' and (tmp_path / 'vae' / 'tiny.safetensors.part').is_file()


def test_gpu_check_grades_memory():
    assert gpu_check([{'name': 'RTX 3090', 'total_gb': 24.0, 'free_gb': 23.0}], 'here')['status'] == 'ok'
    assert gpu_check([{'name': 'RTX 5060 Ti', 'total_gb': 15.9, 'free_gb': 15.0}], 'here')['status'] == 'warn'
    assert gpu_check([{'name': 'GTX 1060', 'total_gb': 6.0, 'free_gb': 5.0}], 'here')['status'] == 'fail'
    assert gpu_check(None, 'here')['status'] == 'warn'


def fake_blender(tmp_path, version):
    path = tmp_path / 'blender'
    path.write_text(f'#!/bin/sh\necho "Blender {version}"\n')
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_blender_version_gate(tmp_path):
    new = fake_blender(tmp_path, '5.2.2')
    assert blender_version(new) == (5, 2, 2)
    assert blender_check(Config(blender=new, sources={}))['status'] == 'ok'
    old = fake_blender(tmp_path, '3.6.0')
    assert blender_check(Config(blender=old, sources={}))['status'] == 'fail'
    assert blender_check(Config(sources={}))['status'] == 'fail'


def test_local_doctor_finds_checkpoints_and_missing_nodes(tmp_path):
    comfy = tmp_path / 'ComfyUI'
    (comfy / 'comfy_extras').mkdir(parents=True)
    (comfy / 'comfy').mkdir()
    (comfy / 'main.py').write_text('')
    (comfy / 'comfyui_version.py').write_text('__version__ = "0.43.1"\n')
    (comfy / 'nodes.py').write_text('NODE = {"KSampler": 1, "LoadImage": 2}')
    assert 'Trellis2Conditioning' in static_nodes(comfy) and 'Pixal3DConditioning' not in static_nodes(comfy) and 'KSampler' not in static_nodes(comfy)
    report = doctor(Config(comfyui_dir=comfy, comfyui_python=fake_blender(tmp_path, '0'), models_dir=comfy / 'models', sources={}))
    by_name = {check['name']: check for check in report['checks']}
    assert by_name['comfyui']['status'] == 'ok' and '0.43.1' in by_name['comfyui']['detail']
    assert by_name['comfyui nodes']['status'] == 'fail' and by_name['checkpoints']['status'] == 'fail' and 'foundry3d setup' in by_name['checkpoints']['fix']
    assert report['ok'] is False


def test_material_presets_and_aliases():
    assert {'native', 'bronze', 'marble', 'terracotta', 'limestone', 'aged-wood', 'iron', 'gold', 'glass'} == set(MATERIALS)
    assert resolve_material('Wood').name == 'aged-wood' and resolve_material('Native PBR').name == 'native'
    assert MATERIALS['native'].tint is None and MATERIALS['native'].metallic is None and MATERIALS['native'].tint_strength == 0
    assert MATERIALS['bronze'].metallic > 0.5 and MATERIALS['marble'].metallic == 0.0
    assert parse_colour('#fff') == (1.0, 1.0, 1.0) and parse_colour('auto') is None
    with pytest.raises(ValueError):
        parse_colour('#12')


def test_scene_spec_carries_material_and_overrides(tmp_path):
    settings = FinishSettings(tris=9000, material='iron', roughness_scale=0.8, metallic_scale=0.5, ao_strength=0.3, plinth='cylinder', plinth_color='#404040', protect='none').validated()
    spec = scene_spec(settings, tmp_path / 'raw.glb', 'thing', tmp_path, 'abc', tmp_path / 'views')
    assert spec['tris'] == 9000 and spec['plinth'] == 'cylinder' and spec['ao_strength'] == 0.3 and spec['protect_strength'] == 0.0
    assert spec['look']['metallic'] == MATERIALS['iron'].metallic and spec['look']['roughness_scale'] == 0.8 and spec['look']['metallic_scale'] == 0.5
    assert spec['plinth_colour'] == pytest.approx((64 / 255,) * 3)
    native = scene_spec(FinishSettings(), tmp_path / 'raw.glb', 'thing', tmp_path, 'abc', None)
    assert native['look']['tint'] is None and native['look']['metallic'] is None and native['plinth'] == 'none' and native['views'] is None


@pytest.mark.parametrize('bad', [dict(tris=10), dict(texture=3000), dict(plinth='obelisk'), dict(base='0.9'), dict(base='sideways'), dict(protect='everything'), dict(size=0), dict(plinth_height=2)])
def test_invalid_finish_settings_are_refused(bad):
    with pytest.raises(ValueError):
        FinishSettings(**bad).validated()


def test_contact_sheet_has_seven_views_and_a_report_tile(tmp_path):
    views = {}
    for view in VIEW_NAMES:
        views[view] = tmp_path / f'{view}.jpg'
        Image.new('RGB', (160, 160), (90, 90, 90)).save(views[view])
    card = {'name': 'thing', 'passed': True, 'triangles': 1200, 'triangleBudget': 1500, 'solids': 1, 'nonManifoldEdges': 0, 'insideOutSolids': 0, 'size': [1, 0.5, 0.7], 'zMin': 0.0, 'material': 'native', 'plinth': 'none', 'textureSize': 1024}
    sheet = Image.open(contact_sheet(views, card, tmp_path / 'sheet.jpg'))
    assert sheet.size == (640, 320) and len(VIEW_NAMES) == 7
    assert sheet.getpixel((630, 310)) != sheet.getpixel((80, 80))


def test_finish_needs_blender_and_reports_its_failure(tmp_path, cube_glb):
    with pytest.raises(ConfigError, match='Blender was not found'):
        finish_mesh(Config(blender=tmp_path / 'absent', sources={}), cube_glb, 'x', tmp_path / 'out')
    broken = tmp_path / 'blender'
    broken.write_text('#!/bin/sh\necho "Error: Python: boom"\nexit 1\n')
    broken.chmod(broken.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(FinishError, match='boom'):
        finish_mesh(Config(blender=broken, sources={}), cube_glb, 'x', tmp_path / 'out')


def test_finish_driver_reads_the_card_links_occlusion_and_builds_the_sheet(tmp_path, cube_glb):
    out = tmp_path / 'out'
    script = tmp_path / 'blender'
    card = {'name': 'x', 'passed': True, 'problems': [], 'warnings': [], 'triangles': 12, 'triangleBudget': 15000, 'solids': 1, 'nonManifoldEdges': 0, 'insideOutSolids': 0, 'size': [1, 1, 1], 'zMin': 0.0, 'material': 'native', 'plinth': 'none', 'textureSize': 2048, 'textures': {'colour': 'x_basecolor.jpg'}}
    (tmp_path / 'card.json').write_text(json.dumps(card))
    Image.new('RGB', (32, 32)).save(tmp_path / 'view.jpg')
    copies = ' '.join(f'cp {tmp_path}/view.jpg {out}/views/x_{view}.jpg;' for view in VIEW_NAMES)
    script.write_text(f'#!/bin/sh\necho "[finish] did the work"\nmkdir -p {out}/views\ncp {cube_glb} {out}/x.glb\ncp {tmp_path}/card.json {out}/x.json\n{copies}\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    said = []
    result = finish_mesh(Config(blender=script, sources={}), cube_glb, 'x', out, log=said.append)
    assert said == ['did the work'] and result.glb == out / 'x.glb' and result.sheet.is_file() and len(result.views) == 7
    assert result.inspection['materials'][0]['occlusionTexture'] is True
    saved = json.loads((out / 'x.json').read_text())
    assert saved['passed'] and saved['inspection']['nonManifoldEdges'] == 0


def blender_that_leaves_open_edges(tmp_path, out):
    torn = build_glb(tmp_path / 'torn.glb', faces=OPEN_CUBE)
    card = {'name': 'x', 'passed': False, 'problems': ['4 non-manifold edges'], 'warnings': [], 'triangles': 10, 'triangleBudget': 15000, 'solids': 1, 'nonManifoldEdges': 4, 'insideOutSolids': 0, 'size': [1, 1, 1], 'zMin': 0.0, 'material': 'native', 'plinth': 'none', 'textureSize': 2048, 'textures': {'colour': 'x_basecolor.jpg'}}
    (tmp_path / 'card.json').write_text(json.dumps(card))
    Image.new('RGB', (32, 32)).save(tmp_path / 'view.jpg')
    copies = ' '.join(f'cp {tmp_path}/view.jpg {out}/views/x_{view}.jpg;' for view in VIEW_NAMES)
    script = tmp_path / 'blender'
    script.write_text(f'#!/bin/sh\necho "[finish] best effort: kept the cleanest mesh with 4 open edges"\nmkdir -p {out}/views\ncp {torn} {out}/x.glb\ncp {tmp_path}/card.json {out}/x.json\n{copies}\necho "quality gate failed: 4 non-manifold edges"\nexit 1\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_best_effort_finish_keeps_an_open_mesh_and_marks_it_warn(tmp_path, cube_glb):
    out = tmp_path / 'out'
    script = blender_that_leaves_open_edges(tmp_path, out)
    result = finish_mesh(Config(blender=script, sources={}), cube_glb, 'x', out, FinishSettings(strict=False))
    assert result.card['verdict'] == 'warn' and result.card['passed'] is False and result.card['openEdges'] == 4 and result.card['strict'] is False
    assert result.card['problems'] == ['4 non-manifold edges', 'exported file: 4 non-manifold edges']
    assert result.glb.is_file() and result.sheet.is_file() and len(result.views) == 7
    saved = json.loads((out / 'x.json').read_text())
    assert saved['verdict'] == 'warn' and saved['inspection']['nonManifoldEdges'] == 4
    amber = SHEET_VERDICTS['warn'][1]
    sheet = Image.open(result.sheet).convert('RGB')
    assert any(all(abs(a - b) < 40 for a, b in zip(sheet.getpixel((x, y)), amber)) for x in range(96, 128, 1) for y in range(32, 48))


def test_strict_finish_refuses_the_same_open_mesh_but_keeps_its_files(tmp_path, cube_glb):
    out = tmp_path / 'out'
    script = blender_that_leaves_open_edges(tmp_path, out)
    with pytest.raises(QualityError, match='4 non-manifold edges'):
        finish_mesh(Config(blender=script, sources={}), cube_glb, 'x', out, FinishSettings(strict=True))
    saved = json.loads((out / 'x.json').read_text())
    assert saved['verdict'] == 'fail' and saved['strict'] is True and (out / 'x.glb').is_file()


def test_verdicts_and_the_strict_flag_in_the_scene_spec(tmp_path):
    assert (judged(True, False), judged(True, True), judged(False, False), judged(False, True)) == ('pass', 'pass', 'warn', 'fail')
    assert verdict_of({'passed': True}) == 'pass' and verdict_of({'passed': False}) == 'fail' and verdict_of({'passed': False, 'verdict': 'warn'}) == 'warn'
    assert open_edges_of({'nonManifoldEdges': 0, 'inspection': {'nonManifoldEdges': 6}}) == 6 and open_edges_of({}) == 0
    assert FinishSettings().strict is False
    assert scene_spec(FinishSettings(), tmp_path / 'raw.glb', 'thing', tmp_path, 'abc', None)['strict'] is False
    assert scene_spec(FinishSettings(strict=True), tmp_path / 'raw.glb', 'thing', tmp_path, 'abc', None)['strict'] is True
