import json

import pytest
from PIL import Image

from conftest import subject_picture
from foundry3d.errors import ComfyError, FoundryError
from foundry3d.graphs import STAGE_KEYS
from foundry3d.image_to_3d import isolate
from foundry3d.pipeline import AssetResult, Foundry, slug
from foundry3d.prompt_to_image import studio_prompt


def test_prompt_runs_every_stage_over_http_and_returns_a_typed_result(ready, fake_comfy):
    events = []
    with Foundry(ready) as foundry:
        result = foundry.generate(prompt='carved wooden tankard with iron bands', tris=5000, on_event=events.append)
    assert isinstance(result, AssetResult) and result.passed
    assert result.glb_path.is_file() and result.preview_sheet.is_file() and result.reference_image.is_file()
    assert set(result.views) == {'front', 'quarter', 'side', 'back', 'top', 'detail', 'base_contact'}
    assert set(result.textures) == {'colour', 'finish', 'normal'}
    assert result.qa_report['nonManifoldEdges'] == 0 and result.qa_report['triangleBudget'] == 5000
    assert 'total' in result.timings and 'finish' in result.timings
    assert fake_comfy.problems == []
    kinds = [{node['class_type'] for node in graph.values()} for graph in fake_comfy.prompts]
    assert 'TextEncodeQwenImage21' in kinds[0] and 'MaskToImage' in kinds[1] and 'SaveGLB' in kinds[2]
    assert 'tankard' in fake_comfy.prompts[0]['words']['inputs']['prompt']
    assert len(fake_comfy.uploads) == 3
    finished = {event['stage'] for event in events if event['status'] in ('done', 'cached')}
    assert {'reference', 'cutout', 'finish'} <= finished
    assert (result.out_dir / 'asset.json').is_file()


def test_same_request_is_served_from_the_library(ready, fake_comfy):
    with Foundry(ready) as foundry:
        first = foundry.generate(prompt='a clay jug')
        sent = len(fake_comfy.prompts)
        events = []
        again = foundry.generate(prompt='a clay jug', on_event=events.append)
    assert again.cached and again.glb_path == first.glb_path and len(fake_comfy.prompts) == sent
    assert [event['status'] for event in events if event['status'] != 'preview'] == ['cached'] * len(STAGE_KEYS)


def test_changed_finish_reuses_the_raw_mesh_and_gets_its_own_folder(ready, fake_comfy):
    with Foundry(ready) as foundry:
        first = foundry.generate(prompt='a clay jug')
        sent = len(fake_comfy.prompts)
        second = foundry.generate(prompt='a clay jug', material='bronze', plinth='beveled')
    assert len(fake_comfy.prompts) == sent
    assert second.out_dir != first.out_dir and second.out_dir.name == 'a-clay-jug-2'
    assert second.qa_report['material'] == 'bronze' and second.qa_report['plinth'] == 'beveled'


def test_image_input_skips_the_reference_stage(ready, fake_comfy, tmp_path):
    picture = subject_picture(tmp_path / 'my lamp.png')
    events = []
    with Foundry(ready) as foundry:
        result = foundry.generate(image=picture, on_event=events.append)
    assert result.name == 'my-lamp' and result.prompt is None
    assert events[0]['stage'] == 'reference' and events[0]['status'] == 'skipped'
    assert all('TextEncodeQwenImage21' not in {n['class_type'] for n in graph.values()} for graph in fake_comfy.prompts)


def test_history_lists_assets_newest_first(ready):
    with Foundry(ready) as foundry:
        foundry.generate(prompt='first thing')
        foundry.generate(prompt='second thing')
        names = [asset.name for asset in foundry.history()]
    assert names == ['second-thing', 'first-thing']


def test_bad_requests_are_refused_before_any_work(ready, fake_comfy):
    foundry = Foundry(ready)
    with pytest.raises(ValueError):
        foundry.generate()
    with pytest.raises(ValueError):
        foundry.generate(prompt='x', material='chrome-plated')
    with pytest.raises(ValueError):
        foundry.generate(prompt='x', plinth='pyramid')
    with pytest.raises(TypeError):
        foundry.generate(prompt='x', trianglez=4)
    with pytest.raises(FoundryError):
        foundry.generate(image='/nowhere/missing.png')
    assert fake_comfy.prompts == []


def test_unreachable_server_is_a_clear_error(config):
    with pytest.raises(ComfyError, match='no ComfyUI server answered'):
        Foundry(config.with_overrides(comfy_url='http://127.0.0.1:9')).generate(prompt='x')


def test_comfy_execution_error_is_raised(ready, fake_comfy, monkeypatch):
    original = fake_comfy.history

    class Failing(dict):
        def __getitem__(self, key):
            return {'status': {'status_str': 'error', 'messages': [['execution_error', {'node_type': 'KSampler', 'exception_message': 'CUDA out of memory'}]]}, 'outputs': {}}
    fake_comfy.history = Failing(original)
    fake_comfy.history['prompt-1'] = {}
    with pytest.raises(ComfyError, match='CUDA out of memory'):
        Foundry(ready).generate(prompt='x')


def test_isolate_centres_the_subject_on_white_and_tints_the_backdrop(tmp_path):
    import numpy as np
    picture = Image.open(subject_picture(tmp_path / 'p.png'))
    size = picture.size[0]
    yy, xx = np.mgrid[:size, :size]
    plain, tinted = isolate(picture, (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (size * 0.3) ** 2)
    assert plain.size == tinted.size == (1024, 1024)
    assert plain.getpixel((4, 4)) == (255, 255, 255) and plain.getpixel((512, 512)) == (170, 96, 60)
    assert tinted.getpixel((4, 4)) == (170, 96, 60)


def test_empty_mask_is_refused(tmp_path):
    import numpy as np
    picture = Image.open(subject_picture(tmp_path / 'p.png'))
    with pytest.raises(FoundryError, match='no subject'):
        isolate(picture, np.zeros((256, 256), dtype=bool))


def test_studio_prompt_wraps_unless_raw():
    assert studio_prompt('a jug.').startswith('a jug. Studio product photograph')
    assert studio_prompt(' a jug ', raw=True) == 'a jug'
    assert slug('Ornate Roman terracotta oil-lamp, with relief handle!') == 'ornate-roman-terracotta-oil-lamp-with'


def test_manifest_round_trips(ready):
    with Foundry(ready) as foundry:
        made = foundry.generate(prompt='a brass bell')
    loaded = AssetResult.from_manifest(made.out_dir)
    assert loaded.glb_path == made.glb_path and loaded.request_key == made.request_key and loaded.settings['material'] == 'native'
    assert json.loads(json.dumps(loaded.to_dict()))['passed'] is True
