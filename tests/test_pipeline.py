import json

import pytest
from PIL import Image

from conftest import subject_picture
from foundry3d.errors import ComfyError, FinishError, FoundryError, QualityError
from foundry3d.graphs import STAGE_KEYS
from foundry3d.image_to_3d import isolate
from foundry3d.pipeline import MANIFEST, AssetResult, Foundry, GenerateOptions, discard_unfinished, slug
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


def test_material_prompt_folds_into_the_picture_prompt_and_its_own_key(ready, fake_comfy):
    with Foundry(ready) as foundry:
        result = foundry.generate(prompt='a carved dragon.', material_prompt='  frosted jade ')
    sent = fake_comfy.prompts[0]['words']['inputs']['prompt']
    assert 'a carved dragon, made of frosted jade' in sent
    assert result.prompt == 'a carved dragon.' and result.name == 'a-carved-dragon'
    assert result.settings['material'] == 'native' and result.settings['material_prompt'] == 'frosted jade'
    assert result.qa_report['material'] == 'native'
    plain = GenerateOptions(prompt='a carved dragon.')
    assert plain.request_key() != GenerateOptions(prompt='a carved dragon.', material_prompt='frosted jade').request_key()
    assert plain.request_key() == GenerateOptions(prompt='a carved dragon.', material_prompt=None).request_key()
    assert result.request_key == GenerateOptions(prompt='a carved dragon.', material_prompt='frosted jade').request_key()


def test_raw_material_prompt_is_appended_and_images_refuse_it(ready, fake_comfy, tmp_path):
    with Foundry(ready) as foundry:
        foundry.generate(prompt='a jug', material_prompt='brushed copper', raw_prompt=True)
        assert fake_comfy.prompts[0]['words']['inputs']['prompt'].startswith('a jug, brushed copper')
        with pytest.raises(ValueError, match='pick a material preset'):
            foundry.generate(image=subject_picture(tmp_path / 'p.png'), material_prompt='brushed copper')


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
    assert studio_prompt('a jug.').startswith('a jug. Studio product photo')
    assert studio_prompt(' a jug ', raw=True) == 'a jug'
    assert slug('Ornate Roman terracotta oil-lamp, with relief handle!') == 'ornate-roman-terracotta-oil-lamp-with'


def test_manifest_round_trips(ready):
    with Foundry(ready) as foundry:
        made = foundry.generate(prompt='a brass bell')
    loaded = AssetResult.from_manifest(made.out_dir)
    assert loaded.glb_path == made.glb_path and loaded.request_key == made.request_key and loaded.settings['material'] == 'native'
    assert json.loads(json.dumps(loaded.to_dict()))['passed'] is True


def test_best_effort_asset_reaches_the_library_marked_warn(torn, fake_comfy):
    with Foundry(torn) as foundry:
        made = foundry.generate(prompt='a pair of shoes')
        sent = len(fake_comfy.prompts)
        again = foundry.generate(prompt='a pair of shoes')
        listed = foundry.history()
    assert made.verdict == 'warn' and not made.passed and made.glb_path.is_file() and (made.out_dir / MANIFEST).is_file()
    assert made.qa_report['openEdges'] == 4 and made.to_dict()['verdict'] == 'warn'
    assert again.cached and len(fake_comfy.prompts) == sent
    assert [(asset.name, asset.verdict) for asset in listed] == [('a-pair-of-shoes', 'warn')]


def test_strict_refuses_what_best_effort_accepts_and_keeps_the_files(torn):
    with Foundry(torn) as foundry:
        with pytest.raises(QualityError, match='4 non-manifold edges'):
            foundry.generate(prompt='a pair of shoes', strict=True)
        folder = torn.output_dir / 'a-pair-of-shoes'
        assert (folder / 'a-pair-of-shoes.glb').is_file() and not (folder / MANIFEST).is_file()
        made = foundry.generate(prompt='a pair of shoes')
        assert made.verdict == 'warn' and made.out_dir == folder
        with pytest.raises(QualityError):
            foundry.generate(prompt='a pair of shoes', strict=True)


def test_strict_is_not_part_of_the_request_key():
    assert GenerateOptions(prompt='x').request_key() == GenerateOptions(prompt='x', strict=True).request_key()
    assert GenerateOptions(prompt='x').strict is False and GenerateOptions(prompt='x', strict=True).finish_settings().strict is True


def test_old_manifests_without_a_verdict_still_read_pass_or_fail(ready):
    with Foundry(ready) as foundry:
        made = foundry.generate(prompt='a brass bell')
    assert made.verdict == 'pass' and made.usable(strict=True)
    failed = AssetResult.from_manifest(made.out_dir)
    failed.qa_report = {'passed': False}
    assert failed.verdict == 'fail' and not failed.usable(strict=False)


def test_failed_finish_leaves_no_half_folder_behind(broken):
    with Foundry(broken) as foundry:
        with pytest.raises(FinishError, match='no closed mesh'):
            foundry.generate(prompt='a doomed thing')
    assert not (broken.output_dir / 'a-doomed-thing').exists() and list(broken.output_dir.iterdir()) == []


def test_failed_finish_never_removes_what_it_did_not_write(broken):
    folder = broken.output_dir / 'mine'
    folder.mkdir(parents=True)
    (folder / 'notes.txt').write_text('keep me')
    (folder / 'sketches').mkdir()
    with Foundry(broken) as foundry:
        with pytest.raises(FinishError):
            foundry.generate(prompt='a doomed thing', name='mine')
    assert sorted(path.name for path in folder.iterdir()) == ['notes.txt', 'sketches']


def test_failed_rerun_keeps_a_finished_asset(ready, monkeypatch):
    import foundry3d.pipeline
    from conftest import broken_finish
    with Foundry(ready) as foundry:
        made = foundry.generate(prompt='a brass bell')
        monkeypatch.setattr(foundry3d.pipeline, 'finish_mesh', broken_finish)
        with pytest.raises(FinishError):
            foundry.generate(prompt='a brass bell', force=True)
    assert made.glb_path.is_file() and (made.out_dir / MANIFEST).is_file()


def test_discard_unfinished_is_guarded(tmp_path):
    fresh = tmp_path / 'fresh'
    (fresh / 'build').mkdir(parents=True)
    (fresh / 'reference.png').write_bytes(b'x')
    assert discard_unfinished(fresh, True, []) is True and not fresh.exists()
    finished = tmp_path / 'finished'
    finished.mkdir()
    (finished / MANIFEST).write_text('{}')
    assert discard_unfinished(finished, True, [finished / MANIFEST]) is False and (finished / MANIFEST).is_file()
    shared = tmp_path / 'shared'
    (shared / 'build').mkdir(parents=True)
    (shared / 'reference.png').write_bytes(b'x')
    (shared / 'theirs.txt').write_text('keep')
    outside = tmp_path / 'outside.txt'
    outside.write_text('keep')
    nested = shared / 'deep' / 'file.txt'
    nested.parent.mkdir()
    nested.write_text('keep')
    assert discard_unfinished(shared, False, [shared / 'build', shared / 'reference.png', outside, nested, tmp_path]) is False
    assert sorted(path.name for path in shared.iterdir()) == ['deep', 'theirs.txt'] and outside.is_file() and nested.is_file()
    emptied = tmp_path / 'emptied'
    (emptied / 'build').mkdir(parents=True)
    assert discard_unfinished(emptied, False, [emptied / 'build']) is True and not emptied.exists()
    assert discard_unfinished(tmp_path / 'absent', True, []) is False and tmp_path.is_dir()


def test_each_voxel_tier_asks_for_its_own_cage_on_a_2048_atlas():
    fine = GenerateOptions(prompt='a lantern', voxels=2048, tris=50000).shape_settings()
    assert (fine.voxels, fine.cage, fine.project_back, fine.smooth_iters, fine.atlas) == (2048, 1280, 0.7, 3, 2048)
    usual = GenerateOptions(prompt='a lantern').shape_settings()
    assert (usual.voxels, usual.cage, usual.project_back, usual.smooth_iters, usual.atlas) == (1536, 1024, 0.7, 3, 2048)
    draft = GenerateOptions(prompt='a lantern', voxels=1024).shape_settings()
    assert (draft.cage, draft.project_back, draft.smooth_iters, draft.atlas) == (768, 0.7, 3, 2048)
    assert GenerateOptions(prompt='a lantern', voxels=2048).request_key() != GenerateOptions(prompt='a lantern').request_key()
