import json
import stat

import numpy as np
import pytest
from PIL import Image

from foundry3d.blender import manifold, texels
from foundry3d.config import Config
from foundry3d.finish_mesh import VIEW_NAMES, FinishSettings, finish_mesh, scene_spec, views_mode
from foundry3d.graphs import CAGE_SMOOTHING, NODE_SPANS, NODE_STAGES, image_to_3d_graph
from foundry3d.image_to_3d import RECIPE, shape_digest
from foundry3d.pipeline import Foundry, GenerateOptions, StageTracker


def running(events, stage):
    return [event['progress'] for event in events if event['stage'] == stage and event['status'] == 'running' and event['progress'] is not None]


def test_shape_passes_fill_one_continuous_bar():
    events = []
    tracker = StageTracker(events.append)
    tracker.enter('cutout')
    for node, progress in (('layout', None), ('layout', 0.5), ('layout', 1.0), ('layout_voxels', None), ('shape_stage', None), ('shape', None), ('shape', 0.5),
                           ('upsample_stage', None), ('upsample_stage', 0.9), ('detail', None), ('detail', 0.0), ('shape', 0.1), ('detail', 0.5), ('detail', 1.0)):
        tracker.node(node, progress)
    shown = running(events, 'shape')
    assert shown == [0.0, 0.075, 0.15, 0.15, 0.4, 0.65, 0.65, 0.65, 0.825, 1.0]
    assert shown == sorted(shown)


def test_texture_passes_fill_one_continuous_bar():
    events = []
    tracker = StageTracker(events.append)
    tracker.enter('decode')
    for node, progress in (('colour_stage', None), ('colour', None), ('colour', 0.5), ('colour', 1.0), ('colour_voxels', None), ('colour_voxels', 0.5),
                           ('paint', None), ('paint', 0.4), ('relief', None), ('relief', 0.5), ('paint', 1.0), ('save', None)):
        tracker.node(node, progress)
    shown = running(events, 'texture')
    assert shown == [0.0, 0.3, 0.6, 0.6, 0.7, 0.85, 0.925, 0.925]
    assert shown == sorted(shown) and tracker.current == 'texture'


def test_single_pass_stages_still_report_and_never_slide_back():
    events = []
    tracker = StageTracker(events.append)
    tracker.enter('cutout')
    for node, progress in (('surface', None), ('surface', 0.6), ('solid', None), ('solid', 0.2), ('solid', 0.9)):
        tracker.node(node, progress)
    assert running(events, 'decode') == [0.6, 0.6, 0.9]


def test_every_span_belongs_to_a_known_stage_and_spans_do_not_overlap():
    for stage in {'shape', 'texture'}:
        spans = sorted(span for node, span in NODE_SPANS.items() if NODE_STAGES[node] == stage)
        assert spans[0][0] == 0.0 and spans[-1][1] == 1.0
        assert all(left[1] == right[0] for left, right in zip(spans, spans[1:]))


def test_views_accept_true_false_and_named_modes():
    assert [views_mode(value) for value in (True, False, None, 'all', 'THUMB', ' none ')] == ['all', 'none', 'none', 'all', 'thumb', 'none']
    with pytest.raises(ValueError, match='views'):
        views_mode('sometimes')
    with pytest.raises(ValueError, match='views'):
        FinishSettings(views='sometimes').validated()
    assert FinishSettings(views='thumb').validated().views_mode == 'thumb'
    with pytest.raises(ValueError, match='views'):
        GenerateOptions(prompt='x', views='lots').finish_settings()


def test_views_spelled_either_way_share_one_cache_key():
    plain = GenerateOptions(prompt='a jug')
    assert plain.request_key() == GenerateOptions(prompt='a jug', views='all').request_key()
    assert GenerateOptions(prompt='a jug', views=False).request_key() == GenerateOptions(prompt='a jug', views='none').request_key()
    assert GenerateOptions(prompt='a jug', views='thumb').request_key() not in (plain.request_key(), GenerateOptions(prompt='a jug', views=False).request_key())


def test_scene_spec_names_the_view_mode(tmp_path):
    assert scene_spec(FinishSettings(views='thumb'), tmp_path / 'r.glb', 'x', tmp_path, '', tmp_path / 'views')['views_mode'] == 'thumb'
    assert scene_spec(FinishSettings(), tmp_path / 'r.glb', 'x', tmp_path, '', tmp_path / 'views')['views_mode'] == 'all'
    assert scene_spec(FinishSettings(views=False), tmp_path / 'r.glb', 'x', tmp_path, '', None)['views_mode'] == 'none'


def blender_that_renders_every_view(tmp_path, out):
    card = {'name': 'x', 'passed': True, 'problems': [], 'warnings': [], 'triangles': 12, 'triangleBudget': 15000, 'solids': 1, 'nonManifoldEdges': 0, 'insideOutSolids': 0, 'size': [1, 1, 1], 'zMin': 0.0, 'material': 'native', 'plinth': 'none', 'textureSize': 2048, 'textures': {'colour': 'x_basecolor.jpg'}}
    (tmp_path / 'card.json').write_text(json.dumps(card))
    Image.new('RGB', (32, 32)).save(tmp_path / 'view.jpg')
    copies = ' '.join(f'cp {tmp_path}/view.jpg {out}/views/x_{view}.jpg;' for view in VIEW_NAMES)
    script = tmp_path / 'blender'
    script.write_text(f'#!/bin/sh\nmkdir -p {out}/views\ncp {tmp_path}/cube.glb {out}/x.glb\ncp {tmp_path}/card.json {out}/x.json\n{copies}\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return Config(blender=script, sources={})


def test_thumb_mode_keeps_one_view_and_makes_no_sheet(tmp_path, cube_glb):
    out = tmp_path / 'out'
    config = blender_that_renders_every_view(tmp_path, out)
    full = finish_mesh(config, cube_glb, 'x', out)
    assert set(full.views) == set(VIEW_NAMES) and full.sheet.is_file()
    thumb = finish_mesh(config, cube_glb, 'x', out, FinishSettings(views='thumb'))
    assert set(thumb.views) == {'quarter'} and thumb.sheet is None and not (out / 'x_sheet.jpg').exists()
    bare = finish_mesh(config, cube_glb, 'x', out, FinishSettings(views='none'))
    assert bare.views == {} and bare.sheet is None


def test_thumb_mode_flows_from_generate_to_the_manifest(ready, monkeypatch):
    import foundry3d.pipeline
    seen = []
    real = foundry3d.pipeline.finish_mesh

    def watching(config, raw, name, out, settings, *rest, **named):
        seen.append(settings.views_mode)
        return real(config, raw, name, out, settings, *rest, **named)
    monkeypatch.setattr(foundry3d.pipeline, 'finish_mesh', watching)
    with Foundry(ready) as foundry:
        result = foundry.generate(prompt='a small lamp', views='thumb')
    assert seen == ['thumb'] and result.settings['views'] == 'thumb'


def test_the_cli_takes_a_views_mode(ready, capsys, tmp_path):
    from foundry3d.cli import main
    common = ['--comfy-url', ready.comfy_url, '--blender', str(ready.blender), '--cache-dir', str(ready.cache_dir), '--json']
    for words, expected in ((['--views', 'thumb'], 'thumb'), (['--no-views'], False), ([], True)):
        assert main(['generate', 'a tiny stool', '--out', str(tmp_path / 'lib'), *words, *common]) == 0
        assert json.loads(capsys.readouterr().out)['settings']['views'] == expected


def test_pull_fill_reaches_every_gap_and_keeps_known_texels():
    values = np.zeros((64, 64, 3), dtype=np.float32)
    known = np.zeros((64, 64), dtype=bool)
    values[10:20, 10:20], known[10:20, 10:20] = (1.0, 0.5, 0.25), True
    values[40:50, 40:50], known[40:50, 40:50] = (0.0, 0.0, 1.0), True
    filled = texels.pulled(values, known, (0.3, 0.3, 0.3))
    assert filled.shape == values.shape and filled.dtype == np.float32
    assert np.array_equal(filled[known], values[known])
    assert np.allclose(filled[12, 22], (1.0, 0.5, 0.25)) and np.allclose(filled[52, 45], (0.0, 0.0, 1.0))
    assert not np.isnan(filled).any() and (filled[~known].max(axis=-1) > 0).all()


def test_pull_fill_handles_odd_sizes_flat_grids_and_empty_masks():
    values = np.arange(35, dtype=np.float32).reshape(5, 7)
    known = np.zeros((5, 7), dtype=bool)
    known[2, 3] = True
    flat = texels.pulled(values, known, 9.0)
    assert flat.shape == (5, 7) and np.allclose(flat, values[2, 3])
    empty = texels.pulled(np.zeros((4, 4, 2)), np.zeros((4, 4), dtype=bool), (0.6, 0.0))
    assert np.allclose(empty[..., 0], 0.6) and np.allclose(empty[..., 1], 0.0)


def test_pull_fill_is_fast_at_full_atlas_size():
    import time
    values = np.random.default_rng(1).random((2048, 2048, 3), dtype=np.float32)
    known = np.random.default_rng(2).random((2048, 2048)) > 0.4
    started = time.time()
    texels.pulled(values, known, (0.5, 0.5, 0.5))
    assert time.time() - started < 10


def report(folds, edges=0, tris=15000):
    return {'volume': 1.0, 'triangles': tris, 'solids': 1, 'nonManifoldEdges': edges, 'insideOutSolids': 0, 'foldedFaces': folds}


def test_a_watertight_mesh_with_a_few_folds_is_accepted_at_once():
    assert manifold.tolerable(report(25, tris=1000), 1000) and not manifold.tolerable(report(26, tris=1000), 1000)
    assert manifold.tolerable(report(250), 100000) and not manifold.tolerable(report(251), 100000)
    assert manifold.settled(report(30), 15000, 0.1) and not manifold.settled(report(30, edges=2), 15000, 0.1)
    assert not manifold.settled(report(400), 15000, 0.1) and manifold.closed(report(400), 15000, 0.1)
    assert manifold.WATERTIGHT_TRIES == 2


def test_cage_smoothing_no_longer_melts_small_reliefs():
    graph = image_to_3d_graph('a.png', 'b.png', 'p')
    assert graph['solid']['inputs']['smooth_iters'] == CAGE_SMOOTHING == 4
    assert RECIPE >= 2


def test_raw_mesh_cache_key_moves_with_the_recipe(tmp_path, monkeypatch):
    import foundry3d.image_to_3d
    picture = tmp_path / 'p.png'
    Image.new('RGB', (8, 8)).save(picture)
    from foundry3d.graphs import ShapeSettings
    now = shape_digest(picture, ShapeSettings())
    monkeypatch.setattr(foundry3d.image_to_3d, 'RECIPE', 1)
    assert shape_digest(picture, ShapeSettings()) != now
