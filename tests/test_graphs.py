import json
from pathlib import Path

import pytest

from foundry3d.graphs import CHECKPOINTS, NODE_STAGES, STAGE_KEYS, ShapeSettings, aspect_size, cutout_graph, image_to_3d_graph, required_nodes, text_to_image_graph, validate_graph

INFO = json.loads((Path(__file__).parent / 'fixtures' / 'object_info.json').read_text())


def test_every_graph_matches_the_recorded_node_schemas():
    for graph in (text_to_image_graph('a lamp', 'floor', 7, 1024, 1024, 'p'), cutout_graph('in.png', 'p'), image_to_3d_graph('a.png', 'b.png', 'p')):
        assert validate_graph(graph, INFO) == []


def test_validation_reports_a_missing_node_and_a_bad_input():
    graph = text_to_image_graph('a', '', 1, 1024, 1024, 'p')
    graph['save_picture']['inputs']['nonsense'] = 1
    info = {k: v for k, v in INFO.items() if k != 'VAEDecode'}
    problems = validate_graph(graph, info)
    assert any('VAEDecode is not installed' in p for p in problems)
    assert any("no input 'nonsense'" in p for p in problems)


def test_text_graph_carries_prompt_seed_size_and_guidance():
    graph = text_to_image_graph('a tankard', 'hands', 99, 832, 1248, 'out/x', 2.5)
    assert graph['words']['inputs']['prompt'] == 'a tankard'
    assert graph['words']['inputs']['negative_prompt'] == 'hands'
    assert graph['noise']['inputs']['noise_seed'] == 99
    assert (graph['canvas']['inputs']['width'], graph['canvas']['inputs']['height']) == (832, 1248)
    assert graph['guider']['inputs']['cfg'] == 2.5
    assert graph['save_picture']['inputs']['filename_prefix'] == 'out/x'


def test_shape_graph_runs_all_named_models():
    graph = image_to_3d_graph('plain.png', 'tint.png', 'raw/x', ShapeSettings(seed=5, voxels=1024))
    classes = {node['class_type'] for node in graph.values()}
    for needed in ('RemoveBackground', 'MoGeInference', 'MoGeGeometryToFOV', 'Pixal3DConditioning', 'Trellis2ShapeStage', 'Trellis2UpsampleStage', 'Trellis2TextureStage', 'VaeDecodeShapeTrellis', 'VaeDecodeTextureTrellis', 'BakeTextureFromVoxel', 'BakeNormalMapFromMesh', 'SaveGLB'):
        assert needed in classes
    assert graph['seen']['inputs']['camera_angle_x'] == ['fov', 0]
    assert graph['upsample_stage']['inputs']['target_resolution'] == 1024
    assert graph['paint']['inputs']['texture_size'] == 4096 and graph['relief']['inputs']['resolution'] == 2048
    assert graph['shape']['inputs']['seed'] == 5 and graph['colour']['inputs']['seed'] == 6


def test_progress_map_only_names_real_nodes_and_known_stages():
    graph = image_to_3d_graph('a', 'b', 'c')
    assert set(NODE_STAGES) <= set(graph)
    assert set(NODE_STAGES.values()) == set(STAGE_KEYS[1:7])
    assert len(STAGE_KEYS) == 8


def test_checkpoints_are_the_nine_files_from_five_repos():
    assert len(CHECKPOINTS) == 9
    assert {c.repo for c in CHECKPOINTS} == {'Comfy-Org/Qwen-Image-2.1', 'Comfy-Org/BiRefNet', 'Comfy-Org/MoGe', 'Comfy-Org/Pixal3D', 'Comfy-Org/TRELLIS.2'}
    assert all(c.url.startswith('https://huggingface.co/Comfy-Org/') and c.url.endswith('.safetensors') for c in CHECKPOINTS)
    assert 'Pixal3DConditioning' in required_nodes()


def test_unknown_aspect_is_refused():
    assert aspect_size('3:4') == (880, 1168)
    with pytest.raises(ValueError):
        aspect_size('7:1')


def test_helper_graphs_share_no_node_names_with_the_progress_map():
    for graph in (text_to_image_graph('a', '', 1, 1024, 1024, 'p'), cutout_graph('a', 'p')):
        assert not set(graph) & set(NODE_STAGES)


def test_2048_voxels_choose_the_fine_cage_and_1536_keeps_the_fast_one():
    fine = image_to_3d_graph('a', 'b', 'c', ShapeSettings(voxels=2048))['solid']['inputs']
    assert (fine['resolution'], fine['project_back'], fine['smooth_iters'], fine['sign_mode.qef']) == (1280, 0.7, 3, False)
    fast = image_to_3d_graph('a', 'b', 'c', ShapeSettings(voxels=1536))['solid']['inputs']
    assert (fast['resolution'], fast['project_back'], fast['smooth_iters'], fast['sign_mode.qef']) == (768, 0.0, 12, False)
    assert ShapeSettings(voxels=1024).cage == 768 and ShapeSettings(voxels=2048, cage=1024).cage == 1024


def test_the_fine_cage_moves_the_cache_key_but_1536_keys_do_not_churn():
    assert ShapeSettings().key() == [42, 1536, 768, 700000, 4096, 2048]
    assert ShapeSettings(seed=5, voxels=1024).key() == [5, 1024, 768, 700000, 4096, 2048]
    assert ShapeSettings(voxels=2048).key() == [42, 2048, 1280, 700000, 4096, 2048, 0.7, 3]
