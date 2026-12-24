import json
from pathlib import Path

import pytest

from foundry3d.graphs import CHECKPOINTS, NODE_STAGES, STAGE_KEYS, ShapeSettings, aspect_size, cutout_graph, image_to_3d_graph, isolate_part_graph, remove_part_graph, required_nodes, text_to_image_graph, validate_graph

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
    for needed in ('RemoveBackground', 'MoGeInference', 'Trellis2Conditioning', 'Trellis2ShapeStage', 'Trellis2UpsampleStage', 'Trellis2TextureStage', 'VaeDecodeShapeTrellis', 'VaeDecodeTextureTrellis', 'BakeTextureFromVoxel', 'BakeNormalMapFromMesh', 'SaveGLB'):
        assert needed in classes
    assert 'Pixal3DConditioning' not in classes and 'MoGeGeometryToFOV' not in classes
    assert graph['seen']['inputs'] == {'clip_vision_model': ['eye', 0], 'image': ['subject', 0]}
    assert graph['subject']['inputs']['pad_factor'] == 1.0 and graph['subject']['inputs']['background'] == '#000000'
    assert graph['denoiser']['inputs']['unet_name'] == 'trellis_2_bf16.safetensors' and graph['eye']['inputs']['clip_name'] == 'dino_v3_vit_l.safetensors'
    assert graph['upsample_stage']['inputs']['target_resolution'] == 1024
    assert graph['paint']['inputs']['texture_size'] == 2048 and graph['charts']['inputs']['resolution'] == 2048 and graph['relief']['inputs']['resolution'] == 2048
    assert graph['shape']['inputs']['seed'] == 5 and graph['colour']['inputs']['seed'] == 6


def test_progress_map_only_names_real_nodes_and_known_stages():
    graph = image_to_3d_graph('a', 'b', 'c')
    assert set(NODE_STAGES) <= set(graph)
    assert set(NODE_STAGES.values()) == set(STAGE_KEYS[1:7])
    assert len(STAGE_KEYS) == 8


def test_checkpoints_are_the_nine_files_from_four_repos():
    assert len(CHECKPOINTS) == 9
    assert {c.repo for c in CHECKPOINTS} == {'Comfy-Org/Qwen-Image-2.1', 'Comfy-Org/BiRefNet', 'Comfy-Org/MoGe', 'Comfy-Org/TRELLIS.2'}
    assert all(c.url.startswith('https://huggingface.co/Comfy-Org/') and c.url.endswith('.safetensors') for c in CHECKPOINTS)
    named = {c.key: c for c in CHECKPOINTS}
    assert named['denoiser'].relative == 'diffusion_models/trellis_2_bf16.safetensors' and named['denoiser'].size == 10338297616
    assert named['eye'].relative == 'clip_vision/dino_v3_vit_l.safetensors' and named['eye'].size == 1212559776
    assert named['lens'].filename == 'moge_2_vitl_normal_fp16.safetensors'
    assert 'Trellis2Conditioning' in required_nodes() and 'Pixal3DConditioning' not in required_nodes()


def test_unknown_aspect_is_refused():
    assert aspect_size('3:4') == (880, 1168)
    with pytest.raises(ValueError):
        aspect_size('7:1')


def test_helper_graphs_share_no_node_names_with_the_progress_map():
    for graph in (text_to_image_graph('a', '', 1, 1024, 1024, 'p'), cutout_graph('a', 'p'), isolate_part_graph('a', 'b', '', 1, 'p'), remove_part_graph('a', 'b', '', 1, 'p')):
        assert not set(graph) & set(NODE_STAGES)


def test_each_voxel_tier_gets_its_tuned_cage_and_a_2048_atlas():
    for voxels, cage in ((512, 768), (1024, 768), (1536, 1024), (2048, 1280)):
        settings = ShapeSettings(voxels=voxels)
        solid = image_to_3d_graph('a', 'b', 'c', settings)['solid']['inputs']
        assert (solid['resolution'], solid['project_back'], solid['smooth_iters'], solid['sign_mode.qef']) == (cage, 0.7, 3, False)
        assert settings.atlas == 2048
    assert ShapeSettings(voxels=2048, cage=1024).cage == 1024 and ShapeSettings(project_back=0.0).project_back == 0.0


def test_the_cache_key_names_every_shape_setting():
    assert ShapeSettings().key() == [42, 1536, 1024, 700000, 2048, 2048, 0.7, 3]
    assert ShapeSettings(seed=5, voxels=1024).key() == [5, 1024, 768, 700000, 2048, 2048, 0.7, 3]
    assert ShapeSettings(voxels=2048).key() == [42, 2048, 1280, 700000, 2048, 2048, 0.7, 3]


def test_part_graphs_edit_the_picture_they_are_given():
    isolate = isolate_part_graph('crop.png', 'only the clasp', 'wood', 7, 'parts/x')
    remove = remove_part_graph('ref.png', ' brass clasp. ', 'blur', 9, 'parts/y', resolution=1168)
    for graph in (isolate, remove):
        assert validate_graph(graph, INFO) == []
    assert isolate['source']['inputs']['image'] == 'crop.png' and isolate['words']['inputs']['images.image_1'] == ['source', 0]
    assert isolate['words']['inputs']['prompt'] == 'only the clasp' and isolate['words']['inputs']['negative_prompt'] == 'wood'
    assert (isolate['canvas']['inputs']['width'], isolate['canvas']['inputs']['height']) == (1024, 1024) and isolate['sample']['inputs']['latent_image'] == ['canvas', 0]
    assert isolate['schedule']['inputs']['sigmas'].startswith('1.0, 0.978') and isolate['noise']['inputs']['noise_seed'] == 7
    assert isolate['save_part']['inputs']['filename_prefix'] == 'parts/x'
    assert 'remove the brass clasp from the object' in remove['words']['inputs']['prompt'] and remove['words']['inputs']['resolution'] == 1168
    assert remove['sample']['inputs']['latent_image'] == ['words', 2] and 'canvas' not in remove and remove['save_base']['inputs']['filename_prefix'] == 'parts/y'
