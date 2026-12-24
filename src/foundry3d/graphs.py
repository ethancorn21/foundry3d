from __future__ import annotations

from dataclasses import dataclass

HF = 'https://huggingface.co'
TURBO_SIGMAS = '1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0'
SUBJECT_SIDE = 1024
ASPECTS = {'1:1': (1024, 1024), '4:5': (912, 1136), '3:4': (880, 1168), '2:3': (832, 1248), '5:4': (1136, 912), '4:3': (1168, 880), '3:2': (1248, 832)}


@dataclass(frozen=True)
class Checkpoint:
    key: str
    role: str
    repo: str
    folder: str
    filename: str
    size: int
    license: str

    @property
    def url(self) -> str:
        return f'{HF}/{self.repo}/resolve/main/{self.folder}/{self.filename}'

    @property
    def relative(self) -> str:
        return f'{self.folder}/{self.filename}'


CHECKPOINTS = (
    Checkpoint('image', 'Qwen-Image 2.1 Turbo diffusion model', 'Comfy-Org/Qwen-Image-2.1', 'diffusion_models', 'qwen_image_2.1_turbo_int8_convrot.safetensors', 7256787829, 'Qwen Research License'),
    Checkpoint('image_text', 'Qwen3-VL 8B text encoder', 'Comfy-Org/Qwen-Image-2.1', 'text_encoders', 'qwen3vl_8b_int8_convrot.safetensors', 9350798360, 'Qwen Research License'),
    Checkpoint('image_vae', 'Qwen-Image 2.1 VAE', 'Comfy-Org/Qwen-Image-2.1', 'vae', 'qwen_image_2.1_vae_bf16.safetensors', 675509688, 'Qwen Research License'),
    Checkpoint('cutout', 'BiRefNet background removal', 'Comfy-Org/BiRefNet', 'background_removal', 'birefnet.safetensors', 444473596, 'MIT'),
    Checkpoint('lens', 'MoGe-2 ViT-L geometry and field of view', 'Comfy-Org/MoGe', 'geometry_estimation', 'moge_2_vitl_normal_fp16.safetensors', 661859924, 'MIT'),
    Checkpoint('eye', 'DINOv3 ViT-L vision encoder', 'Comfy-Org/TRELLIS.2', 'clip_vision', 'dino_v3_vit_l.safetensors', 1212559776, 'DINOv3 License'),
    Checkpoint('denoiser', 'TRELLIS.2 BF16 structure, shape and texture denoiser', 'Comfy-Org/TRELLIS.2', 'diffusion_models', 'trellis_2_bf16.safetensors', 10338297616, 'MIT'),
    Checkpoint('shape', 'TRELLIS.2 shape VAE', 'Comfy-Org/TRELLIS.2', 'vae', 'trellis_2_shape_vae_bf16.safetensors', 1095844024, 'MIT'),
    Checkpoint('colour', 'TRELLIS.2 texture VAE', 'Comfy-Org/TRELLIS.2', 'vae', 'trellis_2_texture_vae_bf16.safetensors', 948461364, 'MIT'),
)
MODELS = {c.key: c.filename for c in CHECKPOINTS}

STAGES = (
    ('reference', 'Reference image', 'Qwen-Image 2.1'),
    ('cutout', 'Cutout', 'BiRefNet'),
    ('camera', 'Camera', 'MoGe-2'),
    ('vision', 'Vision features', 'DINOv3'),
    ('shape', 'Shape', 'TRELLIS.2 1536³ O-Voxel'),
    ('decode', 'Surface', 'TRELLIS.2 shape VAE'),
    ('texture', 'PBR texture', 'TRELLIS.2 texture VAE'),
    ('finish', 'Game-ready finish', 'Blender'),
)
STAGE_KEYS = tuple(key for key, _, _ in STAGES)
NODE_STAGES = {
    'mask': 'cutout', 'subject': 'cutout',
    'depth': 'camera',
    'seen': 'vision',
    'layout': 'shape', 'layout_voxels': 'shape', 'shape_stage': 'shape', 'shape': 'shape', 'upsample_stage': 'shape', 'detail': 'shape',
    'surface': 'decode', 'solid': 'decode', 'dense': 'decode', 'smooth': 'decode', 'charts': 'decode',
    'colour_stage': 'texture', 'colour': 'texture', 'colour_voxels': 'texture', 'paint': 'texture', 'relief': 'texture', 'dressed': 'texture', 'final': 'texture', 'save': 'texture',
}
NODE_SPANS = {
    'layout': (0.0, 0.15), 'shape': (0.15, 0.65), 'detail': (0.65, 1.0),
    'colour': (0.0, 0.6), 'paint': (0.6, 0.85), 'relief': (0.85, 1.0),
}
SPANNED_STAGES = frozenset(NODE_STAGES[node] for node in NODE_SPANS)
PREVIEW_TAPS = {'save_points': 'points', 'save_voxels': 'voxels', 'save_clay': 'clay', 'save_painted': 'painted'}
PREVIEW_CLASSES = ('MoGePointMapToMesh', 'Foundry3DSaveVoxels', 'PaintMesh')
POINT_STRIDE = 6
CAGES = ((1024, (768, 0.7, 3)), (1536, (1024, 0.7, 3)), (None, (1280, 0.7, 3)))
CLAY_FACES = 15000
PAINTED_FACES = 60000


@dataclass(frozen=True)
class ShapeSettings:
    seed: int = 42
    voxels: int = 1536
    cage: int | None = None
    faces: int = 700000
    atlas: int = 2048
    relief: int = 2048
    project_back: float | None = None
    smooth_iters: int | None = None

    def __post_init__(self):
        for name, value in zip(('cage', 'project_back', 'smooth_iters'), tuned_cage(self.voxels)):
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)

    def key(self) -> list:
        return [self.seed, self.voxels, self.cage, self.faces, self.atlas, self.relief, self.project_back, self.smooth_iters]


def tuned_cage(voxels: int) -> tuple:
    return next(cage for most, cage in CAGES if most is None or voxels <= most)


def aspect_size(aspect: str) -> tuple[int, int]:
    if aspect not in ASPECTS:
        raise ValueError(f"unknown aspect ratio '{aspect}'; choose one of {', '.join(ASPECTS)}")
    return ASPECTS[aspect]


def text_to_image_graph(prompt: str, negative: str, seed: int, width: int, height: int, prefix: str, guidance: float = 1.0) -> dict:
    return {
        'model': {'class_type': 'UNETLoader', 'inputs': {'unet_name': MODELS['image'], 'weight_dtype': 'default'}},
        'cached': {'class_type': 'QwenImage21Cache', 'inputs': {'model': ['model', 0], 'device': 'auto', 'dtype': 'default'}},
        'reader': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': MODELS['image_text'], 'type': 'qwen_image', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': MODELS['image_vae']}},
        'words': {'class_type': 'TextEncodeQwenImage21', 'inputs': {'clip': ['reader', 0], 'prompt': prompt, 'negative_prompt': negative, 'resolution': max(width, height)}},
        'canvas': {'class_type': 'EmptyLatentImage', 'inputs': {'width': width, 'height': height, 'batch_size': 1}},
        'noise': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': seed}},
        'guider': {'class_type': 'CFGGuider', 'inputs': {'model': ['cached', 0], 'positive': ['words', 0], 'negative': ['words', 1], 'cfg': guidance}},
        'stepper': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
        'schedule': {'class_type': 'ManualSigmas', 'inputs': {'sigmas': TURBO_SIGMAS}},
        'sample': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['noise', 0], 'guider': ['guider', 0], 'sampler': ['stepper', 0], 'sigmas': ['schedule', 0], 'latent_image': ['canvas', 0]}},
        'decoded': {'class_type': 'VAEDecode', 'inputs': {'samples': ['sample', 0], 'vae': ['vae', 0]}},
        'save_picture': {'class_type': 'SaveImage', 'inputs': {'images': ['decoded', 0], 'filename_prefix': prefix}},
    }


def detail_sharpen_graph(picture: str, prompt: str, negative: str, seed: int, resolution: int, prefix: str, guidance: float = 1.0) -> dict:
    return {
        'model': {'class_type': 'UNETLoader', 'inputs': {'unet_name': MODELS['image'], 'weight_dtype': 'default'}},
        'cached': {'class_type': 'QwenImage21Cache', 'inputs': {'model': ['model', 0], 'device': 'auto', 'dtype': 'default'}},
        'reader': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': MODELS['image_text'], 'type': 'qwen_image', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': MODELS['image_vae']}},
        'source': {'class_type': 'LoadImage', 'inputs': {'image': picture}},
        'words': {'class_type': 'TextEncodeQwenImage21', 'inputs': {'clip': ['reader', 0], 'vae': ['vae', 0], 'prompt': prompt, 'negative_prompt': negative, 'resolution': resolution, 'images.image_1': ['source', 0]}},
        'noise': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': seed}},
        'guider': {'class_type': 'CFGGuider', 'inputs': {'model': ['cached', 0], 'positive': ['words', 0], 'negative': ['words', 1], 'cfg': guidance}},
        'stepper': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
        'schedule': {'class_type': 'ManualSigmas', 'inputs': {'sigmas': TURBO_SIGMAS}},
        'sample': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['noise', 0], 'guider': ['guider', 0], 'sampler': ['stepper', 0], 'sigmas': ['schedule', 0], 'latent_image': ['words', 2]}},
        'decoded': {'class_type': 'VAEDecode', 'inputs': {'samples': ['sample', 0], 'vae': ['vae', 0]}},
        'save_sharp': {'class_type': 'SaveImage', 'inputs': {'images': ['decoded', 0], 'filename_prefix': prefix}},
    }


REMOVE_TEMPLATE = 'Edit Image 1: completely remove the {part} from the object, filling the area seamlessly with the same continuous surrounding surface, material, grain, seams and edges. Keep the exact same object shape, angle, lighting, colours and plain studio background identical to Image 1.'


def _edit_graph(picture: str, prompt: str, negative: str, seed: int, resolution: int, latent: list, save: str, prefix: str, extra: dict) -> dict:
    return {
        'model': {'class_type': 'UNETLoader', 'inputs': {'unet_name': MODELS['image'], 'weight_dtype': 'default'}},
        'cached': {'class_type': 'QwenImage21Cache', 'inputs': {'model': ['model', 0], 'device': 'auto', 'dtype': 'default'}},
        'reader': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': MODELS['image_text'], 'type': 'qwen_image', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': MODELS['image_vae']}},
        'source': {'class_type': 'LoadImage', 'inputs': {'image': picture}},
        'words': {'class_type': 'TextEncodeQwenImage21', 'inputs': {'clip': ['reader', 0], 'vae': ['vae', 0], 'prompt': prompt, 'negative_prompt': negative, 'resolution': resolution, 'images.image_1': ['source', 0]}},
        **extra,
        'noise': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': seed}},
        'guider': {'class_type': 'CFGGuider', 'inputs': {'model': ['cached', 0], 'positive': ['words', 0], 'negative': ['words', 1], 'cfg': 1.0}},
        'stepper': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
        'schedule': {'class_type': 'ManualSigmas', 'inputs': {'sigmas': TURBO_SIGMAS}},
        'sample': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['noise', 0], 'guider': ['guider', 0], 'sampler': ['stepper', 0], 'sigmas': ['schedule', 0], 'latent_image': latent}},
        'decoded': {'class_type': 'VAEDecode', 'inputs': {'samples': ['sample', 0], 'vae': ['vae', 0]}},
        save: {'class_type': 'SaveImage', 'inputs': {'images': ['decoded', 0], 'filename_prefix': prefix}},
    }


def isolate_part_graph(picture: str, prompt: str, negative: str, seed: int, prefix: str) -> dict:
    canvas = {'canvas': {'class_type': 'EmptyLatentImage', 'inputs': {'width': SUBJECT_SIDE, 'height': SUBJECT_SIDE, 'batch_size': 1}}}
    return _edit_graph(picture, prompt, negative, seed, SUBJECT_SIDE, ['canvas', 0], 'save_part', prefix, canvas)


def remove_part_graph(picture: str, part_description: str, negative: str, seed: int, prefix: str, resolution: int = SUBJECT_SIDE) -> dict:
    prompt = REMOVE_TEMPLATE.format(part=part_description.strip().rstrip('.') or 'detail')
    return _edit_graph(picture, prompt, negative, seed, resolution, ['words', 2], 'save_base', prefix, {})


def normal_map_graph(picture: str, prefix: str) -> dict:
    return {
        'lens': {'class_type': 'LoadMoGeModel', 'inputs': {'model_name': MODELS['lens']}},
        'source': {'class_type': 'LoadImage', 'inputs': {'image': picture}},
        'depth': {'class_type': 'MoGeInference', 'inputs': {'moge_model': ['lens', 0], 'image': ['source', 0], 'resolution_level': 9, 'fov_x_degrees': 0.0, 'batch_size': 1, 'force_projection': False, 'apply_mask': False, 'refine_steps': 3}},
        'normals': {'class_type': 'MoGeRender', 'inputs': {'moge_geometry': ['depth', 0], 'output': 'normal_opengl'}},
        'save_normals': {'class_type': 'SaveImage', 'inputs': {'images': ['normals', 0], 'filename_prefix': prefix}},
    }


def cutout_graph(picture: str, prefix: str) -> dict:
    return {
        'cutout': {'class_type': 'LoadBackgroundRemovalModel', 'inputs': {'bg_removal_name': MODELS['cutout']}},
        'picture': {'class_type': 'LoadImage', 'inputs': {'image': picture}},
        'matte_mask': {'class_type': 'RemoveBackground', 'inputs': {'bg_removal_model': ['cutout', 0], 'image': ['picture', 0]}},
        'matte': {'class_type': 'MaskToImage', 'inputs': {'mask': ['matte_mask', 0]}},
        'save_matte': {'class_type': 'SaveImage', 'inputs': {'images': ['matte', 0], 'filename_prefix': prefix}},
    }


def _sampler(model, stage, seed, steps, cfg, schedule):
    return {'class_type': 'KSampler', 'inputs': {'model': model, 'positive': [stage, 0], 'negative': [stage, 1], 'latent_image': [stage, 2], 'seed': seed, 'steps': steps, 'cfg': cfg, 'sampler_name': 'euler', 'scheduler': schedule, 'denoise': 1.0}}


def _guided(flow, tag, start, rescale):
    flow[f'{tag}_late'] = {'class_type': 'CFGOverride', 'inputs': {'model': ['denoiser', 0], 'cfg': 1.0, 'start_percent': start, 'end_percent': 1.0}}
    flow[tag] = {'class_type': 'RescaleCFG', 'inputs': {'model': [f'{tag}_late', 0], 'multiplier': rescale}}
    return [tag, 0]


def image_to_3d_graph(picture: str, tinted: str, prefix: str, settings: ShapeSettings = ShapeSettings()) -> dict:
    seed = settings.seed
    flow = {
        'denoiser': {'class_type': 'UNETLoader', 'inputs': {'unet_name': MODELS['denoiser'], 'weight_dtype': 'default'}},
        'eye': {'class_type': 'CLIPVisionLoader', 'inputs': {'clip_name': MODELS['eye']}},
        'shape_vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': MODELS['shape']}},
        'colour_vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': MODELS['colour']}},
        'lens': {'class_type': 'LoadMoGeModel', 'inputs': {'model_name': MODELS['lens']}},
        'cutout': {'class_type': 'LoadBackgroundRemovalModel', 'inputs': {'bg_removal_name': MODELS['cutout']}},
        'picture': {'class_type': 'LoadImage', 'inputs': {'image': picture}},
        'mask': {'class_type': 'RemoveBackground', 'inputs': {'bg_removal_model': ['cutout', 0], 'image': ['picture', 0]}},
        'tinted': {'class_type': 'LoadImage', 'inputs': {'image': tinted}},
        'subject': {'class_type': 'ImageCropToMask', 'inputs': {'images': ['tinted', 0], 'masks': ['mask', 0], 'width': SUBJECT_SIDE, 'height': SUBJECT_SIDE, 'pad_factor': 1.0, 'grow_mask': 0, 'background': '#000000'}},
        'depth': {'class_type': 'MoGeInference', 'inputs': {'moge_model': ['lens', 0], 'image': ['subject', 0], 'resolution_level': 9, 'fov_x_degrees': 0.0, 'batch_size': 4, 'force_projection': True, 'apply_mask': True, 'refine_steps': 3}},
        'seen': {'class_type': 'Trellis2Conditioning', 'inputs': {'clip_vision_model': ['eye', 0], 'image': ['subject', 0]}},
        'blank': {'class_type': 'EmptyTrellis2LatentStructure', 'inputs': {'batch_size': 1}},
    }
    coarse = _guided(flow, 'coarse_model', 0.667, 0.7)
    fine = _guided(flow, 'fine_model', 0.769, 0.5)
    flow.update({
        'coarse_shift': {'class_type': 'ModelSamplingSD3', 'inputs': {'model': coarse, 'shift': 5.0}},
        'layout': {'class_type': 'KSampler', 'inputs': {'model': ['coarse_shift', 0], 'positive': ['seen', 0], 'negative': ['seen', 1], 'latent_image': ['blank', 0], 'seed': seed + 14, 'steps': 12, 'cfg': 7.5, 'sampler_name': 'euler', 'scheduler': 'normal', 'denoise': 1.0}},
        'layout_voxels': {'class_type': 'VaeDecodeStructureTrellis2', 'inputs': {'samples': ['layout', 0], 'vae': ['shape_vae', 0], 'resolution': '32'}},
        'shape_stage': {'class_type': 'Trellis2ShapeStage', 'inputs': {'positive': ['seen', 0], 'negative': ['seen', 1], 'voxel': ['layout_voxels', 0]}},
        'shape': _sampler(fine, 'shape_stage', seed, 20, 7.5, 'normal'),
        'upsample_stage': {'class_type': 'Trellis2UpsampleStage', 'inputs': {'positive': ['shape_stage', 0], 'negative': ['shape_stage', 1], 'shape_latent': ['shape', 0], 'vae': ['shape_vae', 0], 'target_resolution': settings.voxels}},
        'detail': _sampler(fine, 'upsample_stage', seed, 12, 7.5, 'simple'),
        'surface': {'class_type': 'VaeDecodeShapeTrellis', 'inputs': {'samples': ['detail', 0], 'vae': ['shape_vae', 0]}},
        'colour_stage': {'class_type': 'Trellis2TextureStage', 'inputs': {'positive': ['upsample_stage', 0], 'negative': ['upsample_stage', 1], 'shape_latent': ['detail', 0]}},
        'colour': _sampler(['denoiser', 0], 'colour_stage', seed + 1, 12, 1.0, 'normal'),
        'colour_voxels': {'class_type': 'VaeDecodeTextureTrellis', 'inputs': {'samples': ['colour', 0], 'vae': ['colour_vae', 0], 'shape_subdivides': ['surface', 1]}},
        'solid': {'class_type': 'RemeshMesh', 'inputs': {'mesh': ['surface', 0], 'resolution': settings.cage, 'sign_mode': 'solid', 'sign_mode.fill': 20.0, 'sign_mode.qef': False, 'band': 1.0, 'project_back': settings.project_back, 'fix_poles': False, 'smooth_iters': settings.smooth_iters, 'drop_small_components': 0.01, 'precluster_max_verts': 20000000}},
        'dense': {'class_type': 'DecimateMesh', 'inputs': {'mesh': ['solid', 0], 'target_face_count': settings.faces, 'placement_mode': 'midpoint'}},
        'smooth': {'class_type': 'MeshSmoothNormals', 'inputs': {'mesh': ['dense', 0], 'crease_angle': 180.0}},
        'charts': {'class_type': 'UnwrapMesh', 'inputs': {'mesh': ['smooth', 0], 'segmenter': 'pec', 'resolution': settings.atlas, 'padding': 1, 'weld_distance': 0.0002}},
        'paint': {'class_type': 'BakeTextureFromVoxel', 'inputs': {'mesh': ['charts', 0], 'voxel_colors': ['colour_voxels', 0], 'reference_mesh': ['surface', 0], 'texture_size': settings.atlas}},
        'relief': {'class_type': 'BakeNormalMapFromMesh', 'inputs': {'low_poly': ['charts', 0], 'high_poly': ['solid', 0], 'resolution': settings.relief, 'cage_distance': 0.05, 'ignore_backfaces': True}},
        'dressed': {'class_type': 'ApplyTextureToMesh', 'inputs': {'mesh': ['charts', 0], 'base_color': ['paint', 0], 'metallic': ['paint', 1], 'roughness': ['paint', 2], 'normal_map': ['relief', 0]}},
        'final': {'class_type': 'MeshSmoothNormals', 'inputs': {'mesh': ['dressed', 0], 'crease_angle': 180.0}},
        'save': {'class_type': 'SaveGLB', 'inputs': {'mesh': ['final', 0], 'filename_prefix': prefix}},
    })
    return flow


def preview_taps(prefix: str, installed=PREVIEW_CLASSES) -> dict:
    taps = {}
    if 'MoGePointMapToMesh' in installed:
        taps['points_mesh'] = {'class_type': 'MoGePointMapToMesh', 'inputs': {'moge_geometry': ['depth', 0], 'batch_index': 0, 'decimation': POINT_STRIDE, 'discontinuity_threshold': 0.04, 'texture': True}}
        taps['save_points'] = {'class_type': 'SaveGLB', 'inputs': {'mesh': ['points_mesh', 0], 'filename_prefix': f'{prefix}_points'}}
    if 'Foundry3DSaveVoxels' in installed:
        taps['save_voxels'] = {'class_type': 'Foundry3DSaveVoxels', 'inputs': {'voxel': ['layout_voxels', 0], 'filename_prefix': f'{prefix}_voxels'}}
    taps['clay'] = {'class_type': 'DecimateMesh', 'inputs': {'mesh': ['solid', 0], 'target_face_count': CLAY_FACES, 'placement_mode': 'midpoint'}}
    taps['save_clay'] = {'class_type': 'SaveGLB', 'inputs': {'mesh': ['clay', 0], 'filename_prefix': f'{prefix}_clay'}}
    if 'PaintMesh' in installed:
        taps['painted_base'] = {'class_type': 'DecimateMesh', 'inputs': {'mesh': ['dense', 0], 'target_face_count': PAINTED_FACES, 'placement_mode': 'midpoint'}}
        taps['painted'] = {'class_type': 'PaintMesh', 'inputs': {'mesh': ['painted_base', 0], 'voxel_colors': ['colour_voxels', 0]}}
        taps['save_painted'] = {'class_type': 'SaveGLB', 'inputs': {'mesh': ['painted', 0], 'filename_prefix': f'{prefix}_painted'}}
    return taps


def required_nodes() -> list[str]:
    graphs = (text_to_image_graph('', '', 0, 1024, 1024, 'x'), cutout_graph('x', 'x'), image_to_3d_graph('x', 'y', 'z'))
    return sorted({node['class_type'] for graph in graphs for node in graph.values()})


def validate_graph(graph: dict, object_info: dict) -> list[str]:
    problems = []
    for name, node in graph.items():
        spec = object_info.get(node['class_type'])
        if not spec:
            problems.append(f"{name}: node class {node['class_type']} is not installed")
            continue
        known = {**spec['input'].get('required', {}), **spec['input'].get('optional', {})}
        for key, value in node['inputs'].items():
            if key.split('.')[0] not in known:
                problems.append(f"{name}: {node['class_type']} has no input '{key}'")
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in graph:
                source = object_info.get(graph[value[0]]['class_type'])
                if source and value[1] >= len(source['output']):
                    problems.append(f"{name}: {value[0]} has no output {value[1]}")
            elif isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                problems.append(f"{name}: input '{key}' links to missing node '{value[0]}'")
        for key, kind in spec['input'].get('required', {}).items():
            if key not in node['inputs'] and 'AUTOGROW' not in str(kind):
                problems.append(f"{name}: {node['class_type']} is missing required input '{key}'")
    return problems
