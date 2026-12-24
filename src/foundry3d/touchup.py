from __future__ import annotations

import base64
import binascii
import io
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .comfy import ComfySession, gpu_environment
from .config import Config
from .errors import ConfigError, FinishError, FoundryError
from .finish_mesh import THUMB_VIEW, open_edges_of
from .graphs import detail_sharpen_graph
from .inspect_glb import inspect_glb, link_occlusion
from .pipeline import MANIFEST, AssetResult
from .refine import INSPECTION_KEYS, STUDIO_GREY, digest, fetched, humanized, read_json, resolve_target, sharpen_prompt

TOUCHUP_SCRIPT = Path(__file__).parent / 'blender' / 'touchup_scene.py'
RESOLUTION = 1024
FEATHER = 18
EDIT_TAIL = 'Macro studio product photograph of {subject}, flat even diffuse lighting, no shadows, preserve exact surrounding layout and perspective'
EDIT_NEGATIVE = 'blurry, soft focus, noise, jpeg artifacts, cast shadows, reflections, text, watermark, distorted perspective, changed surroundings'
PROMPT_LIMIT = 400
MASK_LIMIT = 24 * 2 ** 20
MASK_SIDE = (16, 8192)
ASPECT_SLACK = 0.03
FOV_RANGE = (1.0, 170.0)
LEAST_SURFACE = 0.001
STAGES = (('capture', 'Framing the area'), ('synthesize', 'Touching up'), ('apply', 'Applying'))
FILES = {'mask': 'mask.png', 'brush': 'mask.npy', 'capture': 'capture.json', 'albedo': 'crop_albedo.png', 'depth': 'crop_depth.npy', 'crop_mask': 'crop_mask.npy',
         'crop_mask_png': 'crop_mask.png', 'before': 'before.png', 'sharp': 'sharp.png', 'preview': 'preview.png', 'report': 'report.json'}


def stage_rows() -> list[dict]:
    return [{'key': key, 'title': title, 'model': None, 'status': 'pending', 'seconds': None, 'progress': None} for key, title in STAGES]


def finite_triple(value, what: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'the camera {what} must be three numbers')
    numbers = [float(part) for part in value]
    if not all(math.isfinite(part) for part in numbers):
        raise ValueError(f'the camera {what} must be finite')
    return numbers


def camera_state(camera) -> dict:
    if not isinstance(camera, dict):
        raise ValueError('the view to touch up is missing')
    shown = {key: finite_triple(camera.get(key), key) for key in ('position', 'target', 'up')}
    if math.dist(shown['position'], shown['target']) < 1e-9:
        raise ValueError('the camera position and target coincide')
    if math.hypot(*shown['up']) < 1e-9:
        raise ValueError('the camera up direction is empty')
    fov, aspect = float(camera.get('fov', 0)), float(camera.get('aspect', 0))
    if not FOV_RANGE[0] <= fov <= FOV_RANGE[1]:
        raise ValueError('the camera field of view is out of range')
    if not math.isfinite(aspect) or not 0.05 < aspect < 20:
        raise ValueError('the camera aspect is out of range')
    return {**shown, 'fov': fov, 'aspect': aspect}


def mask_png(data) -> bytes:
    text = str(data or '')
    if not text.startswith('data:image/png;base64,'):
        raise ValueError('the painted area must arrive as a PNG data URL')
    try:
        raw = base64.b64decode(text.split(',', 1)[1], validate=True)
    except (ValueError, binascii.Error):
        raise ValueError('the painted area did not arrive intact') from None
    if not raw or len(raw) > MASK_LIMIT:
        raise ValueError('the painted area is empty or too large')
    return raw


def brush_mask(png: bytes) -> np.ndarray:
    try:
        picture = Image.open(io.BytesIO(png))
        picture.load()
    except (UnidentifiedImageError, OSError):
        raise ValueError('the painted area is not a readable picture') from None
    if not all(MASK_SIDE[0] <= side <= MASK_SIDE[1] for side in picture.size):
        raise ValueError('the painted area has an unusable size')
    if 'A' in picture.getbands() or picture.mode in ('P', 'PA') and 'transparency' in picture.info:
        mask = np.asarray(picture.convert('RGBA'), dtype=np.float32)[..., 3] / 255.0
    else:
        mask = np.asarray(picture.convert('L'), dtype=np.float32) / 255.0
    if float(mask.max()) <= 0.0:
        raise ValueError('paint over the part to touch up first')
    return mask


def checked_mask(png: bytes, camera: dict) -> np.ndarray:
    mask = brush_mask(png)
    tall, wide = mask.shape
    if abs(wide / tall - camera['aspect']) > ASPECT_SLACK * camera['aspect']:
        raise ValueError('the painted area does not match the view; paint again')
    return mask


def edit_prompt(instruction: str | None, subject: str | None) -> str:
    plain = (subject or '').strip().rstrip('.') or 'the object'
    wish = (instruction or '').strip().rstrip('.')
    if not wish:
        return sharpen_prompt(plain)
    return f'{wish}. {EDIT_TAIL.format(subject=plain)}'


def asset_subject(folder) -> str:
    saved = read_json(Path(folder) / MANIFEST) or {}
    return (saved.get('prompt') or humanized(saved.get('name') or Path(folder).name)).strip()


def blender_ready(config: Config):
    if not config.blender or not Path(config.blender).is_file():
        raise ConfigError('Blender was not found. Install Blender 4.2 or newer and set FOUNDRY3D_BLENDER to its executable. `foundry3d doctor` shows what was detected.')


def run_blender(config: Config, mode: str, spec: dict, scratch: Path, log) -> list[str]:
    spec_path = Path(scratch) / f'{mode}_spec.json'
    spec_path.write_text(json.dumps(spec))
    command = [str(config.blender), '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(TOUCHUP_SCRIPT), '--', '--mode', mode, '--spec', str(spec_path)]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=gpu_environment(config))
    lines, said = [], []
    for line in proc.stdout:
        lines.append(line.rstrip())
        if line.startswith('[touchup]'):
            said.append(line[len('[touchup] '):].rstrip())
            log(said[-1])
    code = proc.wait()
    if code != 0:
        tail = '\n'.join(line for line in lines[-40:] if not line.startswith(('Fra:', 'Saved:')))
        raise FinishError(f'Blender touch-up {mode} failed (exit {code}):\n{tail}')
    return said


def rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert('RGBA'), dtype=np.float32) / 255.0


def picture_of(values: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.round(values * 255.0), 0, 255).astype(np.uint8))


def grey_card(albedo: np.ndarray) -> np.ndarray:
    grey = np.asarray(STUDIO_GREY, dtype=np.float32) / 255.0
    alpha = albedo[..., 3:4]
    return albedo[..., :3] * alpha + grey * (1.0 - alpha)


def capture_touchup(config: Config, asset_dir, camera: dict, mask_png_bytes: bytes, scratch_dir, resolution: int = RESOLUTION, on_log=None) -> dict:
    log = on_log or (lambda text: None)
    blender_ready(config)
    camera = camera_state(camera)
    mask = checked_mask(mask_png_bytes, camera)
    source = resolve_target(config, asset_dir)
    scratch = Path(scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    np.save(scratch / FILES['brush'], mask)
    started = time.time()
    spec = {'glb': str(source['glb']), 'scratch': str(scratch), 'camera': camera, 'mask': str(scratch / FILES['brush']), 'resolution': resolution, 'feather': FEATHER, 'report': str(scratch / FILES['capture'])}
    run_blender(config, 'capture', spec, scratch, log)
    captured = read_json(scratch / FILES['capture'])
    if captured is None:
        raise FinishError('Blender touch-up capture finished without describing its view')
    albedo = rgba(scratch / FILES['albedo'])
    weight = np.load(scratch / FILES['crop_mask']).astype(np.float32)
    surface = float((weight * (albedo[..., 3] > 0.5)).mean())
    if surface < LEAST_SURFACE:
        raise FoundryError('the painted area does not cover the model; paint over the object itself')
    picture_of(grey_card(albedo)).save(scratch / FILES['before'])
    picture_of(weight).save(scratch / FILES['crop_mask_png'])
    return {**captured, 'surface': round(surface, 5), 'seconds': round(time.time() - started, 2), 'folder': str(scratch)}


def composited(before: np.ndarray, made: np.ndarray, weight: np.ndarray) -> np.ndarray:
    share = np.clip(weight, 0.0, 1.0)[..., None]
    return before * (1.0 - share) + made * share


def synthesize_touchup(session: ComfySession, capture_dir, prompt: str | None, asset_prompt: str | None, seed: int = 42, resolution: int = RESOLUTION, on_log=None) -> Path:
    log = on_log or (lambda text: None)
    scratch = Path(capture_dir)
    before = scratch / FILES['before']
    sent_prompt = edit_prompt(prompt, asset_prompt)
    key = digest(before, sent_prompt, seed)
    client = session.get(log)
    try:
        uploaded = client.upload_image(before, f'foundry3d_touchup_{key}.png')
        entry = client.run(detail_sharpen_graph(uploaded, sent_prompt, EDIT_NEGATIVE, seed, resolution, f'foundry3d/touchup_{key}'))
        sharp = fetched(client, entry, scratch / FILES['sharp'], resolution, 'touch-up')
    finally:
        session.close()
    albedo = rgba(scratch / FILES['albedo'])
    weight = np.load(scratch / FILES['crop_mask']).astype(np.float32) * (albedo[..., 3] > 0.5)
    made = np.asarray(Image.open(sharp).convert('RGB'), dtype=np.float32) / 255.0
    plain = np.asarray(Image.open(before).convert('RGB'), dtype=np.float32) / 255.0
    picture_of(composited(plain, made, weight)).save(scratch / FILES['preview'])
    (scratch / 'prompt.json').write_text(json.dumps({'prompt': prompt, 'sent': sent_prompt, 'seed': seed}))
    log(f'touched up a {resolution}px close-up (seed {seed})')
    return sharp


def touched_card(card_path: Path, summary: dict, inspection: dict, record: dict) -> dict | None:
    card = read_json(card_path)
    if card is None:
        return None
    card['textureSize'] = summary.get('textureSize', card.get('textureSize'))
    card['textures'] = {**card.get('textures', {}), **summary.get('textures', {})}
    card['inspection'] = {**card.get('inspection', {}), **{key: inspection[key] for key in INSPECTION_KEYS if key in inspection}}
    card['openEdges'] = open_edges_of(card)
    card['touchups'] = (card.get('touchups') or []) + [record]
    card_path.write_text(json.dumps(card, indent=1))
    return card


def touched_manifest(folder: Path, card: dict | None, textures: dict, views: dict, record: dict, seconds: float) -> dict:
    path = folder / MANIFEST
    saved = read_json(path)
    if saved is None:
        raise FoundryError(f'{folder} has no {MANIFEST} to update')
    relative = lambda target: str(Path(target).relative_to(folder))
    saved['textures'] = {**saved.get('textures', {}), **{kind: relative(target) for kind, target in textures.items()}}
    saved['views'] = {**saved.get('views', {}), **{kind: relative(target) for kind, target in views.items()}}
    if card is not None:
        saved['qa_report'] = card
    saved['timings'] = {**saved.get('timings', {}), 'touchup': round(seconds, 2)}
    saved['touchups'] = (saved.get('touchups') or []) + [record]
    saved['revision'] = round(time.time(), 3)
    path.write_text(json.dumps(saved, indent=1))
    return saved


def apply_touchup(config: Config, asset_dir, capture_dir, sharp_path, on_log=None) -> AssetResult:
    log = on_log or (lambda text: None)
    blender_ready(config)
    source = resolve_target(config, asset_dir)
    folder, glb, name = source['folder'], source['glb'], source['name']
    scratch = Path(capture_dir)
    if not Path(sharp_path).is_file() or not (scratch / FILES['capture']).is_file():
        raise FoundryError('there is no touched-up view to apply; start the touch-up again')
    started = time.time()
    views = folder / 'views'
    spec = {'glb': str(glb), 'name': name, 'out': str(folder), 'scratch': str(scratch), 'sharp': str(sharp_path), 'texture': None,
            'views': str(views), 'views_mode': 'thumb', 'report': str(scratch / FILES['report'])}
    run_blender(config, 'project', spec, scratch, log)
    summary = read_json(scratch / FILES['report'])
    if summary is None:
        raise FinishError('Blender touch-up projection finished without writing its report')
    link_occlusion(glb)
    after = inspect_glb(glb)
    asked = read_json(scratch / 'prompt.json') or {}
    captured = read_json(scratch / FILES['capture']) or {}
    record = {'at': round(time.time(), 3), 'prompt': asked.get('prompt'), 'sent': asked.get('sent'), 'seed': asked.get('seed'), 'texels': summary.get('touched', 0),
              'textureSize': summary.get('textureSize'), 'crop': captured.get('crop'), 'device': summary.get('device'), 'seconds': round(time.time() - started, 2)}
    card = touched_card(folder / f'{name}.json', summary, after, record)
    textures = {kind: folder / filename for kind, filename in summary.get('textures', {}).items() if (folder / filename).is_file()}
    shot = views / f'{name}_{THUMB_VIEW}.jpg'
    touched_manifest(folder, card, textures, {THUMB_VIEW: shot} if shot.is_file() else {}, record, time.time() - started)
    log(f"{name}: {record['texels']} texels touched up")
    return AssetResult.from_manifest(folder)
