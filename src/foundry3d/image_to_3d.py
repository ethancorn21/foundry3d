from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .comfy import ComfyClient, node_files, saved_files
from .errors import ComfyError, FoundryError
from .graphs import MODELS, PREVIEW_CLASSES, ShapeSettings, cutout_graph, image_to_3d_graph, preview_taps
from .previews import BUILD_KINDS, Harvest, cached_previews, cutout_card

SIDE = 1024
BORDER = 0.03
CORE = 2
CLEAR_SHARE = 0.02
SMALLEST_PART = 0.002
SMALLEST_HOLE = 0.0004
EMPTY = 0.003
RECIPE = 3


@dataclass(frozen=True)
class RawMesh:
    path: Path
    picture: Path
    digest: str
    cached: bool
    seconds: float
    previews: dict = field(default_factory=dict)


def has_alpha(picture: Image.Image) -> bool:
    return picture.mode == 'RGBA' and float((np.asarray(picture)[..., 3] < 128).mean()) > CLEAR_SHARE


def clean_mask(solid: np.ndarray) -> np.ndarray:
    solid = ndimage.binary_opening(solid, iterations=1)
    labels, count = ndimage.label(solid)
    if not count:
        return solid
    sizes = ndimage.sum(solid, labels, range(1, count + 1))
    keep = np.isin(labels, [k + 1 for k, size in enumerate(sizes) if size > SMALLEST_PART * solid.size])
    holes, count = ndimage.label(~keep)
    sizes = ndimage.sum(~keep, holes, range(1, count + 1))
    for k, size in enumerate(sizes):
        if size < SMALLEST_HOLE * solid.size:
            keep[holes == k + 1] = True
    return keep


def framed(pixels: np.ndarray, fill: tuple) -> Image.Image:
    cut = Image.fromarray(pixels.astype(np.uint8))
    scale = round(SIDE * (1 - 2 * BORDER)) / max(cut.size)
    cut = cut.resize((max(1, round(cut.size[0] * scale)), max(1, round(cut.size[1] * scale))), Image.LANCZOS)
    sheet = Image.new('RGB', (SIDE, SIDE), fill)
    sheet.paste(cut, ((SIDE - cut.size[0]) // 2, (SIDE - cut.size[1]) // 2))
    return sheet


def isolate(picture: Image.Image, solid: np.ndarray) -> tuple[Image.Image, Image.Image]:
    solid = clean_mask(solid)
    if solid.mean() < EMPTY:
        raise FoundryError('no subject was found in the picture; use a picture of one object that stands clear of its background')
    ys, xs = np.nonzero(solid)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    solid = solid[top:bottom, left:right]
    rgb = np.asarray(picture.convert('RGB'), dtype=np.float32)[top:bottom, left:right]
    cover = ndimage.gaussian_filter(solid.astype(np.float32), 0.8)[..., None]
    plain = framed(rgb * cover + 255.0 * (1 - cover), (255, 255, 255))
    core = ndimage.binary_erosion(solid, iterations=CORE)
    if not core.any():
        core = solid
    near = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    tinted = framed(rgb[near[0], near[1]], tuple(int(c) for c in np.median(rgb[core], axis=0)))
    return plain, tinted


def shape_digest(picture: Path, settings: ShapeSettings) -> str:
    mark = hashlib.sha1(Path(picture).read_bytes())
    mark.update(json.dumps([RECIPE, MODELS, settings.key()], sort_keys=True).encode())
    return mark.hexdigest()[:16]


def subject_mask(client: ComfyClient, source: Path, picture: Image.Image, tag: str, on_node=None) -> np.ndarray:
    if has_alpha(picture):
        return np.asarray(picture)[..., 3] > 128
    flat = io.BytesIO()
    picture.convert('RGB').save(flat, 'PNG')
    staged = Path(source).with_name(f'{tag}_input.png')
    staged.write_bytes(flat.getvalue())
    try:
        uploaded = client.upload_image(staged, f'foundry3d_{tag}_input.png')
    finally:
        staged.unlink(missing_ok=True)
    entry = client.run(cutout_graph(uploaded, f'foundry3d/{tag}_matte'), on_node)
    saved = saved_files(entry, ('.png',))
    if not saved:
        raise ComfyError('the background-removal graph finished without saving a matte')
    matte = Image.open(io.BytesIO(client.view(saved[0]))).convert('L').resize(picture.size, Image.BILINEAR)
    return np.asarray(matte) > 127


def image_to_3d(get_client, cache_dir: Path, image: Path, settings: ShapeSettings = ShapeSettings(), force: bool = False, on_node=None, on_preview=None, log=None) -> RawMesh:
    image = Path(image)
    if not image.is_file():
        raise FoundryError(f'no picture at {image}')
    announce = on_preview or (lambda kind, path: None)
    prepared = Path(cache_dir) / 'prepared'
    raw_dir = Path(cache_dir) / 'raw'
    prepared.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    source = hashlib.sha1(image.read_bytes()).hexdigest()[:16]
    plain_path, tinted_path, cutout_path = prepared / f'{source}.png', prepared / f'{source}_tint.png', prepared / f'{source}_cutout.png'
    started = time.time()
    client = None
    if force or not (plain_path.is_file() and tinted_path.is_file()):
        picture = Image.open(image)
        picture.load()
        client = get_client()
        mask = subject_mask(client, plain_path, picture, source, on_node)
        plain, tinted = isolate(picture, mask)
        plain.save(plain_path)
        tinted.save(tinted_path)
        cutout_card(picture, clean_mask(mask)).save(cutout_path)
    if cutout_path.is_file():
        announce('cutout', cutout_path)
    digest = shape_digest(plain_path, settings)
    target = raw_dir / f'{digest}.glb'
    kept = Path(cache_dir) / 'previews' / digest
    if target.is_file() and not force:
        previews = cached_previews(kept)
        for kind in BUILD_KINDS:
            if kind in previews:
                announce(kind, previews[kind])
        return RawMesh(target, plain_path, digest, True, 0.0, previews)
    client = client or get_client()
    for stale in cached_previews(kept).values():
        stale.unlink(missing_ok=True)
    harvest = Harvest(client, kept, announce, log)
    names = [client.upload_image(path, f'foundry3d_{path.name}') for path in (plain_path, tinted_path)]
    prefix = f'foundry3d/{digest}'
    graph = {**image_to_3d_graph(names[0], names[1], prefix, settings), **preview_taps(prefix, client.installed(PREVIEW_CLASSES))}
    entry = client.run(graph, on_node, on_output=harvest.take)
    harvest.sweep(entry)
    saved = node_files(entry, 'save', ('.glb',))
    if not saved:
        raise ComfyError(f'the image-to-3D graph finished without saving a mesh: {json.dumps(entry.get("status"))[:2000]}')
    target.write_bytes(client.view(saved[0]))
    return RawMesh(target, plain_path, digest, False, time.time() - started, dict(harvest.saved))
