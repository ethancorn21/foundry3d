from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .comfy import node_files
from .errors import FoundryError
from .graphs import PREVIEW_TAPS
from .inspect_glb import accessor, parse_glb, write_glb

BUILD_FOLDER = 'build'
BUILD_STEPS = (
    ('reference', 'reference', None, 'Reference image'),
    ('cutout', 'cutout', 'cutout.png', 'Alpha cutout'),
    ('points', 'camera', 'points.glb', '3D depth point cloud'),
    ('voxels', 'shape', 'voxels.json', '32³ voxel structure'),
    ('clay', 'decode', 'clay.glb', 'Clay sculpt'),
    ('painted', 'texture', 'painted.glb', 'PBR textures'),
    ('final', 'finish', None, 'Final game asset'),
)
BUILD_KINDS = tuple(kind for kind, _, _, _ in BUILD_STEPS)
BUILD_STAGE = {kind: stage for kind, stage, _, _ in BUILD_STEPS}
BUILD_FILE = {kind: name for kind, _, name, _ in BUILD_STEPS}
BUILD_LABEL = {kind: label for kind, _, _, label in BUILD_STEPS}
CARD_SIDE = 1024
POINT_LIMIT = 15000
BACKDROP = 3 / 255
DEPTH_FENCE = 2.0
VOXEL_SIDE = 64
FEATHER = 0.8
FLOAT, USHORT, POINTS = 5126, 5123, 0


def cutout_card(picture: Image.Image, solid: np.ndarray) -> Image.Image:
    cover = np.clip(ndimage.gaussian_filter(solid.astype(np.float32), FEATHER), 0.0, 1.0)
    card = np.dstack([np.asarray(picture.convert('RGB')), np.round(cover * 255).astype(np.uint8)])
    card = Image.fromarray(card, 'RGBA')
    if max(card.size) > CARD_SIDE:
        scale = CARD_SIDE / max(card.size)
        card = card.resize((max(1, round(card.size[0] * scale)), max(1, round(card.size[1] * scale))), Image.LANCZOS)
    return card


def alpha_box(path: Path) -> list[float] | None:
    with Image.open(path) as picture:
        if picture.mode != 'RGBA':
            return None
        solid = np.asarray(picture)[..., 3] > 127
    if not solid.any():
        return None
    ys, xs = np.nonzero(solid)
    tall, wide = solid.shape
    return [round(float(xs.min() / wide), 4), round(float(ys.min() / tall), 4), round(float((xs.max() + 1) / wide), 4), round(float((ys.max() + 1) / tall), 4)]


def to_linear(colour: np.ndarray) -> np.ndarray:
    return np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)


def surface_colours(document: dict, binary: bytes, primitive: dict, count: int) -> np.ndarray:
    plain = np.full((count, 3), 0.72, dtype=np.float32)
    if 'TEXCOORD_0' not in primitive['attributes'] or not document.get('images'):
        return plain
    view = document['bufferViews'][document['images'][0]['bufferView']]
    start = view.get('byteOffset', 0)
    texture = np.asarray(Image.open(io.BytesIO(binary[start:start + view['byteLength']])).convert('RGB'), dtype=np.float32) / 255.0
    spots = accessor(document, binary, primitive['attributes']['TEXCOORD_0']).astype(np.float64)
    tall, wide = texture.shape[:2]
    columns = np.clip(np.round(spots[:, 0] * (wide - 1)).astype(np.int64), 0, wide - 1)
    rows = np.clip(np.round(spots[:, 1] * (tall - 1)).astype(np.int64), 0, tall - 1)
    return texture[rows, columns]


def point_cloud(data: bytes, limit: int = POINT_LIMIT) -> tuple[np.ndarray, np.ndarray]:
    document, binary = parse_glb(data, 'the depth preview')
    primitive = document['meshes'][0]['primitives'][0]
    points = accessor(document, binary, primitive['attributes']['POSITION']).astype(np.float64)
    colours = surface_colours(document, binary, primitive, len(points))
    keep = np.isfinite(points).all(axis=1) & (colours.max(axis=1) > BACKDROP)
    points, colours = points[keep], colours[keep]
    if len(points):
        near, far = np.percentile(points[:, 2], (25, 75))
        fenced = np.abs(points[:, 2] - (near + far) / 2) <= (far - near) * (0.5 + DEPTH_FENCE)
        points, colours = points[fenced], colours[fenced]
    if len(points) < 16:
        raise FoundryError('the depth preview holds too few points')
    if len(points) > limit:
        picks = np.linspace(0, len(points) - 1, limit).round().astype(np.int64)
        points, colours = points[picks], colours[picks]
    low, high = points.min(axis=0), points.max(axis=0)
    tall = float(high[1] - low[1]) or 1.0
    points = (points - np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])) / tall
    return points.astype(np.float32), to_linear(colours.astype(np.float64)).astype(np.float32)


def write_point_cloud(data: bytes, target: Path) -> dict:
    points, colours = point_cloud(data)
    tints = np.concatenate([np.round(colours * 65535), np.full((len(colours), 1), 65535)], axis=1).astype(np.uint16)
    chunks = [points.tobytes(), tints.tobytes()]
    document = {
        'asset': {'version': '2.0', 'generator': 'foundry3d depth preview'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'points'}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'COLOR_0': 1}, 'mode': POINTS}]}],
        'accessors': [
            {'bufferView': 0, 'componentType': FLOAT, 'count': len(points), 'type': 'VEC3', 'min': points.min(axis=0).tolist(), 'max': points.max(axis=0).tolist()},
            {'bufferView': 1, 'componentType': USHORT, 'normalized': True, 'count': len(points), 'type': 'VEC4'},
        ],
        'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(chunks[0])}, {'buffer': 0, 'byteOffset': len(chunks[0]), 'byteLength': len(chunks[1])}],
        'buffers': [{'byteLength': len(chunks[0]) + len(chunks[1])}],
    }
    write_glb(target, document, b''.join(chunks))
    return {'points': len(points)}


def voxel_layout(data: bytes) -> dict:
    try:
        saved = json.loads(data)
        side = max(int(value) for value in saved['resolution'])
        cells = np.asarray(saved['cells'], dtype=np.int64).reshape(-1, 3)
    except (ValueError, KeyError, TypeError) as problem:
        raise FoundryError(f'the voxel preview could not be read: {problem}') from None
    if not 1 <= side <= VOXEL_SIDE or not len(cells) or cells.min() < 0 or cells.max() >= side:
        raise FoundryError('the voxel preview holds no cells inside its grid')
    cells = np.unique(cells, axis=0)
    cells = cells[np.lexsort((cells[:, 2], cells[:, 0], cells[:, 1]))]
    return {'resolution': side, 'count': len(cells), 'cells': cells.tolist()}


def write_voxels(data: bytes, target: Path) -> dict:
    layout = voxel_layout(data)
    Path(target).write_text(json.dumps(layout, separators=(',', ':')))
    return {'cells': layout['count'], 'resolution': layout['resolution']}


def write_mesh(data: bytes, target: Path) -> dict:
    document, _ = parse_glb(data, 'the mesh preview')
    if not document.get('meshes'):
        raise FoundryError('the mesh preview holds no mesh')
    Path(target).write_bytes(data)
    return {}


WRITERS = {'points': write_point_cloud, 'voxels': write_voxels, 'clay': write_mesh, 'painted': write_mesh}
TAP_TYPES = ('.glb', '.json')


class Harvest:
    def __init__(self, client, folder: Path, on_preview=None, log=None):
        self.client, self.folder = client, Path(folder)
        self.on_preview = on_preview or (lambda kind, path: None)
        self.log = log or (lambda text: None)
        self.saved = {}
        self.lock = threading.Lock()

    def take(self, node: str, output: dict):
        kind = PREVIEW_TAPS.get(node)
        with self.lock:
            if not kind or kind in self.saved:
                return
            try:
                found = node_files({'outputs': {node: output}}, node, TAP_TYPES)
                if not found:
                    return
                target = self.folder / BUILD_FILE[kind]
                self.folder.mkdir(parents=True, exist_ok=True)
                WRITERS[kind](self.client.view(found[0]), target)
                self.saved[kind] = target
            except Exception as problem:
                self.log(f'preview {kind} skipped: {problem}')
                return
        self.on_preview(kind, target)

    def sweep(self, entry: dict):
        outputs = entry.get('outputs') or {}
        for node in sorted((node for node in outputs if node in PREVIEW_TAPS), key=lambda node: BUILD_KINDS.index(PREVIEW_TAPS[node])):
            self.take(node, outputs[node])


def cached_previews(folder: Path) -> dict:
    return {kind: Path(folder) / name for kind, name in BUILD_FILE.items() if name and kind in WRITERS and (Path(folder) / name).is_file()}
