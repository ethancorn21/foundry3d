from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .errors import FoundryError

MAGIC, JSON_CHUNK, BIN_CHUNK = 0x46546C67, 0x4E4F534A, 0x004E4942
COMPONENT_TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
TYPE_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
WELD = 1e-6
GROUNDED = 1e-5
FOLD = -0.2
MIP_CHAIN = 4 / 3
VERTEX_BYTES = 44
TANGENT_BYTES = 16


def parse_glb(data: bytes, label: str = 'the data') -> tuple[dict, bytes]:
    if len(data) < 20 or struct.unpack_from('<I', data, 0)[0] != MAGIC:
        raise FoundryError(f'{label} is not a binary glTF (.glb) file')
    document, binary, offset = None, b'', 12
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from('<II', data, offset)
        body = data[offset + 8:offset + 8 + size]
        if kind == JSON_CHUNK:
            document = json.loads(body.decode('utf-8'))
        elif kind == BIN_CHUNK and not binary:
            binary = body
        offset += 8 + size
    if document is None:
        raise FoundryError(f'{label} holds no glTF JSON chunk')
    return document, binary


def read_glb(path: Path) -> tuple[dict, bytes]:
    return parse_glb(Path(path).read_bytes(), str(path))


def write_glb(path: Path, document: dict, binary: bytes):
    text = json.dumps(document, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    binary = binary + b'\x00' * (-len(binary) % 4)
    total = 12 + 8 + len(text) + (8 + len(binary) if binary else 0)
    with open(path, 'wb') as handle:
        handle.write(struct.pack('<III', MAGIC, 2, total))
        handle.write(struct.pack('<II', len(text), JSON_CHUNK) + text)
        if binary:
            handle.write(struct.pack('<II', len(binary), BIN_CHUNK) + binary)


def link_occlusion(path: Path) -> int:
    document, binary = read_glb(path)
    linked = 0
    for material in document.get('materials', []):
        packed = material.get('pbrMetallicRoughness', {}).get('metallicRoughnessTexture')
        if packed and 'occlusionTexture' not in material:
            material['occlusionTexture'] = {'index': packed['index'], 'strength': 1.0}
            linked += 1
    if linked:
        write_glb(path, document, binary)
    return linked


def accessor(document: dict, binary: bytes, index: int) -> np.ndarray:
    spec = document['accessors'][index]
    view = document['bufferViews'][spec['bufferView']]
    kind = np.dtype(COMPONENT_TYPES[spec['componentType']])
    width = TYPE_WIDTHS[spec['type']]
    start = view.get('byteOffset', 0) + spec.get('byteOffset', 0)
    stride = view.get('byteStride') or kind.itemsize * width
    if stride == kind.itemsize * width:
        return np.frombuffer(binary, dtype=kind, count=spec['count'] * width, offset=start).reshape(spec['count'], width)
    rows = np.frombuffer(binary, dtype=np.uint8, count=(spec['count'] - 1) * stride + kind.itemsize * width, offset=start)
    picks = np.arange(spec['count'])[:, None] * stride + np.arange(kind.itemsize * width)[None, :]
    return rows[picks].copy().view(kind).reshape(spec['count'], width)


def node_matrix(node: dict) -> np.ndarray:
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
    matrix = np.eye(4)
    x, y, z, w = node.get('rotation', (0, 0, 0, 1))
    matrix[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]) * np.array(node.get('scale', (1, 1, 1)), dtype=np.float64)[None, :]
    matrix[:3, 3] = node.get('translation', (0, 0, 0))
    return matrix


def placed_meshes(document: dict):
    nodes = document.get('nodes', [])
    scenes = document.get('scenes') or [{'nodes': list(range(len(nodes)))}]
    pending = [(index, np.eye(4)) for index in scenes[document.get('scene', 0)].get('nodes', [])]
    while pending:
        index, parent = pending.pop()
        node = nodes[index]
        world = parent @ node_matrix(node)
        if 'mesh' in node:
            yield node['mesh'], world
        pending += [(child, world) for child in node.get('children', [])]


def triangle_primitives(document: dict) -> list[dict]:
    return [primitive for mesh_index, _ in placed_meshes(document) for primitive in document['meshes'][mesh_index]['primitives'] if primitive.get('mode', 4) == 4 and 'POSITION' in primitive['attributes']]


def carries_tangents(document: dict) -> bool:
    primitives = triangle_primitives(document)
    return bool(primitives) and all('TANGENT' in primitive['attributes'] for primitive in primitives)


def gather(document: dict, binary: bytes) -> tuple[np.ndarray, np.ndarray, int]:
    points, faces, count, loose = [], [], 0, 0
    for mesh_index, world in placed_meshes(document):
        for primitive in document['meshes'][mesh_index]['primitives']:
            if primitive.get('mode', 4) != 4 or 'POSITION' not in primitive['attributes']:
                continue
            local = accessor(document, binary, primitive['attributes']['POSITION']).astype(np.float64)
            corners = accessor(document, binary, primitive['indices']).astype(np.int64).reshape(-1) if 'indices' in primitive else np.arange(len(local))
            points.append(local @ world[:3, :3].T + world[:3, 3])
            faces.append(corners[:len(corners) // 3 * 3].reshape(-1, 3) + count)
            count += len(local)
            loose += len(local)
    if not points:
        raise FoundryError('the file holds no triangle mesh')
    return np.concatenate(points), np.concatenate(faces), loose


def topology(points: np.ndarray, faces: np.ndarray) -> dict:
    reach = float(np.ptp(points, axis=0).max()) or 1.0
    _, first, welded = np.unique(np.round(points / (WELD * reach)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    spots, faces = points[first], welded.reshape(-1)[faces]
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    degenerate, faces = int((~whole).sum()), faces[whole]
    directed = np.concatenate((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]))
    _, shared = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    _, repeated = np.unique(directed, axis=0, return_counts=True)
    graph = coo_matrix((np.ones(len(directed), dtype=np.int8), (directed[:, 0], directed[:, 1])), shape=(len(spots), len(spots)))
    used = np.zeros(len(spots), dtype=bool)
    used[faces.reshape(-1)] = True
    _, labels = connected_components(graph, directed=False)
    parts, part_of = np.unique(labels[used], return_inverse=True)
    lookup = np.full(labels.max() + 1, -1)
    lookup[parts] = np.arange(len(parts))
    a, b, c = (spots[faces[:, k]] for k in range(3))
    folded = None
    if len(faces) and (shared == 2).all():
        normals = np.cross(b - a, c - a)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        owner = np.tile(np.arange(len(faces)), 3)
        order = np.lexsort(np.sort(directed, axis=1).T[::-1])
        left, right = owner[order[0::2]], owner[order[1::2]]
        around = np.zeros_like(normals)
        np.add.at(around, left, normals[right])
        np.add.at(around, right, normals[left])
        folded = int((np.einsum('ij,ij->i', normals, around) < 3 * FOLD).sum())
    volumes = np.bincount(lookup[labels[faces[:, 0]]], weights=np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0, minlength=len(parts))
    return {
        'triangles': int(len(faces)),
        'vertices': int(used.sum()),
        'degenerateTriangles': degenerate,
        'solids': int(len(parts)),
        'nonManifoldEdges': int((shared != 2).sum()),
        'misorientedEdges': int((repeated > 1).sum()),
        'insideOutSolids': int((volumes < -1e-12).sum()),
        'foldedFaces': folded,
        'volume': round(float(volumes.sum()), 6),
    }


def texture_report(document: dict, binary: bytes) -> list[dict]:
    roles = {}
    for material in document.get('materials', []):
        pbr = material.get('pbrMetallicRoughness', {})
        for role, slot in (('baseColor', pbr.get('baseColorTexture')), ('metallicRoughness', pbr.get('metallicRoughnessTexture')), ('normal', material.get('normalTexture')), ('occlusion', material.get('occlusionTexture')), ('emissive', material.get('emissiveTexture'))):
            if slot:
                source = document['textures'][slot['index']].get('source')
                roles.setdefault(source, []).append(role)
    report = []
    for index, image in enumerate(document.get('images', [])):
        entry = {'index': index, 'name': image.get('name'), 'mimeType': image.get('mimeType'), 'roles': roles.get(index, [])}
        if 'bufferView' in image:
            view = document['bufferViews'][image['bufferView']]
            data = binary[view.get('byteOffset', 0):view.get('byteOffset', 0) + view['byteLength']]
            entry['bytes'] = len(data)
            try:
                entry['width'], entry['height'] = Image.open(io.BytesIO(data)).size
            except OSError:
                entry['width'] = entry['height'] = None
        report.append(entry)
    return report


def inspect_glb(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FoundryError(f'no file at {path}')
    document, binary = read_glb(path)
    points, faces, loose = gather(document, binary)
    upright = np.stack((points[:, 0], -points[:, 2], points[:, 1]), axis=1)
    report = topology(points, faces)
    least, most = upright.min(axis=0), upright.max(axis=0)
    textures = texture_report(document, binary)
    texels = sum((t.get('width') or 0) * (t.get('height') or 0) for t in textures)
    tangents = carries_tangents(document)
    geometry = loose * (VERTEX_BYTES + (TANGENT_BYTES if tangents else 0)) + len(faces) * 3 * 4
    materials = [{
        'name': m.get('name'),
        'baseColorTexture': 'baseColorTexture' in m.get('pbrMetallicRoughness', {}),
        'metallicRoughnessTexture': 'metallicRoughnessTexture' in m.get('pbrMetallicRoughness', {}),
        'normalTexture': 'normalTexture' in m,
        'occlusionTexture': 'occlusionTexture' in m,
    } for m in document.get('materials', [])]
    problems = []
    if report['nonManifoldEdges']:
        problems.append(f"{report['nonManifoldEdges']} non-manifold edges")
    if report['insideOutSolids']:
        problems.append(f"{report['insideOutSolids']} inside-out solids")
    if report['misorientedEdges']:
        problems.append(f"{report['misorientedEdges']} edges with inconsistent winding")
    if abs(float(least[2])) > GROUNDED:
        problems.append(f'lowest point at z = {float(least[2]):.6f}, not on the ground plane')
    warnings = [f"{report['foldedFaces']} folded faces (triangles facing against all three neighbours)"] if report['foldedFaces'] else []
    return {
        'file': str(path),
        'fileBytes': path.stat().st_size,
        'passed': not problems,
        'problems': problems,
        'warnings': warnings,
        **report,
        'watertight': report['nonManifoldEdges'] == 0,
        'hasTangents': tangents,
        'bounds': {'min': [round(float(v), 6) for v in least], 'max': [round(float(v), 6) for v in most], 'axes': 'x right, y back, z up (glTF +Y is reported as z)'},
        'size': [round(float(v), 6) for v in most - least],
        'zMin': round(float(least[2]), 6),
        'grounded': abs(float(least[2])) <= GROUNDED,
        'materials': materials,
        'textures': textures,
        'vramEstimateMB': {
            'geometry': round(geometry / 2 ** 20, 3),
            'texturesUncompressed': round(texels * 4 * MIP_CHAIN / 2 ** 20, 3),
            'texturesBlockCompressed': round(texels * MIP_CHAIN / 2 ** 20, 3),
            'total': round((geometry + texels * 4 * MIP_CHAIN) / 2 ** 20, 3),
        },
        'generator': document.get('asset', {}).get('generator'),
    }
