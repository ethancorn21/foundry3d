import base64
import hashlib
import io
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from foundry3d.config import Config
from foundry3d.finish_mesh import VIEW_NAMES, FinishResult, contact_sheet
from foundry3d.graphs import CHECKPOINTS, validate_graph
from foundry3d.inspect_glb import inspect_glb, write_glb

FIXTURES = Path(__file__).parent / 'fixtures'
CUBE_CORNERS = [(x, y, z) for x in (-0.5, 0.5) for y in (0.0, 1.0) for z in (-0.5, 0.5)]
CUBE_FACES = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]


def png_bytes(size=8, colour=(180, 120, 90)):
    out = io.BytesIO()
    Image.new('RGB', (size, size), colour).save(out, 'PNG')
    return out.getvalue()


def build_glb(path, faces=CUBE_FACES, corners=CUBE_CORNERS, lift=0.0, textured=True, split=False, tangents=False):
    points = np.array(corners, dtype=np.float32) + np.array((0.0, lift, 0.0), dtype=np.float32)
    index = np.array(faces, dtype=np.uint32)
    if split:
        points = points[index.reshape(-1)]
        index = np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
    chunks = [points.tobytes(), index.tobytes()]
    views = [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(chunks[0])}, {'buffer': 0, 'byteOffset': len(chunks[0]), 'byteLength': len(chunks[1])}]
    document = {
        'asset': {'version': '2.0', 'generator': 'foundry3d tests'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'cube'}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1, 'material': 0}]}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': len(points), 'type': 'VEC3', 'min': points.min(axis=0).tolist(), 'max': points.max(axis=0).tolist()},
            {'bufferView': 1, 'componentType': 5125, 'count': int(index.size), 'type': 'SCALAR'},
        ],
        'materials': [{'name': 'surface', 'pbrMetallicRoughness': {}}],
    }
    if tangents:
        chunks.append(np.tile(np.array((1.0, 0.0, 0.0, 1.0), dtype=np.float32), (len(points), 1)).tobytes())
        views.append({'buffer': 0, 'byteOffset': len(chunks[0]) + len(chunks[1]), 'byteLength': len(chunks[2])})
        document['accessors'].append({'bufferView': 2, 'componentType': 5126, 'count': len(points), 'type': 'VEC4'})
        document['meshes'][0]['primitives'][0]['attributes']['TANGENT'] = 2
    if textured:
        offset = sum(len(c) for c in chunks)
        document['images'], document['textures'] = [], []
        for name, size in (('basecolor', 16), ('orm', 8), ('normal', 8)):
            data = png_bytes(size)
            data += b'\x00' * (-len(data) % 4)
            views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
            document['images'].append({'name': name, 'mimeType': 'image/png', 'bufferView': len(views) - 1})
            document['textures'].append({'source': len(document['images']) - 1})
            chunks.append(data)
            offset += len(data)
        document['materials'][0]['pbrMetallicRoughness'] = {'baseColorTexture': {'index': 0}, 'metallicRoughnessTexture': {'index': 1}}
        document['materials'][0]['normalTexture'] = {'index': 2}
    binary = b''.join(chunks)
    document['bufferViews'] = views
    document['buffers'] = [{'byteLength': len(binary)}]
    write_glb(path, document, binary)
    return Path(path)


def build_depth_glb(path, side=24, backdrop=4):
    rows, columns = np.mgrid[:side, :side]
    spots = np.stack([columns / (side - 1), rows / (side - 1)], axis=-1).reshape(-1, 2).astype(np.float32)
    depth = -3.0 - 0.4 * np.cos((spots[:, 0] - 0.5) * 3.0)
    points = np.stack([(spots[:, 0] - 0.5) * 1.2 + 0.3, (0.5 - spots[:, 1]) * 2.0, depth], axis=-1).astype(np.float32)
    texture = np.zeros((side, side, 3), dtype=np.uint8)
    texture[:, backdrop:] = (200, 120, 60)
    out = io.BytesIO()
    Image.fromarray(texture).save(out, 'PNG')
    picture = out.getvalue() + b'\x00' * (-len(out.getvalue()) % 4)
    index = np.arange(len(points) // 3 * 3, dtype=np.uint32)
    chunks = [points.tobytes(), spots.tobytes(), index.tobytes(), picture]
    views, offset = [], 0
    for chunk in chunks:
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(chunk)})
        offset += len(chunk)
    document = {
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'TEXCOORD_0': 1}, 'indices': 2, 'material': 0}]}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': len(points), 'type': 'VEC3', 'min': points.min(axis=0).tolist(), 'max': points.max(axis=0).tolist()},
            {'bufferView': 1, 'componentType': 5126, 'count': len(points), 'type': 'VEC2'},
            {'bufferView': 2, 'componentType': 5125, 'count': int(index.size), 'type': 'SCALAR'},
        ],
        'materials': [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}], 'textures': [{'source': 0}], 'images': [{'mimeType': 'image/png', 'bufferView': 3}],
        'bufferViews': views, 'buffers': [{'byteLength': offset}],
    }
    write_glb(path, document, b''.join(chunks))
    return Path(path)


VOXEL_CELLS = [[x, y, z] for y in range(2, 9) for x in range(3, 6) for z in range(4, 6)]
OUTPUT_CLASSES = {'SaveGLB': ('3d', '.glb'), 'SaveImage': ('images', '.png'), 'Foundry3DSaveVoxels': ('voxels', '.json')}


def socket_frame(payload: dict) -> bytes:
    body = json.dumps(payload).encode()
    head = bytes([0x81, len(body)]) if len(body) < 126 else bytes([0x81, 126]) + len(body).to_bytes(2, 'big')
    return head + body


@pytest.fixture
def cube_glb(tmp_path):
    return build_glb(tmp_path / 'cube.glb')


@pytest.fixture
def glb_factory(tmp_path):
    def make(name='mesh.glb', **options):
        return build_glb(tmp_path / name, **options)
    return make


@pytest.fixture(autouse=True)
def private_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    for key in ('FOUNDRY3D_CONFIG', 'FOUNDRY3D_REMOTE_HOST', 'FOUNDRY3D_REMOTE_URL', 'FOUNDRY3D_REMOTE_TOKEN', 'FOUNDRY3D_REMOTE_CHILD', 'FOUNDRY3D_GPU', 'CUDA_VISIBLE_DEVICES'):
        monkeypatch.delenv(key, raising=False)
    return home


@pytest.fixture
def config(tmp_path):
    return Config(cache_dir=tmp_path / 'cache', output_dir=tmp_path / 'assets', blender=tmp_path / 'blender', sources={})


def disc(size):
    yy, xx = np.mgrid[:size, :size]
    return (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (size * 0.3) ** 2


def subject_picture(target, size=256):
    canvas = np.full((size, size, 3), 236, dtype=np.uint8)
    canvas[disc(size)] = (170, 96, 60)
    Image.fromarray(canvas).save(target, 'PNG')
    return target


def fake_finish(config, raw, name, out, settings, source='', reference=None, log=None):
    settings = settings.validated()
    out = Path(out)
    (out / 'views').mkdir(parents=True, exist_ok=True)
    glb = build_glb(out / f'{name}.glb')
    views = {}
    for k, view in enumerate(VIEW_NAMES):
        views[view] = out / 'views' / f'{name}_{view}.jpg'
        Image.new('RGB', (64, 64), (40 + 20 * k, 90, 120)).save(views[view])
    textures = {}
    for kind, tail in (('colour', '_basecolor.jpg'), ('finish', '_orm.png'), ('normal', '_normal.png')):
        textures[kind] = out / f'{name}{tail}'
        Image.new('RGB', (8, 8), (128, 128, 255)).save(textures[kind])
    inspection = inspect_glb(glb)
    card = {
        'name': name, 'source': source, 'passed': True, 'problems': [], 'warnings': [], 'triangles': inspection['triangles'], 'triangleBudget': settings.tris,
        'vertices': inspection['vertices'], 'solids': 1, 'nonManifoldEdges': 0, 'insideOutSolids': 0, 'volume': 1.0, 'bounds': inspection['bounds'], 'size': inspection['size'],
        'zMin': 0.0, 'material': settings.material, 'plinth': settings.plinth, 'textureSize': settings.texture, 'textures': {k: v.name for k, v in textures.items()},
        'inspection': {'vramEstimateMB': inspection['vramEstimateMB'], 'fileBytes': inspection['fileBytes']},
    }
    (out / f'{name}.json').write_text(json.dumps(card))
    sheet = contact_sheet(views, card, out / f'{name}_sheet.jpg', reference)
    if log:
        log('fake finish complete')
    return FinishResult(glb, card, textures, views, sheet, inspection, 0.01, ['fake finish complete'])


class FakeComfy:
    def __init__(self, tmp_path):
        self.object_info = json.loads((FIXTURES / 'object_info.json').read_text())
        self.prompts, self.uploads, self.history = [], {}, {}
        self.glb = build_glb(tmp_path / 'raw_source.glb').read_bytes()
        self.depth = build_depth_glb(tmp_path / 'depth_source.glb').read_bytes()
        self.voxels = json.dumps({'resolution': [32, 32, 32], 'cells': VOXEL_CELLS}).encode()
        self.problems = []
        self.missing, self.listeners, self.early, self.viewed = set(), {}, [], []
        self.hold = 0.0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def reply(self, payload, kind='application/json'):
                body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def upgrade(self, client):
                accept = base64.b64encode(hashlib.sha1((self.headers['Sec-WebSocket-Key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()).decode()
                self.wfile.write(f'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n'.encode())
                self.wfile.flush()
                fake.listeners[client] = self.wfile
                try:
                    while self.rfile.read(1):
                        pass
                except OSError:
                    pass
                fake.listeners.pop(client, None)

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                if parsed.path == '/ws' and fake.hold:
                    return self.upgrade(query['clientId'][0])
                if parsed.path.startswith('/object_info/'):
                    name = urllib.parse.unquote(parsed.path.rsplit('/', 1)[1])
                    return self.reply({name: fake.object_info[name]} if name in fake.object_info and name not in fake.missing else {})
                if parsed.path == '/system_stats':
                    return self.reply({'system': {'comfyui_version': '0.43.1'}, 'devices': [{'name': 'cuda:0 Test GPU', 'type': 'cuda', 'vram_total': 24 * 2 ** 30, 'vram_free': 23 * 2 ** 30}]})
                if parsed.path == '/object_info':
                    return self.reply(fake.object_info)
                if parsed.path.startswith('/models/'):
                    folder = parsed.path.rsplit('/', 1)[1]
                    return self.reply([c.filename for c in CHECKPOINTS if c.folder == folder])
                if parsed.path.startswith('/history/'):
                    ident = parsed.path.rsplit('/', 1)[1]
                    return self.reply({ident: fake.history[ident]} if ident in fake.history else {})
                if parsed.path == '/view':
                    name = query['filename'][0]
                    fake.viewed.append(name)
                    if name.endswith('.json'):
                        return self.reply(fake.voxels)
                    if name.endswith('.glb'):
                        return self.reply(fake.depth if '_points' in name else fake.glb, 'model/gltf-binary')
                    out = io.BytesIO()
                    if 'matte' in name:
                        Image.fromarray((disc(256) * 255).astype(np.uint8)).save(out, 'PNG')
                    else:
                        subject_picture(out)
                    return self.reply(out.getvalue(), 'image/png')
                self.send_error(404)

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                if self.path == '/upload/image':
                    name = body.split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
                    fake.uploads[name] = len(body)
                    return self.reply({'name': name, 'subfolder': '', 'type': 'input'})
                if self.path == '/prompt':
                    graph = json.loads(body)['prompt']
                    fake.prompts.append(graph)
                    fake.problems += validate_graph(graph, fake.object_info)
                    ident = f'prompt-{len(fake.prompts)}'
                    outputs = {}
                    for name, node in graph.items():
                        if node['class_type'] in OUTPUT_CLASSES:
                            group, suffix = OUTPUT_CLASSES[node['class_type']]
                            stem = node['inputs']['filename_prefix'].split('/')[-1]
                            outputs[name] = {group: [{'filename': f'{stem}_00001_{suffix}', 'subfolder': 'foundry3d', 'type': 'output'}]}
                    entry = {'status': {'status_str': 'success', 'completed': True}, 'outputs': outputs}
                    listener = fake.listeners.get(json.loads(body).get('client_id'))
                    if not listener:
                        fake.history[ident] = entry
                        return self.reply({'prompt_id': ident})

                    def stream():
                        for name, output in outputs.items():
                            listener.write(socket_frame({'type': 'executed', 'data': {'node': name, 'output': output, 'prompt_id': ident}}))
                            listener.flush()
                        time.sleep(fake.hold)
                        fake.early += list(fake.viewed)
                        fake.history[ident] = entry

                    threading.Thread(target=stream, daemon=True).start()
                    return self.reply({'prompt_id': ident})
                self.send_error(404)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_comfy(tmp_path):
    server = FakeComfy(tmp_path)
    yield server
    server.close()


OPEN_CUBE = CUBE_FACES[:-2]


def torn_finish(config, raw, name, out, settings, source='', reference=None, log=None):
    from foundry3d.errors import QualityError
    from foundry3d.finish_mesh import judged
    done = fake_finish(config, raw, name, out, settings, source, reference, log)
    build_glb(done.glb, faces=OPEN_CUBE)
    done.card.update(passed=False, nonManifoldEdges=4, openEdges=4, problems=['4 non-manifold edges'], verdict=judged(False, settings.strict), strict=settings.strict)
    (Path(out) / f'{name}.json').write_text(json.dumps(done.card))
    if settings.strict:
        raise QualityError(f'{name} failed the quality gate: 4 non-manifold edges. Files were kept in {out} for inspection.')
    return done


def broken_finish(config, raw, name, out, settings, source='', reference=None, log=None):
    from foundry3d.errors import FinishError
    (Path(out) / f'{name}_basecolor.jpg').write_bytes(b'half written')
    raise FinishError('Blender finishing failed (exit 1):\nno closed mesh after decimation and repair')


@pytest.fixture
def torn(monkeypatch, ready):
    import foundry3d.pipeline
    monkeypatch.setattr(foundry3d.pipeline, 'finish_mesh', torn_finish)
    return ready


@pytest.fixture
def broken(monkeypatch, ready):
    import foundry3d.pipeline
    monkeypatch.setattr(foundry3d.pipeline, 'finish_mesh', broken_finish)
    return ready


@pytest.fixture
def ready(monkeypatch, config, fake_comfy):
    import foundry3d.comfy
    import foundry3d.pipeline
    monkeypatch.setattr(foundry3d.pipeline, 'finish_mesh', fake_finish)
    monkeypatch.setattr(foundry3d.comfy, 'POLL', 0.01)
    return config.with_overrides(comfy_url=fake_comfy.url)
