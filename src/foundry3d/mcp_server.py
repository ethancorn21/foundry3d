from __future__ import annotations

import json
import sys

from . import materials
from .config import Config
from .errors import FoundryError, QualityError
from .inspect_glb import inspect_glb
from .pipeline import Foundry
from .setup_models import doctor

PROTOCOLS = ('2025-06-18', '2025-03-26', '2024-11-05')
SERVER = {'name': 'foundry3d', 'version': '0.1.0'}
REVIEW = 'Open preview_sheet (a 7-view image: front, quarter, side, back, top, detail, base_contact) and look at it before accepting this asset. qa_report.passed only proves the mesh is closed, grounded and within budget; it cannot tell you whether the object looks right. A verdict of "warn" means the mesh was finished best-effort and is not watertight: qa_report.problems lists what is left.'
INSTRUCTIONS = 'foundry3d turns a text prompt or a picture of one object into a game-ready .glb with baked PBR textures on local hardware. A generation takes several minutes. Call check_environment first if a generation fails. After every generation, view the returned preview_sheet image before accepting the asset.'

FINISH_PROPERTIES = {
    'tris': {'type': 'integer', 'description': 'Triangle budget of the finished mesh.', 'default': 15000, 'minimum': 200},
    'material': {'type': 'string', 'enum': list(materials.MATERIALS), 'default': 'native', 'description': 'native keeps the generated PBR surface and suits any subject; the others recast the whole object in one material.'},
    'plinth': {'type': 'string', 'enum': list(materials.PLINTHS), 'default': 'none', 'description': 'Pedestal under the object. none grounds the object itself on z = 0.'},
    'out_dir': {'type': 'string', 'description': 'Folder that receives one subfolder per asset. Defaults to the configured asset library.'},
    'name': {'type': 'string', 'description': 'Asset name; defaults to a slug of the prompt or picture name.'},
    'seed': {'type': 'integer', 'default': 42},
    'texture_res': {'type': 'integer', 'enum': list(materials.TEXTURE_SIZES), 'default': 2048},
    'size': {'type': 'number', 'default': 1.0, 'description': 'Longest dimension of the object in metres.'},
    'plinth_height': {'type': 'number', 'default': 0.05, 'description': 'Pedestal height as a share of the object size.'},
    'plinth_color': {'type': 'string', 'description': 'Pedestal colour as hex, for example #6b6257.'},
    'base': {'type': 'string', 'default': 'auto', 'description': 'auto trims the soles flat; strip removes a generated pedestal or ground slab; keep leaves it; a number cuts at that share of the height.'},
    'protect': {'type': 'string', 'enum': ['thin', 'top', 'none'], 'default': 'thin', 'description': 'What decimation spares: thin features, the top of the object (heads), or nothing.'},
    'roughness_scale': {'type': 'number', 'default': 1.0},
    'metallic_scale': {'type': 'number', 'default': 1.0},
    'ao_strength': {'type': 'number', 'default': 0.5, 'minimum': 0, 'maximum': 1},
    'yaw': {'type': 'number', 'default': 0.0, 'description': 'Turn the object about the vertical axis, in degrees.'},
    'force': {'type': 'boolean', 'default': False, 'description': 'Ignore cached pictures, meshes and assets.'},
    'strict': {'type': 'boolean', 'default': False, 'description': 'Fail instead of returning a best-effort asset when the mesh cannot be fully closed. Without it such an asset is returned with verdict "warn" and its open-edge count in qa_report.'},
}
RESULT_NOTE = ' Returns glb_path, preview_sheet, textures, views, qa_report and timings.'
TOOLS = [
    {
        'name': 'generate_3d_asset',
        'description': 'Generate a game-ready 3D asset (.glb with base colour, occlusion-roughness-metallic and normal maps) from a text prompt. Describe one object. Takes several minutes.' + RESULT_NOTE,
        'inputSchema': {'type': 'object', 'required': ['prompt'], 'additionalProperties': False, 'properties': {
            'prompt': {'type': 'string', 'description': 'The object to make, for example "carved wooden medieval tankard with iron bands".'},
            'negative_prompt': {'type': 'string', 'description': 'Things to keep out of the reference picture. Only acts when guidance is above 1.'},
            'guidance': {'type': 'number', 'default': 1.0},
            'aspect': {'type': 'string', 'default': '1:1', 'description': 'Reference picture aspect ratio; use 3:4 or 2:3 for tall objects.'},
            **FINISH_PROPERTIES,
        }},
    },
    {
        'name': 'image_to_3d_asset',
        'description': 'Turn a picture of one object into a game-ready 3D asset. The background is removed automatically.' + RESULT_NOTE,
        'inputSchema': {'type': 'object', 'required': ['image_path'], 'additionalProperties': False, 'properties': {
            'image_path': {'type': 'string', 'description': 'Absolute path of a PNG, JPEG or WebP picture.'},
            **FINISH_PROPERTIES,
        }},
    },
    {
        'name': 'inspect_3d_asset',
        'description': 'Quality report for any .glb file: triangles, closed solids, non-manifold edges, inside-out solids, bounds, ground contact, textures and a VRAM estimate. Needs no GPU.',
        'inputSchema': {'type': 'object', 'required': ['glb_path'], 'additionalProperties': False, 'properties': {'glb_path': {'type': 'string'}}},
    },
    {
        'name': 'list_material_presets',
        'description': 'List the material presets and plinth shapes that generate_3d_asset and image_to_3d_asset accept.',
        'inputSchema': {'type': 'object', 'additionalProperties': False, 'properties': {}},
    },
    {
        'name': 'check_environment',
        'description': 'Check that the GPU, ComfyUI, its nodes, the model checkpoints and Blender are ready, with a fix for anything that is not.',
        'inputSchema': {'type': 'object', 'additionalProperties': False, 'properties': {'deep': {'type': 'boolean', 'default': False, 'description': 'Start ComfyUI and validate every graph input.'}}},
    },
]
TOOL_NAMES = tuple(tool['name'] for tool in TOOLS)


class McpServer:
    def __init__(self, config: Config, foundry_factory=None, send=None):
        self.config = config
        self.foundry_factory = foundry_factory or (lambda: Foundry(config, on_log=lambda text: print(text, file=sys.stderr, flush=True)))
        self.send = send or (lambda message: None)

    def reply(self, ident, result=None, error=None):
        return {'jsonrpc': '2.0', 'id': ident, **({'error': error} if error else {'result': result})}

    def handle(self, message: dict):
        method, ident = message.get('method'), message.get('id')
        if method is None or ident is None:
            return None
        params = message.get('params') or {}
        if method == 'initialize':
            wanted = params.get('protocolVersion')
            return self.reply(ident, {'protocolVersion': wanted if wanted in PROTOCOLS else PROTOCOLS[0], 'capabilities': {'tools': {'listChanged': False}}, 'serverInfo': SERVER, 'instructions': INSTRUCTIONS})
        if method == 'ping':
            return self.reply(ident, {})
        if method == 'tools/list':
            return self.reply(ident, {'tools': TOOLS})
        if method == 'tools/call':
            name = params.get('name')
            if name not in TOOL_NAMES:
                return self.reply(ident, error={'code': -32602, 'message': f'unknown tool: {name}'})
            return self.reply(ident, self.call(name, params.get('arguments') or {}, (params.get('_meta') or {}).get('progressToken')))
        return self.reply(ident, error={'code': -32601, 'message': f'method not found: {method}'})

    def progress(self, token):
        if token is None:
            return None
        seen = {'count': 0}

        def report(event):
            if event['status'] == 'preview' or event['status'] == 'running' and event.get('progress') is not None:
                return
            seen['count'] += 1
            self.send({'jsonrpc': '2.0', 'method': 'notifications/progress', 'params': {'progressToken': token, 'progress': event['index'] + (0 if event['status'] == 'running' else 1), 'total': 8, 'message': f"{event['stage']}: {event['status']}"}})
        return report

    def call(self, name: str, arguments: dict, token=None) -> dict:
        try:
            payload = json.loads(json.dumps(self.run(name, dict(arguments), token)))
            return {'content': [{'type': 'text', 'text': json.dumps(payload, indent=1)}], 'structuredContent': payload, 'isError': False}
        except (FoundryError, ValueError, TypeError, OSError) as problem:
            payload = {'error': type(problem).__name__, 'message': str(problem), 'quality_gate': isinstance(problem, QualityError)}
            return {'content': [{'type': 'text', 'text': json.dumps(payload, indent=1)}], 'structuredContent': payload, 'isError': True}

    def run(self, name: str, arguments: dict, token) -> dict:
        if name == 'list_material_presets':
            return {'materials': materials.list_materials(), 'plinths': materials.PLINTHS, 'default_material': 'native', 'default_plinth': 'none'}
        if name == 'inspect_3d_asset':
            return inspect_glb(arguments['glb_path'])
        if name == 'check_environment':
            return doctor(self.config, bool(arguments.get('deep')))
        if name == 'image_to_3d_asset':
            arguments['image'] = arguments.pop('image_path')
        foundry = self.foundry_factory()
        try:
            result = foundry.generate(on_event=self.progress(token), **arguments)
        finally:
            foundry.close()
        return {**result.to_dict(), 'review': REVIEW}


def serve_stdio(config: Config, source=None, sink=None) -> int:
    source, sink = source or sys.stdin, sink or sys.stdout

    def send(message):
        sink.write(json.dumps(message, separators=(',', ':')) + '\n')
        sink.flush()

    server = McpServer(config, send=send)
    for line in source:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            send({'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'parse error'}})
            continue
        if isinstance(message, list):
            replies = [reply for reply in (server.handle(item) for item in message) if reply]
            if replies:
                send(replies)
            continue
        reply = server.handle(message)
        if reply:
            send(reply)
    return 0
