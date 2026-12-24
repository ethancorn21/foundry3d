from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

from .comfy import ComfySession, gpu_environment, saved_files
from .config import Config
from .errors import ComfyError, ConfigError, FinishError, FoundryError
from .finish_mesh import THUMB_VIEW, VIEW_NAMES, contact_sheet, open_edges_of, views_mode
from .graphs import detail_sharpen_graph, normal_map_graph
from .inspect_glb import inspect_glb, link_occlusion
from .materials import TEXTURE_SIZES
from .pipeline import MANIFEST

REFINE_SCRIPT = Path(__file__).parent / 'blender' / 'refine_scene.py'
STUDIO_GREY = (200, 200, 200)
SHARPEN_TEMPLATE = 'Ultra-sharp macro orthographic product photograph of {subject}, crisp fine details, sharp clean edges, flat even diffuse lighting, no shadows, preserve exact layout, geometry and colors'
SHARPEN_NEGATIVE = 'blurry, soft focus, noise, jpeg artifacts, cast shadows, reflections, text, watermark, changed layout, distorted geometry'
ZONE_RANGE = (1, 4)
RESOLUTION_RANGE = (256, 2048)
RESOLUTION_STEP = 16
CROP_FRAC = 0.42
TONE = 0.7
PREVIEW_FOLDER = 'refine'
GEOMETRY_KEYS = ('triangles', 'nonManifoldEdges', 'insideOutSolids', 'solids')
INSPECTION_KEYS = ('passed', 'problems', 'triangles', 'vertices', 'solids', 'nonManifoldEdges', 'insideOutSolids', 'misorientedEdges', 'degenerateTriangles', 'foldedFaces', 'zMin', 'size', 'vramEstimateMB', 'fileBytes', 'hasTangents')
Z_DRIFT = 1e-4


def validated(zones: int, resolution: int, texture_res: int | None, normal_strength: float, views) -> str:
    if not ZONE_RANGE[0] <= zones <= ZONE_RANGE[1]:
        raise ValueError(f'zones must be between {ZONE_RANGE[0]} and {ZONE_RANGE[1]}')
    if not RESOLUTION_RANGE[0] <= resolution <= RESOLUTION_RANGE[1] or resolution % RESOLUTION_STEP:
        raise ValueError(f'the close-up resolution must be a multiple of {RESOLUTION_STEP} between {RESOLUTION_RANGE[0]} and {RESOLUTION_RANGE[1]}')
    if texture_res is not None and texture_res not in TEXTURE_SIZES:
        raise ValueError(f'texture size {texture_res} is not one of {TEXTURE_SIZES}')
    if not 0.0 <= normal_strength <= 1.0:
        raise ValueError('normal strength must be between 0 and 1')
    return views_mode(views)


def humanized(name: str) -> str:
    return re.sub(r'[-_]+', ' ', re.sub(r'-\d+$', '', name)).strip() or 'the object'


def sharpen_prompt(subject: str) -> str:
    return SHARPEN_TEMPLATE.format(subject=subject.strip().rstrip('.'))


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def located_asset(folder: Path, glb: Path, manifest: dict | None) -> dict:
    if not glb.is_file():
        raise FoundryError(f'no model at {glb}')
    return {'folder': folder, 'glb': glb, 'name': glb.stem, 'manifest': manifest}


def resolve_target(config: Config, target) -> dict:
    path = Path(str(target)).expanduser()
    if not path.exists() and (Path(config.output_dir) / str(target)).exists():
        path = Path(config.output_dir) / str(target)
    if not path.exists():
        raise FoundryError(f'no asset folder, {MANIFEST} or .glb at {target} (nor an asset of that name in {config.output_dir})')
    path = path.resolve()
    if path.is_dir():
        manifest = read_json(path / MANIFEST)
        if manifest and manifest.get('glb'):
            return located_asset(path, path / manifest['glb'], manifest)
        models = sorted(path.glob('*.glb'))
        if len(models) != 1:
            raise FoundryError(f'{path} has no {MANIFEST} and {len(models)} .glb files; name the .glb to refine')
        return located_asset(path, models[0], None)
    if path.suffix.lower() == '.json':
        manifest = read_json(path)
        if not manifest or not manifest.get('glb'):
            raise FoundryError(f'{path} is not a foundry3d {MANIFEST}')
        return located_asset(path.parent, path.parent / manifest['glb'], manifest)
    if path.suffix.lower() == '.glb':
        manifest = read_json(path.parent / MANIFEST)
        return located_asset(path.parent, path, manifest if manifest and manifest.get('glb') == path.name else None)
    raise FoundryError(f'{path} is not an asset folder, {MANIFEST} or .glb file')


def asset_files(source: dict) -> list[Path]:
    name = source['name']
    return [path for path in source['folder'].iterdir() if path.name == f'{name}.glb' or path.name.startswith((f'{name}_', f'{name}.')) or path.name in ('views', 'reference.png', 'reference.jpg')]


def staged(source: dict, out_dir) -> dict:
    if out_dir is None:
        return source
    out = Path(out_dir).expanduser().resolve()
    here = source['folder'].resolve()
    if out == here:
        return source
    if out.is_relative_to(here):
        raise FoundryError(f'the refined copy cannot go inside the asset it copies ({out} is in {here})')
    if source['manifest']:
        shutil.copytree(here, out, dirs_exist_ok=True)
    else:
        out.mkdir(parents=True, exist_ok=True)
        for path in asset_files(source):
            if path.is_dir():
                shutil.copytree(path, out / path.name, dirs_exist_ok=True)
            else:
                shutil.copy2(path, out / path.name)
    return {**source, 'folder': out, 'glb': out / source['glb'].name}


def run_blender(config: Config, mode: str, spec: dict, scratch: Path, log) -> list[str]:
    spec_path = Path(scratch) / f'{mode}_spec.json'
    spec_path.write_text(json.dumps(spec))
    command = [str(config.blender), '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(REFINE_SCRIPT), '--', '--mode', mode, '--spec', str(spec_path)]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=gpu_environment(config))
    lines, said = [], []
    for line in proc.stdout:
        lines.append(line.rstrip())
        if line.startswith('[refine]'):
            said.append(line[len('[refine] '):].rstrip())
            log(said[-1])
    code = proc.wait()
    if code != 0:
        tail = '\n'.join(line for line in lines[-40:] if not line.startswith(('Fra:', 'Saved:')))
        raise FinishError(f'Blender refine {mode} failed (exit {code}):\n{tail}')
    return said


def grey_backed(source: Path, target: Path) -> Path:
    picture = Image.open(source).convert('RGBA')
    sheet = Image.new('RGBA', picture.size, (*STUDIO_GREY, 255))
    sheet.alpha_composite(picture)
    sheet.convert('RGB').save(target)
    return target


def fetched(client, entry: dict, target: Path, side: int, what: str) -> Path:
    saved = saved_files(entry, ('.png',))
    if not saved:
        raise ComfyError(f'the {what} graph finished without saving a picture')
    picture = Image.open(io.BytesIO(client.view(saved[0]))).convert('RGB')
    if picture.size != (side, side):
        picture = picture.resize((side, side), Image.LANCZOS)
    picture.save(target)
    return target


def digest(path: Path, *extra) -> str:
    return hashlib.sha1(Path(path).read_bytes() + json.dumps(extra).encode()).hexdigest()[:12]


def synthesized(client, scratch: Path, zone: dict, prompt: str, seed: int, side: int, normals: bool, log) -> dict:
    stem = f"zone_{zone['index']}"
    grey = grey_backed(scratch / zone['albedo'], scratch / f'{stem}_grey.png')
    key = digest(grey, prompt, seed + zone['index'])
    sent = client.upload_image(grey, f'foundry3d_refine_{key}.png')
    entry = client.run(detail_sharpen_graph(sent, prompt, SHARPEN_NEGATIVE, seed + zone['index'], side, f'foundry3d/refine_{key}'))
    sharp = fetched(client, entry, scratch / f'{stem}_sharp.png', side, 'detail sharpening')
    made = {**zone, 'grey': grey.name, 'sharp': sharp.name}
    log(f'{stem}: sharpened {side}px close-up with Qwen-Image')
    if normals:
        sent = client.upload_image(sharp, f'foundry3d_refine_{key}_sharp.png')
        entry = client.run(normal_map_graph(sent, f'foundry3d/refine_{key}_normal'))
        made['normal'] = fetched(client, entry, scratch / f'{stem}_normal.png', side, 'normal synthesis').name
        log(f'{stem}: surface normals synthesized with MoGe-2')
    return made


def kept_previews(scratch: Path, folder: Path, zones: list[dict]) -> dict:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    kept = {}
    for zone in zones:
        for kind, label in (('grey', 'before'), ('sharp', 'sharp'), ('normal', 'normal')):
            if zone.get(kind) and (scratch / zone[kind]).is_file():
                target = folder / f"zone_{zone['index']}_{label}.png"
                shutil.copyfile(scratch / zone[kind], target)
                kept.setdefault(zone['index'], {})[label] = target
    return kept


def geometry_drift(before: dict, after: dict) -> list[str]:
    drift = [f'{key} changed from {before[key]} to {after[key]}' for key in GEOMETRY_KEYS if before.get(key) != after.get(key)]
    if abs((before.get('zMin') or 0.0) - (after.get('zMin') or 0.0)) > Z_DRIFT:
        drift.append(f"zMin moved from {before.get('zMin')} to {after.get('zMin')}")
    return drift


def updated_card(card_path: Path, summary: dict, inspection: dict, record: dict) -> dict | None:
    card = read_json(card_path)
    if card is None:
        return None
    card['textureSize'] = summary['textureSize']
    card['textures'] = {**card.get('textures', {}), **summary['textures']}
    card['inspection'] = {**card.get('inspection', {}), **{key: inspection[key] for key in INSPECTION_KEYS if key in inspection}}
    card['openEdges'] = open_edges_of(card)
    card['refine'] = record
    card_path.write_text(json.dumps(card, indent=1))
    return card


def updated_manifest(folder: Path, card: dict | None, textures: dict, views: dict, sheet: Path | None, record: dict, seconds: float):
    path = folder / MANIFEST
    saved = read_json(path)
    if saved is None:
        return
    relative = lambda target: str(Path(target).relative_to(folder))
    saved['textures'] = {**saved.get('textures', {}), **{kind: relative(target) for kind, target in textures.items()}}
    if views:
        saved['views'] = {kind: relative(target) for kind, target in views.items()}
    if sheet:
        saved['sheet'] = relative(sheet)
    if card is not None:
        saved['qa_report'] = card
    saved['timings'] = {**saved.get('timings', {}), 'refine': round(seconds, 2)}
    saved['settings'] = {**saved.get('settings', {}), 'refine': record['settings']}
    saved['refined'] = record
    path.write_text(json.dumps(saved, indent=1))


def refine_asset(config: Config, target, zones: int = 2, resolution: int = 1024, texture_res: int | None = None, prompt: str | None = None, normal_strength: float = 0.0, seed: int = 42, out_dir=None, views='all', session: ComfySession | None = None, on_log=None) -> dict:
    log = on_log or (lambda text: None)
    mode = validated(zones, resolution, texture_res, normal_strength, views)
    if not config.blender or not Path(config.blender).is_file():
        raise ConfigError('Blender was not found. Install Blender 4.2 or newer and set FOUNDRY3D_BLENDER to its executable. `foundry3d doctor` shows what was detected.')
    source = resolve_target(config, target)
    asset = staged(source, out_dir)
    folder, glb, name = asset['folder'], asset['glb'], asset['name']
    subject = (prompt or (asset['manifest'] or {}).get('prompt') or humanized(name)).strip()
    sent_prompt = sharpen_prompt(subject)
    normals = normal_strength > 0
    before = inspect_glb(glb)
    started, timings = time.time(), {}
    own = session is None
    session = session or ComfySession(config, log)
    try:
        with tempfile.TemporaryDirectory(prefix='foundry3d-refine-') as scratch:
            scratch = Path(scratch)
            with session.finishing():
                run_blender(config, 'capture', {'glb': str(glb), 'scratch': str(scratch), 'zones': zones, 'resolution': resolution, 'crop_frac': CROP_FRAC}, scratch, log)
            captured = (read_json(scratch / 'zones.json') or {}).get('zones') or []
            timings['capture'] = round(time.time() - started, 2)
            if not captured:
                raise FoundryError(f'no detailed region was found on {name}; its albedo has no interior edges to sharpen')
            mark = time.time()
            client = session.get(log)
            try:
                made = [synthesized(client, scratch, zone, sent_prompt, seed, resolution, normals, log) for zone in captured]
            finally:
                session.close()
            timings['synthesize'] = round(time.time() - mark, 2)
            mark = time.time()
            spec = {
                'glb': str(glb), 'name': name, 'out': str(folder), 'scratch': str(scratch), 'zones': made, 'texture': texture_res, 'normal_strength': normal_strength,
                'tone': TONE, 'views': str(folder / 'views') if mode != 'none' else None, 'views_mode': mode, 'report': str(scratch / 'report.json'),
            }
            with session.finishing():
                run_blender(config, 'project', spec, scratch, log)
            summary = read_json(scratch / 'report.json')
            if summary is None:
                raise FinishError('Blender refine projection finished without writing its report')
            timings['project'] = round(time.time() - mark, 2)
            previews = kept_previews(scratch, folder / PREVIEW_FOLDER, made)
    finally:
        if own:
            session.close()
    link_occlusion(glb)
    after = inspect_glb(glb)
    drift = geometry_drift(before, after)
    timings['total'] = round(time.time() - started, 2)
    projected = {entry['index']: entry for entry in summary['zones']}
    zone_report = [{
        'index': zone['index'], 'view': zone['view'], 'score': zone['score'], 'box': zone['box'], 'scale_share': zone.get('scaleShare'), 'coverage': zone.get('coverage'),
        'texels': projected.get(zone['index'], {}).get('texels', 0), 'normal': bool(projected.get(zone['index'], {}).get('normal')), 'rejected': projected.get(zone['index'], {}).get('rejected'),
        'previews': {label: str(path) for label, path in previews.get(zone['index'], {}).items()},
    } for zone in made]
    record = {
        'zones': [{key: value for key, value in zone.items() if key != 'previews'} for zone in zone_report], 'refinedTexels': summary['refined'], 'coveredTexels': summary['covered'],
        'textureSize': summary['textureSize'], 'geometryDrift': drift, 'prompt': sent_prompt, 'device': summary.get('device'), 'timings': timings,
        'settings': {'zones': zones, 'resolution': resolution, 'texture_res': texture_res, 'normal_strength': normal_strength, 'seed': seed, 'views': mode, 'prompt': prompt},
    }
    card = updated_card(folder / f'{name}.json', summary, after, record)
    textures = {kind: folder / filename for kind, filename in ((card or {}).get('textures') or summary['textures']).items() if (folder / filename).is_file()}
    shots = (THUMB_VIEW,) if mode == 'thumb' else VIEW_NAMES if mode == 'all' else ()
    views_dir = folder / 'views'
    shown = {view: views_dir / f'{name}_{view}.jpg' for view in shots if (views_dir / f'{name}_{view}.jpg').is_file()}
    pick = (asset['manifest'] or {}).get('reference')
    reference = folder / pick if pick and (folder / pick).is_file() else None
    sheet = contact_sheet(shown, card, folder / f'{name}_sheet.jpg', reference) if mode == 'all' and shown and card else None
    updated_manifest(folder, card, textures, shown, sheet, record, timings['total'])
    for problem in drift:
        log(f'warning: geometry {problem} after re-export')
    return {
        'name': name, 'out_dir': str(folder), 'glb_path': str(glb), 'source_glb': str(source['glb']), 'copied': folder != source['folder'], 'prompt': sent_prompt,
        'zones': zone_report, 'texture_size': summary['textureSize'], 'refined_texels': summary['refined'], 'textures': {kind: str(path) for kind, path in textures.items()},
        'views': {view: str(path) for view, path in shown.items()}, 'preview_sheet': str(sheet) if sheet else None, 'geometry_drift': drift, 'timings': timings,
        'qa_report': card if card is not None else {key: after[key] for key in INSPECTION_KEYS if key in after},
    }
