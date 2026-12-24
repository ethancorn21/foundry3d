from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .config import Config
from .comfy import gpu_environment, node_files
from .errors import ComfyError, FinishError, FoundryError
from .finish_mesh import THUMB_VIEW, VIEW_NAMES, FinishSettings, contact_sheet, finish_mesh, open_edges_of, views_mode
from .graphs import SUBJECT_SIDE, ShapeSettings, isolate_part_graph, remove_part_graph
from .image_to_3d import clean_mask, image_to_3d, subject_mask
from .inspect_glb import inspect_glb, link_occlusion, read_glb
from .pipeline import MANIFEST, AssetResult, asset_folder, slug
from .refine import INSPECTION_KEYS, STUDIO_GREY, digest, fetched, grey_backed, read_json, resolve_target
from .touchup import blender_ready, camera_state, checked_mask

PART_SCRIPT = Path(__file__).parent / 'blender' / 'part_scene.py'
PART_TAG = 'attached_part_'
PART_TRIS, PART_TEXTURE, PART_VOXELS = 12000, 1024, 1536
PARTS_FOLDER = 'parts'
STAGES = (('capture', 'Framing the part'), ('synthesize', 'Picturing the part'), ('build', 'Shaping the part'), ('attach', 'Attaching'))
FILES = {'mask': 'mask.png', 'brush': 'mask.npy', 'capture': 'capture.png', 'crop': 'crop.png', 'anchor': 'anchor.json', 'part_ref': 'part_ref.png',
         'asked': 'part_prompt.json', 'combined': 'combined.glb', 'report': 'attach.json', 'base_ref': 'base_ref.png', 'located': 'located.json'}
ISOLATE_TEMPLATE = ('Studio product macro photograph of ONLY the isolated {part} shown in Image 1, completely separated from {subject}, centered full-frame with a comfortable margin '
                    'on a seamless flat neutral grey studio backdrop. Straight-on eye-level front view with slight 3D depth, a 15 degree three-quarter angle showing its thickness, '
                    'bevels and flat mounting back. Ultra-sharp clean edges, crisp symmetrical detail, soft even studio lighting, nothing else in the frame.')
ISOLATE_NEGATIVE = 'floor, ground, table, cast shadow, pedestal, hands, people, text, watermark, frame, border, blurry, distorted, melted, asymmetric, extra parts, surrounding object, background clutter'
REMOVE_NEGATIVE = 'blurry, distorted, changed shape, changed angle, changed colours, extra objects, text, watermark, frame, border, hole, scar, patch'
DEFAULT_PART = 'detail in the middle of Image 1'
DIFF_LEVEL, DIFF_BLUR, DIFF_SPECK = 36, 5, 0.0008
CROP_PAD = 0.18


def stage_rows() -> list[dict]:
    return [{'key': key, 'title': title, 'model': None, 'status': 'pending', 'seconds': None, 'progress': None} for key, title in STAGES]


def blender_part(config: Config, mode: str, spec: dict, scratch: Path, log) -> list[str]:
    spec_path = Path(scratch) / f'part_{mode}_spec.json'
    spec_path.write_text(json.dumps(spec))
    command = [str(config.blender), '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(PART_SCRIPT), '--', '--mode', mode, '--spec', str(spec_path)]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=gpu_environment(config))
    lines, said = [], []
    for line in proc.stdout:
        lines.append(line.rstrip())
        if line.startswith('[part]'):
            said.append(line[len('[part] '):].rstrip())
            log(said[-1])
    code = proc.wait()
    if code != 0:
        tail = '\n'.join(line for line in lines[-40:] if not line.startswith(('Fra:', 'Saved:')))
        quoted = next((line.strip() for line in reversed(lines) if 'paint over the object' in line or 'no surface to hold it' in line), None)
        raise FoundryError(quoted) if quoted else FinishError(f'Blender part {mode} failed (exit {code}):\n{tail}')
    return said


run_blender = blender_part


def isolate_prompt(description: str | None, subject: str | None) -> str:
    part = (description or '').strip().rstrip('.') or DEFAULT_PART
    return ISOLATE_TEMPLATE.format(part=part, subject=(subject or '').strip().rstrip('.') or 'the object')


def capture_part(config: Config, asset_dir, camera: dict, mask_bytes: bytes, scratch, on_log=None) -> dict:
    log = on_log or (lambda text: None)
    blender_ready(config)
    camera = camera_state(camera)
    mask = checked_mask(mask_bytes, camera)
    source = resolve_target(config, asset_dir)
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    np.save(scratch / FILES['brush'], mask)
    spec = {'glb': str(source['glb']), 'scratch': str(scratch), 'camera': camera, 'mask': str(scratch / FILES['brush']), 'report': str(scratch / FILES['anchor'])}
    run_blender(config, 'capture', spec, scratch, log)
    anchor = read_json(scratch / FILES['anchor'])
    if anchor is None:
        raise FinishError('Blender part capture finished without describing where the part goes')
    crop = scratch / FILES['crop']
    grey_backed(crop, crop)
    return {'capture': scratch / FILES['capture'], 'crop': crop, 'anchor': scratch / FILES['anchor'], 'summary': anchor}


def synthesize_part_ref(get_client, crop_path, prompt: str | None, seed: int, out_path, subject: str | None = None, on_log=None) -> Path:
    log = on_log or (lambda text: None)
    crop, out = Path(crop_path), Path(out_path)
    sent = isolate_prompt(prompt, subject)
    key = digest(crop, sent, seed)
    client = get_client()
    uploaded = client.upload_image(crop, f'foundry3d_part_{key}.png')
    entry = client.run(isolate_part_graph(uploaded, sent, ISOLATE_NEGATIVE, seed, f'foundry3d/part_{key}'))
    fetched(client, entry, out, SUBJECT_SIDE, 'part picture')
    out.with_name(FILES['asked']).write_text(json.dumps({'prompt': prompt, 'sent': sent, 'seed': seed}))
    log(f'pictured the part on its own (seed {seed})')
    return out


def next_part_name(glb: Path) -> str:
    document, _ = read_glb(glb)
    taken = [node.get('name', '') for node in document.get('nodes', [])] + [mesh.get('name', '') for mesh in document.get('meshes', [])]
    numbers = [int(name[len(PART_TAG):]) for name in taken if name.startswith(PART_TAG) and name[len(PART_TAG):].isdigit()]
    return f'{PART_TAG}{max(numbers, default=0) + 1}'


def fresh_problems(before: dict, after: dict) -> list[str]:
    return [problem for problem in after['problems'] if problem not in before['problems']]


@contextlib.contextmanager
def handed_over(session, config: Config):
    if session is None:
        yield
        return
    if not config.comfy_url:
        session.close()
    with session.finishing():
        yield


def kept_part(folder: Path, part_name: str, done, part_ref: Path) -> Path:
    home = folder / PARTS_FOLDER / part_name
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    for path in [done.glb, *done.textures.values(), done.glb.with_suffix('.json'), Path(part_ref)]:
        if Path(path).is_file():
            shutil.copy2(path, home / Path(path).name)
    return home


def swapped_in(combined: Path, glb: Path):
    staging = glb.with_name(f'.{glb.name}.{uuid.uuid4().hex[:8]}')
    shutil.copyfile(combined, staging)
    os.replace(staging, glb)


def attached_card(card_path: Path, inspection: dict, record: dict) -> dict | None:
    card = read_json(card_path)
    if card is None:
        return None
    card['inspection'] = {**card.get('inspection', {}), **{key: inspection[key] for key in INSPECTION_KEYS if key in inspection}}
    for key in ('triangles', 'solids', 'size'):
        if key in inspection:
            card[key] = inspection[key]
    card['nonManifoldEdges'] = inspection.get('nonManifoldEdges', card.get('nonManifoldEdges'))
    card['openEdges'] = open_edges_of(card)
    card.setdefault('bodyTriangleBudget', card.get('triangleBudget', 0))
    card['triangleBudget'] = card.get('triangleBudget', 0) + record.get('triangleBudget', 0)
    card['parts'] = (card.get('parts') or []) + [record]
    card_path.write_text(json.dumps(card, indent=1))
    return card


def attached_manifest(folder: Path, card: dict | None, views: dict, sheet: Path | None, record: dict, seconds: float) -> dict:
    path = folder / MANIFEST
    saved = read_json(path)
    if saved is None:
        raise FoundryError(f'{folder} has no {MANIFEST} to update')
    relative = lambda target: str(Path(target).relative_to(folder))
    saved['views'] = {**saved.get('views', {}), **{kind: relative(target) for kind, target in views.items()}}
    if sheet is not None:
        saved['sheet'] = relative(sheet)
    if card is not None:
        saved['qa_report'] = card
    saved['timings'] = {**saved.get('timings', {}), 'part': round(seconds, 2)}
    saved['parts'] = (saved.get('parts') or []) + [record]
    saved['revision'] = round(time.time(), 3)
    path.write_text(json.dumps(saved, indent=1))
    return saved


def build_and_attach_part(config: Config, get_client, asset_dir, part_ref_path, anchor_path, part_tris: int = PART_TRIS, part_texture: int = PART_TEXTURE, seed: int = 42, log=None,
                          session=None, prompt: str | None = None, views='thumb', on_node=None, on_stage=None) -> AssetResult:
    log = log or (lambda text: None)
    blender_ready(config)
    source = resolve_target(config, asset_dir)
    folder, glb, name = source['folder'], source['glb'], source['name']
    anchor_path, part_ref = Path(anchor_path), Path(part_ref_path)
    if not part_ref.is_file() or read_json(anchor_path) is None:
        raise FoundryError('there is no pictured part to build; start the part again')
    mode = views_mode(views)
    scratch = anchor_path.parent / 'build'
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    started = time.time()
    raw = image_to_3d(get_client, config.cache_dir, part_ref, ShapeSettings(seed=seed, voxels=PART_VOXELS), on_node=on_node, log=log)
    log(f"part shape ready{' from the cache' if raw.cached else f' in {raw.seconds:.0f}s'}")
    part_name = next_part_name(glb)
    with handed_over(session, config):
        done = finish_mesh(config, raw.path, part_name, scratch / 'part', FinishSettings(tris=part_tris, texture=part_texture, align=True, level=False, views='none'), raw.digest, part_ref, log)
        combined = scratch / FILES['combined']
        if on_stage:
            on_stage('attach')
        spec = {'glb': str(glb), 'part_glb': str(done.glb), 'part_name': part_name, 'anchor': str(anchor_path), 'out': str(combined), 'name': name,
                'views': str(scratch / 'views') if mode != 'none' else None, 'views_mode': mode, 'report': str(scratch / FILES['report'])}
        run_blender(config, 'attach', spec, scratch, log)
    fit = read_json(scratch / FILES['report'])
    if fit is None or not combined.is_file():
        raise FinishError('Blender part attach finished without writing the combined model')
    link_occlusion(combined)
    before, after = inspect_glb(glb), inspect_glb(combined)
    broken = fresh_problems(before, after)
    if broken:
        raise FinishError('the model with the new part failed its checks: ' + '; '.join(broken))
    home = kept_part(folder, part_name, done, part_ref)
    swapped_in(combined, glb)
    views_dir = folder / 'views'
    shown = {}
    for view in ((THUMB_VIEW,) if mode == 'thumb' else VIEW_NAMES if mode == 'all' else ()):
        made = scratch / 'views' / f'{name}_{view}.jpg'
        if made.is_file():
            views_dir.mkdir(exist_ok=True)
            shutil.copyfile(made, views_dir / made.name)
            shown[view] = views_dir / made.name
    asked = read_json(part_ref.with_name(FILES['asked'])) or {}
    anchor = read_json(anchor_path) or {}
    record = {'at': round(time.time(), 3), 'name': part_name, 'prompt': prompt if prompt is not None else asked.get('prompt'), 'seed': seed, 'pictureSeed': asked.get('seed'),
              'folder': str(home.relative_to(folder)), 'triangles': done.card.get('triangles'), 'triangleBudget': part_tris, 'textureSize': part_texture, 'side': anchor.get('side'),
              'anchor': anchor.get('anchor'), 'normal': anchor.get('normal'), 'span': [anchor.get('span_u'), anchor.get('span_v')], 'scale': fit.get('scale'),
              'flipped': fit.get('flipped'), 'lift': fit.get('lift'), 'size': fit.get('size'), 'seconds': round(time.time() - started, 2)}
    card = attached_card(folder / f'{name}.json', after, record)
    saved = read_json(folder / MANIFEST) or {}
    reference = folder / saved['reference'] if saved.get('reference') else None
    sheet = contact_sheet(shown, card, folder / f'{name}_sheet.jpg', reference) if mode == 'all' and len(shown) == len(VIEW_NAMES) and card else None
    attached_manifest(folder, card, shown, sheet, record, time.time() - started)
    log(f"{name}: {part_name} attached, {after['triangles']} triangles, {after['nonManifoldEdges']} open edges")
    return AssetResult.from_manifest(folder)


def removed_box(before: Image.Image, after: Image.Image) -> tuple[int, int, int, int] | None:
    after = after.convert('RGB')
    first = np.asarray(before.convert('RGB').resize(after.size, Image.LANCZOS), dtype=np.int16)
    second = np.asarray(after, dtype=np.int16)
    change = ndimage.uniform_filter(np.abs(first - second).max(axis=2).astype(np.float32), DIFF_BLUR)
    moved = ndimage.binary_opening(change > DIFF_LEVEL, iterations=2)
    labels, count = ndimage.label(moved)
    if not count:
        return None
    sizes = ndimage.sum(moved, labels, range(1, count + 1))
    biggest = int(np.argmax(sizes))
    if sizes[biggest] < DIFF_SPECK * moved.size:
        return None
    rows, columns = np.nonzero(labels == biggest + 1)
    scale_x, scale_y = before.size[0] / after.size[0], before.size[1] / after.size[1]
    return (int(columns.min() * scale_x), int(rows.min() * scale_y), int((columns.max() + 1) * scale_x), int((rows.max() + 1) * scale_y))


def within(box, frame) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = frame
    wide, tall = max(x1 - x0, 1), max(y1 - y0, 1)
    return tuple(float(np.clip(value, 0.0, 1.0)) for value in ((box[0] - x0) / wide, (box[1] - y0) / tall, (box[2] - x0) / wide, (box[3] - y0) / tall))


def squared_crop(picture: Image.Image, box, pad: float = CROP_PAD, side: int = SUBJECT_SIDE) -> Image.Image:
    x0, y0, x1, y1 = box
    reach = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = round(cx - reach / 2), round(cy - reach / 2)
    sheet = Image.new('RGB', (round(reach), round(reach)), STUDIO_GREY)
    sheet.paste(picture.convert('RGB').crop((max(left, 0), max(top, 0), min(left + round(reach), picture.size[0]), min(top + round(reach), picture.size[1]))), (max(-left, 0), max(-top, 0)))
    return sheet.resize((side, side), Image.LANCZOS)


def subject_box(client, picture_path: Path, tag: str) -> tuple[int, int, int, int]:
    picture = Image.open(picture_path)
    picture.load()
    solid = clean_mask(subject_mask(client, picture_path, picture, tag))
    rows, columns = np.nonzero(solid)
    if not len(rows):
        raise FoundryError('no object was found in the picture to take the part from')
    return int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1


def removed_part(get_client, picture_path: Path, part: str, seed: int, out_path: Path) -> Path:
    picture = Image.open(picture_path)
    key = digest(Path(picture_path), part, seed)
    client = get_client()
    uploaded = client.upload_image(Path(picture_path), f'foundry3d_whole_{key}.png')
    entry = client.run(remove_part_graph(uploaded, part, REMOVE_NEGATIVE, seed, f'foundry3d/base_{key}', resolution=max(picture.size)))
    saved = node_files(entry, 'save_base', ('.png',))
    if not saved:
        raise ComfyError('the part removal graph finished without saving a picture')
    made = Image.open(io.BytesIO(client.view(saved[0]))).convert('RGB')
    made.resize(picture.size, Image.LANCZOS).save(out_path)
    return Path(out_path)


def locate_part(config: Config, asset_dir, box, scratch: Path, log=None) -> Path:
    source = resolve_target(config, asset_dir)
    spec = {'glb': str(source['glb']), 'box': [float(value) for value in box], 'report': str(scratch / FILES['located'])}
    run_blender(config, 'locate', spec, scratch, log or (lambda text: None))
    return scratch / FILES['located']


def generate_with_part(foundry, options, on_event=None) -> AssetResult:
    config, log = foundry.config, foundry.on_log
    part = options.part.strip()
    whole = replace(options, part=None)
    work = Path(config.cache_dir) / 'parts' / uuid.uuid4().hex[:12]
    work.mkdir(parents=True, exist_ok=True)
    try:
        picture = Path(options.image) if options.image else foundry.generate_reference(options=whole, on_event=on_event).path
        base_ref = removed_part(foundry.client, picture, part, options.seed + 7, work / FILES['base_ref'])
        box = removed_box(Image.open(picture), Image.open(base_ref))
        if box is None:
            raise FoundryError(f'could not find the {part} in the picture; describe it the way it looks')
        frame = subject_box(foundry.client(), base_ref, f'part_{digest(base_ref)}')
        crop = work / FILES['crop']
        squared_crop(Image.open(picture), box).save(crop)
        part_ref = synthesize_part_ref(foundry.client, crop, part, options.seed + 11, work / FILES['part_ref'], subject=options.prompt or Path(picture).stem, on_log=log)
        log(f'took the {part} out of the picture at {box} and pictured it on its own')
        root = Path(options.out_dir or config.output_dir).expanduser()
        name = options.name or slug(options.prompt or Path(options.image).stem)
        body = replace(whole, prompt=None, image=str(base_ref), material_prompt=None)
        folder = asset_folder(root, name, body.request_key(), bool(options.name))
        base = foundry.generate(options=replace(body, name=folder.name, out_dir=str(root)), on_event=on_event)
        if (read_json(base.out_dir / MANIFEST) or {}).get('parts') and not options.force:
            return base
        whole_ref = base.out_dir / f'reference{Path(picture).suffix.lower() or ".png"}'
        saved = read_json(base.out_dir / MANIFEST)
        old_ref = base.out_dir / saved['reference'] if saved.get('reference') else None
        if old_ref and old_ref.is_file() and old_ref != whole_ref:
            old_ref.unlink()
        shutil.copyfile(picture, whole_ref)
        (base.out_dir / PARTS_FOLDER).mkdir(exist_ok=True)
        shutil.copyfile(base_ref, base.out_dir / PARTS_FOLDER / 'body_reference.png')
        saved.update(reference=whole_ref.name, prompt=options.prompt or saved.get('prompt'))
        (base.out_dir / MANIFEST).write_text(json.dumps(saved, indent=1))
        located = locate_part(config, base.out_dir, within(box, frame), work, log)
        return build_and_attach_part(config, foundry.client, base.out_dir, part_ref, located, seed=options.seed, log=log, session=foundry.session, prompt=part, views=options.views)
    finally:
        shutil.rmtree(work, ignore_errors=True)
