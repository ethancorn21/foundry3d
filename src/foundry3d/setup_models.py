from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .comfy import ComfyClient, ManagedComfy
from .config import Config
from .errors import ComfyError, ConfigError, FoundryError
from .finish_mesh import MINIMUM_BLENDER, blender_version
from .graphs import CHECKPOINTS, Checkpoint, cutout_graph, image_to_3d_graph, required_nodes, text_to_image_graph, validate_graph

CHUNK = 1 << 20
TESTED_VRAM_GB, LEAST_VRAM_GB = 24, 16
GPU_TIERS_GB = (23.0, 15.0)
PACKAGES = ('numpy', 'PIL', 'scipy')


def present(checkpoint: Checkpoint, models_dir: Path) -> str:
    path = Path(models_dir) / checkpoint.folder / checkpoint.filename
    if not path.is_file():
        return 'missing'
    return 'present' if path.stat().st_size == checkpoint.size else 'incomplete'


def download(checkpoint: Checkpoint, models_dir: Path, progress=None, opener=urllib.request.urlopen) -> Path:
    target = Path(models_dir) / checkpoint.folder / checkpoint.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    have = partial.stat().st_size if partial.is_file() else 0
    if target.is_file() and target.stat().st_size != checkpoint.size:
        target.unlink()
    headers = {'User-Agent': 'foundry3d'}
    token = os.environ.get('HF_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    if 0 < have < checkpoint.size:
        headers['Range'] = f'bytes={have}-'
    elif have:
        partial.unlink()
        have = 0
    request = urllib.request.Request(checkpoint.url, headers=headers)
    with opener(request, timeout=60) as response:
        if have and getattr(response, 'status', 200) != 206:
            have = 0
        with open(partial, 'ab' if have else 'wb') as handle:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                have += len(chunk)
                if progress:
                    progress(checkpoint, have)
    if have != checkpoint.size:
        raise FoundryError(f'{checkpoint.filename} stopped at {have} of {checkpoint.size} bytes; run setup again to resume')
    partial.replace(target)
    return target


def setup(config: Config, only: list[str] | None = None, dry_run: bool = False, progress=None, log=None, opener=urllib.request.urlopen) -> dict:
    log = log or (lambda text: None)
    if not config.models_dir:
        raise ConfigError('no models directory is known. Set FOUNDRY3D_MODELS_DIR (ComfyUI\'s models folder) or FOUNDRY3D_COMFYUI_DIR.')
    wanted = [c for c in CHECKPOINTS if not only or c.key in only or c.filename in only]
    plan = []
    for checkpoint in wanted:
        state = present(checkpoint, config.models_dir)
        entry = {'key': checkpoint.key, 'role': checkpoint.role, 'file': checkpoint.relative, 'repo': checkpoint.repo, 'license': checkpoint.license, 'bytes': checkpoint.size, 'url': checkpoint.url, 'state': state}
        if state == 'present':
            entry['action'] = 'kept'
        elif dry_run:
            entry['action'] = 'would download'
        else:
            log(f'downloading {checkpoint.relative} ({checkpoint.size / 1e9:.2f} GB) from {checkpoint.repo}')
            download(checkpoint, config.models_dir, progress, opener)
            entry['action'], entry['state'] = 'downloaded', 'present'
        plan.append(entry)
    pending = sum(e['bytes'] for e in plan if e['action'] == 'would download')
    free = shutil.disk_usage(config.models_dir if Path(config.models_dir).exists() else Path(config.models_dir).anchor or '/').free if dry_run else None
    return {'models_dir': str(config.models_dir), 'dry_run': dry_run, 'checkpoints': plan, 'total_bytes': sum(c.size for c in wanted), 'pending_bytes': pending, 'free_bytes': free}


def check(name: str, status: str, detail: str, fix: str | None = None) -> dict:
    return {'name': name, 'status': status, 'detail': detail, 'fix': fix}


def python_check() -> dict:
    versions, missing = [], []
    for package in PACKAGES:
        try:
            versions.append(f"{package} {getattr(importlib.import_module(package), '__version__', '?')}")
        except ImportError:
            missing.append(package)
    if missing:
        return check('python packages', 'fail', f"missing {', '.join(missing)}", 'pip install foundry3d')
    return check('python packages', 'ok', ', '.join(versions))


def local_gpus() -> list[dict] | None:
    if not shutil.which('nvidia-smi'):
        return None
    try:
        run = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_gpus(run.stdout)


def parse_gpus(listing: str) -> list[dict]:
    cards = []
    for line in listing.strip().splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) == 4 and parts[0].isdigit() and parts[2].isdigit():
            cards.append({'index': int(parts[0]), 'name': parts[1], 'total_gb': round(int(parts[2]) / 1024, 1), 'free_gb': round(int(parts[3]) / 1024, 1) if parts[3].isdigit() else None})
    return cards


def pick_best_gpu(cards: list[dict] | None) -> dict | None:
    if not cards:
        return None
    eligible = next((chosen for floor in GPU_TIERS_GB if (chosen := [card for card in cards if (card.get('total_gb') or 0) >= floor])), list(cards))

    def rank(item):
        position, card = item
        total = card.get('total_gb') or 0
        free = card.get('free_gb')
        return (total if free is None else free, total, -card.get('index', position))
    return max(enumerate(eligible), key=rank)[1]


def gpu_check(cards: list[dict] | None, where: str) -> dict:
    if cards is None:
        return check('gpu', 'warn', f'no NVIDIA GPU was found {where}', 'The pipeline needs a CUDA GPU; point --comfy-url at a machine that has one.')
    if not cards:
        return check('gpu', 'fail', f'no GPU reported {where}')
    best = max(cards, key=lambda card: card['total_gb'])
    listing = '; '.join(f"{c['name']} {c['total_gb']} GB" for c in cards)
    if best['total_gb'] >= TESTED_VRAM_GB * 0.97:
        return check('gpu', 'ok', listing)
    if best['total_gb'] >= LEAST_VRAM_GB * 0.97:
        return check('gpu', 'warn', f'{listing}. The full 1536³ pipeline is tested on {TESTED_VRAM_GB} GB cards.', 'If a run stops for lack of memory, pass --voxels 1024.')
    return check('gpu', 'fail', f'{listing}. Less than {LEAST_VRAM_GB} GB of VRAM.', 'Use a larger card or a remote ComfyUI through --comfy-url.')


def remote_checks(config: Config) -> list[dict]:
    client = ComfyClient(config.comfy_url)
    try:
        stats = client.system_stats()
    except (OSError, ValueError) as problem:
        return [check('comfyui', 'fail', f'no ComfyUI server answered at {config.comfy_url}: {problem}', 'Start ComfyUI there with --listen, or correct --comfy-url.')]
    found = [check('comfyui', 'ok', f"remote server {config.comfy_url}, ComfyUI {stats.get('system', {}).get('comfyui_version', 'unknown version')}")]
    cards = [{'name': d.get('name', 'gpu'), 'total_gb': round(d.get('vram_total', 0) / 2 ** 30, 1), 'free_gb': round(d.get('vram_free', 0) / 2 ** 30, 1)} for d in stats.get('devices', []) if d.get('type') != 'cpu']
    found.append(gpu_check(cards, 'on the remote server'))
    found += node_checks(client.object_info())
    missing = []
    for checkpoint in CHECKPOINTS:
        try:
            listed = client.request(f'/models/{checkpoint.folder}', timeout=30)
        except (OSError, ValueError):
            listed = []
        if checkpoint.filename not in listed:
            missing.append(checkpoint.relative)
    found.append(check('checkpoints', 'fail', f"the server lacks {', '.join(missing)}", 'Run `foundry3d setup` on the server with FOUNDRY3D_MODELS_DIR set to its ComfyUI models folder.') if missing else check('checkpoints', 'ok', f'all {len(CHECKPOINTS)} checkpoints are on the server'))
    return found


def node_checks(object_info: dict) -> list[dict]:
    problems = []
    for graph in (text_to_image_graph('', '', 0, 1024, 1024, 'x'), cutout_graph('x', 'x'), image_to_3d_graph('x', 'y', 'z')):
        problems += validate_graph(graph, object_info)
    if problems:
        return [check('comfyui nodes', 'fail', '; '.join(problems[:8]) + (f' and {len(problems) - 8} more' if len(problems) > 8 else ''), 'Update ComfyUI: the Pixal3D, TRELLIS.2, MoGe and background-removal nodes are built in from v0.43.')]
    return [check('comfyui nodes', 'ok', f'all {len(required_nodes())} node classes accept the pipeline graphs')]


def static_nodes(comfyui_dir: Path) -> list[str]:
    source = ''
    for path in [comfyui_dir / 'nodes.py', *sorted((comfyui_dir / 'comfy_extras').glob('*.py')), *sorted((comfyui_dir / 'comfy_api_nodes').glob('*.py'))]:
        try:
            source += path.read_text(errors='replace')
        except OSError:
            continue
    return [name for name in required_nodes() if not re.search(rf'["\']{re.escape(name)}["\']', source)]


def comfy_version(comfyui_dir: Path) -> str:
    try:
        found = re.search(r'__version__\s*=\s*["\']([^"\']+)', (comfyui_dir / 'comfyui_version.py').read_text())
        return found.group(1) if found else 'unknown version'
    except OSError:
        return 'unknown version'


def local_checks(config: Config, deep: bool) -> list[dict]:
    found = []
    if not config.comfyui_dir or not (config.comfyui_dir / 'main.py').is_file():
        return [check('comfyui', 'fail', 'no ComfyUI checkout was found', 'Clone ComfyUI and set FOUNDRY3D_COMFYUI_DIR, or pass --comfy-url for a running server.'), gpu_check(local_gpus(), 'on this machine')]
    python_ok = config.comfyui_python and Path(config.comfyui_python).is_file()
    found.append(check('comfyui', 'ok' if python_ok else 'fail', f'{config.comfyui_dir} (ComfyUI {comfy_version(config.comfyui_dir)}), python {config.comfyui_python}', None if python_ok else 'Set FOUNDRY3D_COMFYUI_PYTHON to the interpreter that runs ComfyUI.'))
    found.append(gpu_check(local_gpus(), 'on this machine'))
    if deep and python_ok:
        managed = ManagedComfy(config, config.cache_dir / 'comfy')
        try:
            found += node_checks(managed.start().object_info())
        except (ComfyError, OSError) as problem:
            found.append(check('comfyui nodes', 'fail', f'ComfyUI did not start: {problem}'))
        finally:
            managed.stop()
    else:
        absent = static_nodes(config.comfyui_dir)
        found.append(check('comfyui nodes', 'fail', f"this ComfyUI has no {', '.join(absent)}", 'Update ComfyUI to v0.43 or newer.') if absent else check('comfyui nodes', 'ok', f'all {len(required_nodes())} node classes are in this checkout (run with --deep to validate every input)'))
    states = {c.relative: present(c, config.models_dir) for c in CHECKPOINTS} if config.models_dir else {}
    bad = [f'{name} ({state})' for name, state in states.items() if state != 'present']
    found.append(check('checkpoints', 'fail', f"{len(bad)} of {len(CHECKPOINTS)} not ready in {config.models_dir}: {', '.join(bad)}", 'Run `foundry3d setup`.') if bad or not states else check('checkpoints', 'ok', f'all {len(CHECKPOINTS)} checkpoints in {config.models_dir} ({sum(c.size for c in CHECKPOINTS) / 1e9:.1f} GB)'))
    return found


def blender_check(config: Config) -> dict:
    fix = 'Install Blender 4.2 or newer from blender.org and set FOUNDRY3D_BLENDER to its executable.'
    if not config.blender or not Path(config.blender).is_file():
        return check('blender', 'fail', 'Blender was not found', fix)
    version = blender_version(config.blender)
    if not version:
        return check('blender', 'fail', f'{config.blender} did not report a version', fix)
    text = '.'.join(str(part) for part in version)
    if version[:2] < MINIMUM_BLENDER:
        return check('blender', 'fail', f'{config.blender} is Blender {text}; 4.2 or newer is needed', fix)
    return check('blender', 'ok', f'{config.blender} (Blender {text})')


def doctor(config: Config, deep: bool = False) -> dict:
    started = time.time()
    checks = [python_check()]
    checks += remote_checks(config) if config.comfy_url else local_checks(config, deep)
    checks.append(blender_check(config))
    return {'ok': all(c['status'] != 'fail' for c in checks), 'checks': checks, 'config': config.describe(), 'seconds': round(time.time() - started, 2)}
