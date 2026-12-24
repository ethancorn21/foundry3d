from __future__ import annotations

import atexit
import base64
import hashlib
import hmac
import http.cookies
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import materials, parts, touchup
from ..comfy import ComfySession
from ..config import HOME_DIR, Config
from ..errors import FoundryError
from ..graphs import ASPECTS
from ..graphs import NODE_SPANS, NODE_STAGES, STAGE_KEYS
from ..finish_mesh import open_edges_of
from ..pipeline import MANIFEST, OPTION_NAMES, AssetResult, Foundry, stage_table
from ..previews import BUILD_LABEL, BUILD_STAGE, BUILD_STEPS
from ..remote import RemoteBridge, relay_request
from ..setup_models import doctor, local_gpus, pick_best_gpu

STATIC = Path(__file__).parent / 'static'
UPLOAD_LIMIT = 40 * 2 ** 20
UPLOAD_TYPES = {'.png', '.jpg', '.jpeg', '.webp'}
LOG_LINES = 200
HEARTBEAT = 15.0
FINISHED = ('done', 'failed', 'cancelled')
JOB_ACTIONS = ('approve', 'retry', 'cancel')
JOB_ROUTE = re.compile(rf"^/api/jobs/([A-Za-z0-9]+)/({'|'.join(JOB_ACTIONS)})$")
BRUSH_ROUTE = re.compile(r'^/api/assets/([A-Za-z0-9][A-Za-z0-9._-]*)/(touchup|part)$')
BRUSH_KINDS = ('touchup', 'part')
SHAPE_SHARE = {'cutout': 2, 'camera': 1, 'vision': 2, 'shape': 38, 'decode': 6, 'texture': 24}
SHAPE_CEILING = 0.9
TRUE_WORDS = ('1', 'true', 'yes', 'on')
WEB_OPTIONS = tuple(name for name in OPTION_NAMES if name not in ('prompt', 'image', 'out_dir', 'strict', 'part'))
SAFE_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
PAIR_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'
PAIR_LENGTH = 8
PAIR_LIFETIME = 600.0
PAIR_ATTEMPTS = 10
TOKEN_COOKIE = 'foundry3d_token'
TOKEN_FILE = 'server_token'
SETTINGS_ROUTE = '/api/settings/gpu'
mimetypes.add_type('model/gltf-binary', '.glb')
mimetypes.add_type('text/javascript', '.js')


class Conflict(Exception):
    pass


def truthy(value) -> bool:
    return value is True or str(value).strip().lower() in TRUE_WORDS


def server_log(text: str):
    print(f'foundry3d: {text}', file=sys.stderr, flush=True)


def build_table() -> list[dict]:
    return [{'kind': kind, 'stage': stage, 'index': STAGE_KEYS.index(stage), 'label': label} for kind, stage, _, label in BUILD_STEPS]


def build_step(step: dict, library: Path) -> dict | None:
    try:
        link = f"/files/{Path(step['path']).relative_to(library).as_posix()}"
    except ValueError:
        return None
    kind = step['kind']
    shown = {'kind': kind, 'stage': BUILD_STAGE[kind], 'index': STAGE_KEYS.index(BUILD_STAGE[kind]), 'label': BUILD_LABEL[kind], 'url': link}
    if step.get('box'):
        shown['box'] = step['box']
    return shown


def build_steps(asset: AssetResult) -> list[dict]:
    return [shown for shown in (build_step(step, asset.out_dir.parent) for step in asset.build) if shown]


def asset_summary(asset: AssetResult) -> dict:
    link = lambda path: f'/files/{asset.name}/{Path(path).relative_to(asset.out_dir).as_posix()}' if path else None
    qa = asset.qa_report
    return {
        'name': asset.name, 'created': asset.created, 'passed': asset.passed, 'verdict': asset.verdict, 'openEdges': open_edges_of(qa), 'foldedFaces': qa.get('foldedFaces'), 'prompt': asset.prompt,
        'triangles': qa.get('triangles'), 'solids': qa.get('solids'), 'nonManifoldEdges': qa.get('nonManifoldEdges'), 'insideOutSolids': qa.get('insideOutSolids'),
        'size': qa.get('size'), 'bounds': qa.get('bounds'), 'zMin': qa.get('zMin'), 'material': qa.get('material'), 'plinth': qa.get('plinth'), 'textureSize': qa.get('textureSize'),
        'problems': qa.get('problems', []), 'warnings': qa.get('warnings', []), 'vram': (qa.get('inspection') or {}).get('vramEstimateMB'), 'fileBytes': (qa.get('inspection') or {}).get('fileBytes'),
        'glb': link(asset.glb_path), 'sheet': link(asset.preview_sheet), 'reference': link(asset.reference_image),
        'views': {view: link(path) for view, path in asset.views.items()}, 'textures': {kind: link(path) for kind, path in asset.textures.items()},
        'timings': asset.timings, 'settings': asset.settings, 'build': build_steps(asset), 'revision': asset.revision,
    }


class Studio:
    def __init__(self, config: Config, foundry_factory=None):
        self.config = config
        self.library = Path(config.output_dir)
        self.foundry_factory = foundry_factory or self.make_foundry
        self.session = None
        self.jobs = {}
        self.order = []
        self.lock = threading.Condition()
        self.pending = queue.Queue()
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def shared_session(self) -> ComfySession:
        with self.lock:
            if self.session is None or self.session.config is not self.config:
                if self.session:
                    self.session.shutdown()
                self.session = ComfySession(self.config, server_log, keep_warm=self.config.comfy_idle > 0)
            return self.session

    def make_foundry(self, on_log) -> Foundry:
        return Foundry(self.config, on_log=on_log, session=self.shared_session())

    def shutdown(self):
        with self.lock:
            session, self.session = self.session, None
        if session:
            session.shutdown()

    def assets(self) -> list[dict]:
        found = []
        for manifest in self.library.glob(f'*/{MANIFEST}'):
            try:
                found.append(AssetResult.from_manifest(manifest.parent))
            except (ValueError, KeyError, OSError):
                continue
        return [asset_summary(asset) for asset in sorted(found, key=lambda asset: asset.created, reverse=True)]

    def asset(self, name: str) -> dict | None:
        if not SAFE_NAME.match(name) or not (self.library / name / MANIFEST).is_file():
            return None
        return asset_summary(AssetResult.from_manifest(self.library / name))

    def build(self, name: str) -> dict | None:
        found = self.asset(name)
        return {'name': found['name'], 'steps': found['build']} if found else None

    def save_upload(self, upload: dict) -> Path:
        suffix = Path(str(upload.get('name', 'picture.png'))).suffix.lower()
        if suffix not in UPLOAD_TYPES:
            raise ValueError('pictures must be PNG, JPEG or WebP')
        try:
            data = base64.b64decode(str(upload.get('data', '')).split(',')[-1], validate=True)
        except ValueError:
            raise ValueError('the picture did not arrive intact') from None
        if not data or len(data) > UPLOAD_LIMIT:
            raise ValueError('the picture is empty or larger than 40 MB')
        stem = re.sub(r'[^A-Za-z0-9_-]+', '-', Path(str(upload.get('name', 'picture'))).stem).strip('-')[:40] or 'picture'
        folder = Path(self.config.cache_dir) / 'uploads' / hashlib.sha1(data).hexdigest()[:12]
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f'{stem}{suffix}'
        target.write_bytes(data)
        return target

    def submit(self, body: dict) -> dict:
        prompt = str(body.get('prompt') or '').strip()
        upload = body.get('image')
        if bool(prompt) == bool(upload):
            raise ValueError('give a prompt or a picture, not both and not neither')
        options = {key: value for key, value in (body.get('options') or {}).items() if key in WEB_OPTIONS and value not in (None, '')}
        if options.get('material'):
            options['material'] = materials.resolve_material(str(options['material'])).name
        if 'material_prompt' in options:
            options['material_prompt'] = str(options['material_prompt']).strip()
            if not options['material_prompt']:
                options.pop('material_prompt')
        if upload and options.get('material_prompt'):
            raise ValueError('pick a material preset when starting from an image')
        review = not upload and truthy(body.get('approve_image', (body.get('options') or {}).get('approve_image')))
        request = {'prompt': prompt or None, 'image': str(self.save_upload(upload)) if upload else None, **options}
        job = {
            'id': uuid.uuid4().hex[:12], 'status': 'queued', 'created': time.time(), 'label': prompt or Path(request['image']).name,
            'stages': [{**stage, 'status': 'pending', 'seconds': None, 'progress': None} for stage in stage_table()], 'log': [], 'error': None, 'asset': None, 'request': request, 'previews': [], 'version': 0,
            'approve_image': review, 'approved': False, 'reviews': 0,
        }
        with self.lock:
            self.jobs[job['id']] = job
            self.order.append(job['id'])
        self.pending.put(job['id'])
        return self.public(job)

    def public(self, job: dict) -> dict:
        with self.lock:
            return {key: (list(value) if key == 'log' else [dict(entry) for entry in value] if key in ('stages', 'previews') else value) for key, value in job.items() if key != 'request'} | {'queue_position': self.position(job)}

    def position(self, job: dict) -> int:
        waiting = [ident for ident in self.order if self.jobs[ident]['status'] == 'queued']
        return waiting.index(job['id']) + 1 if job['id'] in waiting else 0

    def job(self, ident: str) -> dict | None:
        job = self.jobs.get(ident)
        return self.public(job) if job else None

    def changed(self, job: dict):
        job['version'] += 1
        self.lock.notify_all()

    def follow(self, ident: str, seen: int = -1, patience: float = HEARTBEAT) -> dict | None:
        job = self.jobs.get(ident)
        if not job:
            return None
        with self.lock:
            self.lock.wait_for(lambda: job['version'] != seen, patience)
        return self.public(job)

    def recent_jobs(self) -> list[dict]:
        return [self.public(self.jobs[ident]) for ident in self.order[-20:]][::-1]

    def work(self):
        while True:
            ident = self.pending.get()
            with self.lock:
                job = self.jobs.get(ident)
                if not job or job['status'] != 'queued':
                    continue
                job['status'], job['started'] = 'running', time.time()
                self.changed(job)
            self.run(job)

    def reference_path(self, job: dict) -> Path:
        return Path(self.config.cache_dir) / 'previews' / 'jobs' / f"{job['id']}.png"

    def reviewing(self, job: dict) -> bool:
        return bool(job.get('approve_image')) and not job.get('approved') and bool(job['request'].get('prompt'))

    def hold(self, job: dict, picture: Path):
        target = self.reference_path(job)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(picture, target)
        with self.lock:
            job['reviews'] += 1
            job['previews'].append({
                'kind': 'reference', 'stage': BUILD_STAGE['reference'], 'index': STAGE_KEYS.index(BUILD_STAGE['reference']), 'label': BUILD_LABEL['reference'],
                'url': f"/api/jobs/{job['id']}/reference?v={job['reviews']}", 'at': round(time.time() - job['started'], 1),
            })
            job['status'] = 'awaiting_approval'
            self.changed(job)

    def transition(self, ident: str, allowed: tuple, change) -> dict:
        with self.lock:
            job = self.jobs.get(ident)
            if not job:
                raise LookupError('no such job')
            if job['status'] not in allowed:
                raise Conflict(f"the job is {job['status'].replace('_', ' ')}")
            requeue = change(job)
            self.changed(job)
        if requeue:
            self.pending.put(ident)
        return self.public(job)

    def approve(self, ident: str) -> dict:
        def approved(job):
            job['approved'], job['status'] = True, 'queued'
            return True
        return self.transition(ident, ('awaiting_approval',), approved)

    def retry(self, ident: str) -> dict:
        def again(job):
            job['request']['seed'] = int(job['request'].get('seed', 42)) + 1
            redo = next(stage for stage in job['stages'] if stage['key'] == 'synthesize') if job.get('kind') in BRUSH_KINDS else job['stages'][0]
            redo.update(status='pending', progress=None, seconds=None)
            job['status'] = 'queued'
            return True
        return self.transition(ident, ('awaiting_approval',), again)

    def cancel(self, ident: str) -> dict:
        def cancelled(job):
            job['status'], job['finished'] = 'cancelled', time.time()
            return False
        found = self.transition(ident, ('awaiting_approval', 'queued'), cancelled)
        self.reference_path(found).unlink(missing_ok=True)
        self.discard_touchup(self.jobs[ident])
        return found

    def brushed(self, kind: str, name: str, body: dict) -> dict:
        found = self.asset(name)
        if not found:
            raise LookupError('no such asset')
        camera = touchup.camera_state(body.get('camera'))
        png = touchup.mask_png(body.get('mask'))
        touchup.checked_mask(png, camera)
        wish = body.get('prompt')
        if wish is not None and not isinstance(wish, str):
            raise ValueError('the change must be described in words')
        wish = (wish or '').strip()
        if len(wish) > touchup.PROMPT_LIMIT:
            raise ValueError(f'describe the change in at most {touchup.PROMPT_LIMIT} characters')
        seed = int(body.get('seed', 42))
        ident = uuid.uuid4().hex[:12]
        scratch = Path(self.config.cache_dir) / ('touchups' if kind == 'touchup' else 'part_jobs') / ident
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / touchup.FILES['mask']).write_bytes(png)
        job = {
            'id': ident, 'kind': kind, 'asset_name': found['name'], 'status': 'queued', 'created': time.time(), 'label': wish or ('Touch up' if kind == 'touchup' else 'Rebuild part'),
            'stages': touchup.stage_rows() if kind == 'touchup' else parts.stage_rows(), 'log': [], 'error': None, 'asset': None, 'previews': [], 'version': 0,
            'approve_image': True, 'approved': False, 'reviews': 0, 'touchup_preview': None, 'touchup_before': None,
            'request': {'camera': camera, 'prompt': wish, 'seed': seed, 'scratch': str(scratch), 'captured': False},
        }
        with self.lock:
            self.jobs[ident] = job
            self.order.append(ident)
        self.pending.put(ident)
        return self.public(job)

    def touchup(self, name: str, body: dict) -> dict:
        return self.brushed('touchup', name, body)

    def part(self, name: str, body: dict) -> dict:
        return self.brushed('part', name, body)

    def discard_touchup(self, job: dict):
        if job.get('kind') in BRUSH_KINDS:
            shutil.rmtree(job['request']['scratch'], ignore_errors=True)

    def touchup_before(self, ident: str) -> Path | None:
        job = self.jobs.get(ident)
        if not job or job.get('kind') not in BRUSH_KINDS or job['status'] != 'awaiting_approval':
            return None
        path = Path(job['request']['scratch']) / (touchup.FILES['before'] if job['kind'] == 'touchup' else parts.FILES['crop'])
        return path if path.is_file() else None

    def staged(self, job: dict, key: str, status: str, seconds: float | None = None):
        with self.lock:
            for stage in job['stages']:
                if stage['key'] == key:
                    stage['status'], stage['progress'] = status, None
                    if seconds is not None:
                        stage['seconds'] = round(seconds, 2)
            self.changed(job)

    def logger(self, job: dict):
        def on_log(text):
            with self.lock:
                job['log'] = (job['log'] + [text])[-LOG_LINES:]
                self.changed(job)
        return on_log

    def failed(self, job: dict, problem: Exception):
        print(f'foundry3d: job {job["id"]} failed: {problem}', file=sys.stderr, flush=True)
        self.reference_path(job).unlink(missing_ok=True)
        self.discard_touchup(job)
        with self.lock:
            job['status'], job['error'] = 'failed', str(problem) if isinstance(problem, (FoundryError, ValueError, TypeError)) else f'{type(problem).__name__}: {problem}'
            for stage in job['stages']:
                if stage['status'] == 'running':
                    stage['status'] = 'failed'
            job['finished'] = time.time()
            self.changed(job)

    def hold_touchup(self, job: dict, picture: Path):
        target = self.reference_path(job)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(picture, target)
        with self.lock:
            job['reviews'] += 1
            job['touchup_preview'] = f"/api/jobs/{job['id']}/reference?v={job['reviews']}"
            job['touchup_before'] = f"/api/jobs/{job['id']}/before?v={job['reviews']}"
            job['status'] = 'awaiting_approval'
            self.changed(job)

    def timed(self, job: dict, key: str, work):
        self.staged(job, key, 'running')
        started = time.time()
        made = work()
        self.staged(job, key, 'done', time.time() - started)
        return made

    def run_touchup(self, job: dict):
        request, log = job['request'], self.logger(job)
        folder, scratch = self.library / job['asset_name'], Path(request['scratch'])
        try:
            session = self.shared_session()
            if job['approved']:
                with session.finishing():
                    result = self.timed(job, 'apply', lambda: touchup.apply_touchup(self.config, folder, scratch, scratch / touchup.FILES['sharp'], on_log=log))
                summary = asset_summary(result)
                self.reference_path(job).unlink(missing_ok=True)
                self.discard_touchup(job)
                with self.lock:
                    job['status'], job['asset'], job['finished'] = 'done', summary, time.time()
                    self.changed(job)
                return
            if not request['captured']:
                with session.finishing():
                    self.timed(job, 'capture', lambda: touchup.capture_touchup(self.config, folder, request['camera'], (scratch / touchup.FILES['mask']).read_bytes(), scratch, on_log=log))
                request['captured'] = True
            self.timed(job, 'synthesize', lambda: touchup.synthesize_touchup(session, scratch, request['prompt'], touchup.asset_subject(folder), seed=int(request['seed']), on_log=log))
            self.hold_touchup(job, scratch / touchup.FILES['preview'])
        except Exception as problem:
            self.failed(job, problem)

    def shaping(self, job: dict):
        reached = {'share': 0.0}

        def on_node(node, progress):
            stage = NODE_STAGES.get(node)
            if stage not in SHAPE_SHARE:
                return
            keys = list(SHAPE_SHARE)
            before = sum(SHAPE_SHARE[key] for key in keys[:keys.index(stage)])
            low, high = NODE_SPANS.get(node, (0.0, 1.0))
            inside = low + (high - low) * (progress or 0.0)
            share = SHAPE_CEILING * (before + SHAPE_SHARE[stage] * inside) / sum(SHAPE_SHARE.values())
            if share <= reached['share']:
                return
            reached['share'] = share
            with self.lock:
                for row in job['stages']:
                    if row['key'] == 'build' and row['status'] == 'running':
                        row['progress'] = round(share, 3)
                self.changed(job)
        return on_node

    def run_part(self, job: dict):
        request, log = job['request'], self.logger(job)
        folder, scratch = self.library / job['asset_name'], Path(request['scratch'])
        try:
            session = self.shared_session()
            if job['approved']:
                self.staged(job, 'build', 'running')
                started = {'build': time.time()}

                def on_stage(key):
                    self.staged(job, 'build', 'done', time.time() - started['build'])
                    started[key] = time.time()
                    self.staged(job, key, 'running')

                try:
                    result = parts.build_and_attach_part(self.config, lambda: session.get(log), folder, scratch / parts.FILES['part_ref'], scratch / parts.FILES['anchor'],
                                                         seed=int(request['seed']), log=log, session=session, prompt=request['prompt'] or None, on_node=self.shaping(job), on_stage=on_stage)
                finally:
                    session.close()
                self.staged(job, 'attach', 'done', time.time() - started.get('attach', started['build']))
                summary = asset_summary(result)
                self.reference_path(job).unlink(missing_ok=True)
                self.discard_touchup(job)
                with self.lock:
                    job['status'], job['asset'], job['finished'] = 'done', summary, time.time()
                    self.changed(job)
                return
            if not request['captured']:
                with session.finishing():
                    self.timed(job, 'capture', lambda: parts.capture_part(self.config, folder, request['camera'], (scratch / touchup.FILES['mask']).read_bytes(), scratch, on_log=log))
                request['captured'] = True

            def pictured():
                try:
                    return parts.synthesize_part_ref(lambda: session.get(log), scratch / parts.FILES['crop'], request['prompt'] or None, int(request['seed']), scratch / parts.FILES['part_ref'], subject=touchup.asset_subject(folder), on_log=log)
                finally:
                    session.close()

            self.timed(job, 'synthesize', pictured)
            self.hold_touchup(job, scratch / parts.FILES['part_ref'])
        except Exception as problem:
            self.failed(job, problem)

    def pending_reference(self, ident: str) -> Path | None:
        job = self.jobs.get(ident)
        if not job or not job.get('reviews'):
            return None
        path = self.reference_path(job)
        return path if path.is_file() else None

    def run(self, job: dict):
        if job.get('kind') == 'touchup':
            return self.run_touchup(job)
        if job.get('kind') == 'part':
            return self.run_part(job)

        def on_event(event):
            with self.lock:
                if event['status'] == 'preview':
                    shown = build_step(event, self.library)
                    held = shown and shown['kind'] == 'reference' and any(entry['kind'] == 'reference' for entry in job['previews'])
                    if shown and not held:
                        job['previews'].append({**shown, 'at': round(time.time() - job['started'], 1)})
                else:
                    stage = job['stages'][event['index']]
                    stage['status'], stage['progress'] = event['status'], event.get('progress')
                    if event.get('seconds') is not None:
                        stage['seconds'] = event['seconds']
                self.changed(job)

        on_log = self.logger(job)
        foundry = None
        try:
            foundry = self.foundry_factory(on_log)
            if self.reviewing(job):
                picture = foundry.generate_reference(on_event=on_event, out_dir=str(self.library), **job['request'])
                return self.hold(job, picture.path)
            result = foundry.generate(on_event=on_event, out_dir=str(self.library), **job['request'])
            summary = asset_summary(result)
            self.reference_path(job).unlink(missing_ok=True)
            with self.lock:
                job['status'], job['asset'], job['finished'] = 'done', summary, time.time()
                self.changed(job)
        except Exception as problem:
            self.failed(job, problem)
        finally:
            if foundry:
                foundry.close()

    def presets(self) -> dict:
        return {
            'materials': materials.list_materials(), 'plinths': [{'name': name, 'summary': summary} for name, summary in materials.PLINTHS.items()],
            'textureSizes': list(materials.TEXTURE_SIZES), 'aspects': list(ASPECTS), 'stages': stage_table(), 'build': build_table(),
            'defaults': {'tris': 15000, 'material': 'native', 'plinth': 'none', 'texture_res': 2048, 'seed': 42, 'size': 1.0},
            'library': str(self.library),
        }


def default_token_path() -> Path:
    return HOME_DIR.expanduser() / TOKEN_FILE


def stored_token(path: Path) -> str:
    try:
        saved = path.read_text().strip()
        if saved:
            return saved
    except OSError:
        pass
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, 'w') as handle:
        handle.write(token + '\n')
    os.chmod(path, 0o600)
    return token


def plain_code(code: str) -> str:
    return re.sub(r'[\s-]+', '', str(code or '')).upper()


def shown_code(code: str) -> str:
    return f'{code[:4]}-{code[4:]}'


class PairingGate:
    def __init__(self, token: str | None = None, token_path: Path | None = None, lifetime: float = PAIR_LIFETIME, clock=time.monotonic):
        self.token = token or stored_token(Path(token_path or default_token_path()))
        self.lifetime, self.clock = lifetime, clock
        self.failures = 0
        self.lock = threading.Lock()
        self.secret, self.expires = None, 0.0
        self.renew()

    def renew(self) -> str:
        with self.lock:
            self.secret = ''.join(secrets.choice(PAIR_ALPHABET) for _ in range(PAIR_LENGTH))
            self.expires = self.clock() + self.lifetime
            return shown_code(self.secret)

    @property
    def code(self) -> str | None:
        return shown_code(self.secret) if self.secret else None

    def claim(self, code: str) -> str | None:
        offered = plain_code(code).encode()
        with self.lock:
            if not self.secret or self.failures >= PAIR_ATTEMPTS or self.clock() > self.expires:
                return None
            if hmac.compare_digest(offered, self.secret.encode()):
                self.secret = None
                return self.token
            self.failures += 1
            return None

    def authorized(self, headers) -> bool:
        expected = self.token.encode()
        bearer = str(headers.get('Authorization') or '')
        if bearer[:7].lower() == 'bearer ' and hmac.compare_digest(bearer[7:].strip().encode(), expected):
            return True
        try:
            jar = http.cookies.SimpleCookie(str(headers.get('Cookie') or ''))
        except http.cookies.CookieError:
            return False
        morsel = jar.get(TOKEN_COOKIE)
        return bool(morsel) and hmac.compare_digest(morsel.value.encode(), expected)


def gpu_label() -> str | None:
    best = pick_best_gpu(local_gpus())
    return f"{best['name']} ({best['total_gb']} GB)" if best else None


def lan_address() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(('8.8.8.8', 80))
        return probe.getsockname()[0]
    except OSError:
        return socket.gethostname()
    finally:
        probe.close()


def settings_port(value) -> int:
    if value in (None, ''):
        return 7860
    port = int(value)
    if not 0 < port < 65536:
        raise ValueError('the port must be between 1 and 65535')
    return port


def apply_settings(bridge: RemoteBridge, body: dict) -> dict:
    mode = str(body.get('mode') or '')
    if mode == 'local':
        return bridge.set_local(body.get('gpu'))
    if mode == 'remote':
        code = str(body.get('code') or '').strip() or None
        return bridge.connect_remote(str(body.get('target') or ''), code, settings_port(body.get('port')))
    raise ValueError('choose this machine or a remote one')


def job_action(route: str) -> tuple[str, str] | None:
    found = JOB_ROUTE.match(route)
    return (found.group(1), found.group(2)) if found else None


def handled_here(route: str) -> bool:
    return route == '/' or route.startswith('/static/') or route == SETTINGS_ROUTE


def make_handler(studio: Studio, gate: PairingGate | None = None, bridge: RemoteBridge | None = None):
    bridge = bridge or RemoteBridge(studio.config)

    class Handler(BaseHTTPRequestHandler):
        server_version = 'foundry3d'

        def log_message(self, pattern, *args):
            return

        def send_json(self, payload, status=200, cookie: str | None = None):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if cookie:
                self.send_header('Set-Cookie', f'{TOKEN_COOKIE}={cookie}; HttpOnly; SameSite=Lax; Path=/')
            self.end_headers()
            self.wfile.write(body)

        def refused(self) -> bool:
            if gate is None or gate.authorized(self.headers):
                return False
            self.send_json({'error': 'authentication required'}, 401)
            return True

        def read_body(self) -> dict:
            length = int(self.headers.get('Content-Length') or 0)
            if not 0 < length <= UPLOAD_LIMIT * 2:
                raise ValueError('the request is empty or too large')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('the request must be a JSON object')
            return body

        def pair(self):
            try:
                code = str(self.read_body().get('code') or '')
            except (ValueError, TypeError):
                code = ''
            token = gate.claim(code) if code else None
            if not token:
                return self.send_json({'error': 'invalid or expired pairing code'}, 403)
            return self.send_json({'token': token, 'hostname': socket.gethostname(), 'gpu': gpu_label()}, 200, cookie=token)

        def send_file(self, path: Path, root: Path, cache: str = 'no-cache'):
            try:
                resolved = path.resolve()
                resolved.relative_to(root.resolve())
            except (ValueError, OSError):
                return self.send_json({'error': 'not found'}, 404)
            if not resolved.is_file():
                return self.send_json({'error': 'not found'}, 404)
            size = resolved.stat().st_size
            self.send_response(200)
            self.send_header('Content-Type', mimetypes.guess_type(resolved.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(size))
            self.send_header('Cache-Control', cache)
            self.send_header('X-Content-Type-Options', 'nosniff')
            if self.path.endswith('download=1'):
                self.send_header('Content-Disposition', f'attachment; filename="{resolved.name}"')
            self.end_headers()
            if self.command != 'HEAD':
                with open(resolved, 'rb') as handle:
                    while True:
                        chunk = handle.read(1 << 16)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

        def send_events(self, ident: str):
            if not studio.job(ident):
                return self.send_json({'error': 'no such job'}, 404)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()
            seen = -1
            try:
                while True:
                    job = studio.follow(ident, seen)
                    fresh = job['version'] != seen
                    seen = job['version']
                    self.wfile.write(f'data: {json.dumps(job)}\n\n'.encode() if fresh else b': waiting\n\n')
                    self.wfile.flush()
                    if job['status'] in FINISHED:
                        return
            except OSError:
                return

        def do_HEAD(self):
            self.do_GET()

        def pair_browser(self) -> bool:
            if gate is None or self.command != 'GET':
                return False
            parsed = urllib.parse.urlparse(self.path)
            offered = urllib.parse.parse_qs(parsed.query).get('pair')
            if parsed.path != '/' or not offered:
                return False
            token = gate.claim(offered[0])
            if not token:
                self.send_json({'error': 'invalid or expired pairing code'}, 403)
                return True
            self.send_response(303)
            self.send_header('Location', '/')
            self.send_header('Set-Cookie', f'{TOKEN_COOKIE}={token}; HttpOnly; SameSite=Lax; Path=/')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return True

        def relayed(self, route: str) -> bool:
            link = bridge.upstream
            if not link or handled_here(route):
                return False
            relay_request(self, link[0], link[1], bridge.opener, bridge.target)
            return True

        def drain(self):
            length = int(self.headers.get('Content-Length') or 0)
            if 0 < length <= UPLOAD_LIMIT:
                self.rfile.read(length)

        def act(self, ident: str, verb: str):
            self.drain()
            try:
                return self.send_json(getattr(studio, verb)(ident))
            except LookupError as problem:
                return self.send_json({'error': str(problem)}, 404)
            except Conflict as problem:
                return self.send_json({'error': str(problem)}, 409)

        def touch_up(self, name: str, kind: str = 'touchup'):
            try:
                return self.send_json(studio.brushed(kind, name, self.read_body()), 202)
            except LookupError as problem:
                return self.send_json({'error': str(problem)}, 404)
            except (ValueError, TypeError) as problem:
                return self.send_json({'error': str(problem)}, 400)

        def settings(self):
            if self.command == 'GET' or self.command == 'HEAD':
                return self.send_json(bridge.status())
            try:
                return self.send_json(apply_settings(bridge, self.read_body()))
            except (FoundryError, ValueError, TypeError) as problem:
                return self.send_json({'error': str(problem)}, 400)

        def do_GET(self):
            if self.pair_browser() or self.refused():
                return
            route = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            if route == SETTINGS_ROUTE:
                return self.settings()
            if self.relayed(route):
                return
            if route == '/':
                return self.send_file(STATIC / 'index.html', STATIC)
            if route.startswith('/static/'):
                return self.send_file(STATIC / route[len('/static/'):], STATIC, 'max-age=3600' if '/vendor/' in route else 'no-cache')
            if route.startswith('/files/'):
                parts = route[len('/files/'):].split('/', 1)
                if len(parts) != 2 or not SAFE_NAME.match(parts[0]):
                    return self.send_json({'error': 'not found'}, 404)
                return self.send_file(studio.library / parts[0] / parts[1], studio.library / parts[0])
            if route == '/api/presets':
                return self.send_json(studio.presets())
            if route == '/api/assets':
                return self.send_json({'assets': studio.assets()})
            if route.startswith('/api/assets/') and route.endswith('/build'):
                found = studio.build(route[len('/api/assets/'):-len('/build')])
                return self.send_json(found, 200) if found else self.send_json({'error': 'no such asset'}, 404)
            if route.startswith('/api/assets/'):
                found = studio.asset(route[len('/api/assets/'):])
                return self.send_json(found, 200) if found else self.send_json({'error': 'no such asset'}, 404)
            if route == '/api/jobs':
                return self.send_json({'jobs': studio.recent_jobs()})
            if route.startswith('/api/jobs/') and route.endswith('/events'):
                return self.send_events(route[len('/api/jobs/'):-len('/events')])
            if route.startswith('/api/jobs/') and route.endswith('/before'):
                found = studio.touchup_before(route[len('/api/jobs/'):-len('/before')])
                return self.send_file(found, found.parent) if found else self.send_json({'error': 'no view is waiting for this job'}, 404)
            if route.startswith('/api/jobs/') and route.endswith('/reference'):
                found = studio.pending_reference(route[len('/api/jobs/'):-len('/reference')])
                return self.send_file(found, found.parent) if found else self.send_json({'error': 'no picture is waiting for this job'}, 404)
            if route.startswith('/api/jobs/'):
                found = studio.job(route[len('/api/jobs/'):])
                return self.send_json(found, 200) if found else self.send_json({'error': 'no such job'}, 404)
            if route == '/api/environment':
                return self.send_json(doctor(studio.config))
            return self.send_json({'error': 'not found'}, 404)

        def do_POST(self):
            route = urllib.parse.urlparse(self.path).path
            origin = self.headers.get('Origin')
            if origin and urllib.parse.urlparse(origin).netloc != self.headers.get('Host'):
                return self.send_json({'error': 'cross-site requests are refused'}, 403)
            if gate is not None and route == '/api/pair':
                return self.pair()
            if self.refused():
                return
            if route == SETTINGS_ROUTE:
                return self.settings()
            if self.relayed(route):
                return
            action = job_action(route)
            if action:
                return self.act(*action)
            touching = BRUSH_ROUTE.match(route)
            if touching:
                return self.touch_up(touching.group(1), touching.group(2))
            if route != '/api/jobs':
                return self.send_json({'error': 'not found'}, 404)
            try:
                return self.send_json(studio.submit(self.read_body()), 202)
            except (ValueError, TypeError) as problem:
                return self.send_json({'error': str(problem)}, 400)

    return Handler


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    bridge: RemoteBridge | None = None
    studio: Studio | None = None

    def server_close(self):
        try:
            if self.bridge is not None:
                self.bridge.close()
        finally:
            try:
                if self.studio is not None:
                    self.studio.shutdown()
            finally:
                super().server_close()


def make_server(config: Config, host: str = '127.0.0.1', port: int = 7860, foundry_factory=None, gate: PairingGate | None = None, bridge: RemoteBridge | None = None) -> tuple[ThreadingHTTPServer, Studio]:
    studio = Studio(config, foundry_factory)
    bridge = bridge or RemoteBridge(config)
    bridge.attach(studio)
    server = StudioServer((host, port), make_handler(studio, gate, bridge))
    server.bridge = bridge
    server.studio = studio
    return server, studio


def pairing_banner(host: str, port: int, gate: PairingGate) -> str:
    address = lan_address() if host in ('0.0.0.0', '', '::') else host
    url = f'http://{address}:{port}'
    minutes = int(gate.lifetime // 60)
    return '\n'.join((
        f'foundry3d  {url}',
        f'pair code  {gate.code}  (valid {minutes}m)',
        f'connect    foundry3d link {url} --code {gate.code}',
        f'browser    {url}/?pair={gate.code}',
    ))


def serve(config: Config, host: str = '127.0.0.1', port: int = 7860, pair: bool = False, token: str | None = None, bridge: RemoteBridge | None = None, banner: str | None = None) -> int:
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    gate = None
    if pair:
        gate = PairingGate(token=token)
        host = '0.0.0.0' if host == '127.0.0.1' else host
    try:
        server, studio = make_server(config, host, port, gate=gate, bridge=bridge)
    except BaseException:
        if bridge is not None:
            bridge.close()
        raise
    if gate:
        print(pairing_banner(host, server.server_address[1], gate), file=sys.stderr, flush=True)
    else:
        print(banner or f'foundry3d studio  http://{host}:{server.server_address[1]}', file=sys.stderr, flush=True)
    if not banner:
        print(f'asset library     {studio.library}', file=sys.stderr, flush=True)
    atexit.register(studio.shutdown)
    stop_on_signals()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def stop_on_signals():
    def stop(number, frame):
        raise KeyboardInterrupt
    for name in ('SIGTERM', 'SIGHUP'):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            if signal.getsignal(number) is not signal.SIG_IGN:
                signal.signal(number, stop)
        except (ValueError, OSError):
            continue
