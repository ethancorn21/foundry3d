from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .comfy import ComfySession
from .config import Config, load_config
from .errors import FoundryError, QualityError
from .finish_mesh import LEGACY_VIEWS, FinishSettings, finish_mesh, finish_outputs, verdict_of, views_mode
from .graphs import NODE_SPANS, NODE_STAGES, SPANNED_STAGES, STAGE_KEYS, STAGES, ShapeSettings
from .image_to_3d import image_to_3d
from .inspect_glb import inspect_glb
from .previews import BUILD_FILE, BUILD_FOLDER, BUILD_KINDS, BUILD_STAGE, alpha_box
from .prompt_to_image import DEFAULT_NEGATIVE, ImageResult, prompt_to_image

MANIFEST = 'asset.json'
SLUG_WORDS = 6


@dataclass(frozen=True)
class GenerateOptions:
    prompt: str | None = None
    image: str | None = None
    name: str | None = None
    out_dir: str | None = None
    tris: int = 15000
    material: str = 'native'
    material_prompt: str | None = None
    plinth: str = 'none'
    plinth_height: float = 0.05
    plinth_color: str | None = None
    texture_res: int = 2048
    seed: int = 42
    negative_prompt: str = DEFAULT_NEGATIVE
    aspect: str = '1:1'
    guidance: float = 1.0
    raw_prompt: bool = False
    roughness_scale: float = 1.0
    metallic_scale: float = 1.0
    ao_strength: float = 0.5
    base: str = 'auto'
    level: bool = True
    align: bool = False
    yaw: float = 0.0
    size: float = 1.0
    protect: str = 'thin'
    protect_strength: float = 0.5
    voxels: int = 1536
    views: bool | str = True
    force: bool = False
    strict: bool = False
    part: str | None = None

    def finish_settings(self) -> FinishSettings:
        return FinishSettings(tris=self.tris, material=self.material, roughness_scale=self.roughness_scale, metallic_scale=self.metallic_scale, ao_strength=self.ao_strength, plinth=self.plinth, plinth_height=self.plinth_height, plinth_color=self.plinth_color, base=self.base, level=self.level, align=self.align, yaw=self.yaw, size=self.size, protect=self.protect, protect_strength=self.protect_strength, texture=self.texture_res, views=self.views, strict=self.strict).validated()

    def shape_settings(self) -> ShapeSettings:
        return ShapeSettings(seed=self.seed, voxels=self.voxels)

    def request_key(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k not in ('out_dir', 'name', 'force', 'strict')}
        if not self.material_prompt:
            body.pop('material_prompt')
        if not self.part:
            body.pop('part')
        if self.image:
            body['image'] = hashlib.sha1(Path(self.image).read_bytes()).hexdigest()
        body['views'] = LEGACY_VIEWS.get(views_mode(self.views), views_mode(self.views))
        return hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


OPTION_NAMES = tuple(item.name for item in fields(GenerateOptions))


@dataclass
class AssetResult:
    name: str
    out_dir: Path
    glb_path: Path
    preview_sheet: Path | None
    qa_report: dict
    textures: dict
    views: dict
    timings: dict
    reference_image: Path | None
    prompt: str | None
    settings: dict
    request_key: str
    cached: bool = False
    created: float = field(default_factory=time.time)
    build: list = field(default_factory=list)
    revision: float = 0.0

    @property
    def passed(self) -> bool:
        return bool(self.qa_report.get('passed'))

    @property
    def verdict(self) -> str:
        return verdict_of(self.qa_report)

    def usable(self, strict: bool) -> bool:
        return self.passed or self.verdict == 'warn' and not strict

    def to_dict(self) -> dict:
        return {
            'name': self.name, 'passed': self.passed, 'verdict': self.verdict, 'out_dir': str(self.out_dir), 'glb_path': str(self.glb_path),
            'preview_sheet': str(self.preview_sheet) if self.preview_sheet else None,
            'reference_image': str(self.reference_image) if self.reference_image else None,
            'textures': {k: str(v) for k, v in self.textures.items()}, 'views': {k: str(v) for k, v in self.views.items()},
            'qa_report': self.qa_report, 'timings': self.timings, 'prompt': self.prompt, 'settings': self.settings,
            'request_key': self.request_key, 'cached': self.cached, 'created': self.created,
            'build': [{**step, 'path': str(step['path'])} for step in self.build],
        }

    @classmethod
    def from_manifest(cls, folder: Path) -> 'AssetResult':
        saved = json.loads((Path(folder) / MANIFEST).read_text())
        here = Path(folder)
        local = lambda value: here / value if value else None
        return cls(
            name=saved['name'], out_dir=here, glb_path=here / saved['glb'], preview_sheet=local(saved.get('sheet')), qa_report=saved['qa_report'],
            textures={k: here / v for k, v in saved.get('textures', {}).items()}, views={k: here / v for k, v in saved.get('views', {}).items()},
            timings=saved.get('timings', {}), reference_image=local(saved.get('reference')), prompt=saved.get('prompt'), settings=saved.get('settings', {}),
            request_key=saved.get('request_key', ''), cached=True, created=saved.get('created', 0.0),
            build=[{**{k: v for k, v in step.items() if k != 'file'}, 'path': here / step['file']} for step in saved.get('build', []) if step.get('kind') in BUILD_KINDS and (here / str(step.get('file'))).is_file()],
            revision=float(saved.get('revision') or 0.0),
        )

    def write_manifest(self):
        relative = lambda path: str(Path(path).relative_to(self.out_dir)) if path else None
        saved = {
            'name': self.name, 'glb': relative(self.glb_path), 'sheet': relative(self.preview_sheet), 'reference': relative(self.reference_image),
            'textures': {k: relative(v) for k, v in self.textures.items()}, 'views': {k: relative(v) for k, v in self.views.items()},
            'qa_report': self.qa_report, 'timings': self.timings, 'prompt': self.prompt, 'settings': self.settings, 'request_key': self.request_key, 'created': self.created,
            'build': [{**{k: v for k, v in step.items() if k != 'path'}, 'file': relative(step['path'])} for step in self.build],
        }
        (self.out_dir / MANIFEST).write_text(json.dumps(saved, indent=1))


def slug(text: str) -> str:
    words = re.findall(r'[a-z0-9]+', text.lower())[:SLUG_WORDS]
    return '-'.join(words)[:48] or 'asset'


def described(options: GenerateOptions) -> str:
    if not options.material_prompt:
        return options.prompt
    if options.raw_prompt:
        return f'{options.prompt.strip()}, {options.material_prompt}'
    return f"{options.prompt.strip().rstrip('.')}, made of {options.material_prompt}"


def asset_folder(root: Path, name: str, key: str, fixed: bool) -> Path:
    for attempt in range(1, 1000):
        folder = root / (name if attempt == 1 else f'{name}-{attempt}')
        manifest = folder / MANIFEST
        if fixed or not folder.exists() or not manifest.is_file():
            return folder
        try:
            if json.loads(manifest.read_text()).get('request_key') == key:
                return folder
        except ValueError:
            return folder
    raise FoundryError(f'too many assets named {name} in {root}')


def discard_unfinished(folder: Path, fresh: bool, written: list) -> bool:
    folder = Path(folder)
    if not folder.is_dir() or (folder / MANIFEST).is_file():
        return False
    if fresh:
        shutil.rmtree(folder)
        return True
    for path in written:
        path = Path(path)
        if path.parent != folder:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        return False
    return True


class StageTracker:
    def __init__(self, on_event):
        self.on_event = on_event or (lambda event: None)
        self.current = None
        self.started = {}
        self.timings = {}
        self.reached = {}

    def emit(self, stage, status, detail=None, progress=None):
        self.on_event({'stage': stage, 'index': STAGE_KEYS.index(stage), 'status': status, 'detail': detail, 'progress': progress, 'seconds': self.timings.get(stage)})

    def enter(self, stage, detail=None):
        if stage == self.current:
            return
        if self.current and STAGE_KEYS.index(stage) < STAGE_KEYS.index(self.current):
            return
        self.leave()
        self.current = stage
        self.started[stage] = time.time()
        self.emit(stage, 'running', detail)

    def leave(self, status='done', detail=None):
        if self.current:
            self.timings[self.current] = round(self.timings.get(self.current, 0.0) + time.time() - self.started[self.current], 2)
            self.emit(self.current, status, detail)
            self.current = None

    def mark(self, stage, status, detail=None):
        self.leave()
        self.timings.setdefault(stage, 0.0)
        self.emit(stage, status, detail)

    def preview(self, step):
        stage = BUILD_STAGE[step['kind']]
        self.on_event({**step, 'path': str(step['path']), 'stage': stage, 'index': STAGE_KEYS.index(stage), 'status': 'preview', 'detail': step['kind'], 'progress': None, 'seconds': None})

    def node(self, node, progress):
        stage = NODE_STAGES.get(node)
        if not stage:
            return
        if progress is None:
            self.enter(stage, node)
        if stage != self.current:
            return
        span = NODE_SPANS.get(node)
        if span:
            self.advance(stage, node, span[0] + (span[1] - span[0]) * (progress or 0.0))
        elif progress is not None and stage not in SPANNED_STAGES:
            self.advance(stage, node, progress)

    def advance(self, stage, node, progress):
        reached = self.reached.get(stage, 0.0)
        progress = round(min(max(progress, reached), 1.0), 3)
        self.reached[stage] = progress
        self.emit(stage, 'running', node, progress)


class BuildRecord:
    def __init__(self, folder: Path, tracker: StageTracker):
        self.folder, self.tracker = Path(folder), tracker
        self.steps = {}

    def reset(self):
        shutil.rmtree(self.folder / BUILD_FOLDER, ignore_errors=True)

    def add(self, kind: str, source: Path):
        step = {'kind': kind, 'path': Path(source)}
        try:
            if BUILD_FILE[kind]:
                step['path'] = self.folder / BUILD_FOLDER / BUILD_FILE[kind]
                step['path'].parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, step['path'])
            if kind == 'cutout':
                step['box'] = alpha_box(step['path'])
        except (OSError, ValueError):
            return
        self.steps[kind] = step
        self.tracker.preview(step)

    def replay(self, steps: list):
        for step in steps:
            self.tracker.preview(step)

    def ordered(self) -> list:
        return [self.steps[kind] for kind in BUILD_KINDS if kind in self.steps]


class Foundry:
    def __init__(self, config: Config | None = None, on_log=None, session: ComfySession | None = None, **overrides):
        self.config = config.with_overrides(**overrides) if config else load_config(overrides)
        self.on_log = on_log or (lambda text: None)
        self.session = session or ComfySession(self.config, self.on_log)

    def client(self):
        return self.session.get(self.on_log)

    def close(self):
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def inspect(self, glb_path) -> dict:
        return inspect_glb(Path(glb_path))

    def doctor(self, deep: bool = False) -> dict:
        from .setup_models import doctor
        return doctor(self.config, deep=deep)

    def history(self, out_dir=None) -> list[AssetResult]:
        root = Path(out_dir or self.config.output_dir)
        found = []
        for manifest in root.glob(f'*/{MANIFEST}'):
            try:
                found.append(AssetResult.from_manifest(manifest.parent))
            except (ValueError, KeyError, OSError):
                continue
        return sorted(found, key=lambda asset: asset.created, reverse=True)

    def resolved(self, prompt, image, options: GenerateOptions | None, settings: dict) -> GenerateOptions:
        unknown = set(settings) - set(OPTION_NAMES)
        if unknown:
            raise TypeError(f"unknown option(s): {', '.join(sorted(unknown))}")
        options = options or GenerateOptions(prompt=prompt, image=str(image) if image else None, **settings)
        if bool(options.prompt) == bool(options.image):
            raise ValueError('give exactly one of a text prompt or an image path')
        options = replace(options, material_prompt=(options.material_prompt or '').strip() or None, part=(options.part or '').strip() or None)
        if options.image and options.material_prompt:
            raise ValueError('pick a material preset when starting from an image')
        options.finish_settings()
        options.shape_settings()
        if options.image and not Path(options.image).is_file():
            raise FoundryError(f'no picture at {options.image}')
        return options

    def reference(self, options: GenerateOptions) -> ImageResult:
        return prompt_to_image(self.client, self.config.cache_dir, described(options), options.negative_prompt, options.seed, options.aspect, options.guidance, options.raw_prompt, options.force)

    def generate_reference(self, prompt: str | None = None, image=None, on_event=None, options: GenerateOptions | None = None, **settings) -> ImageResult:
        options = self.resolved(prompt, image, options, settings)
        if not options.prompt:
            raise ValueError('a reference picture is drawn from a text prompt, not an image')
        tracker = StageTracker(on_event)
        tracker.enter('reference')
        try:
            picture = self.reference(options)
        except Exception as problem:
            tracker.leave('failed', str(problem))
            raise
        tracker.leave('cached' if picture.cached else 'done')
        return picture

    def generate(self, prompt: str | None = None, image=None, on_event=None, options: GenerateOptions | None = None, **settings) -> AssetResult:
        options = self.resolved(prompt, image, options, settings)
        if options.part:
            from .parts import generate_with_part
            return generate_with_part(self, options, on_event)
        finish = options.finish_settings()
        shape = options.shape_settings()
        key = options.request_key()
        root = Path(options.out_dir or self.config.output_dir).expanduser()
        name = options.name or slug(options.prompt or Path(options.image).stem)
        folder = asset_folder(root, name, key, bool(options.name))
        name = folder.name
        tracker = StageTracker(on_event)
        build = BuildRecord(folder, tracker)
        if not options.force and (folder / MANIFEST).is_file():
            try:
                saved = AssetResult.from_manifest(folder)
                if saved.request_key == key and saved.glb_path.is_file() and saved.usable(options.strict):
                    for stage in STAGE_KEYS:
                        tracker.mark(stage, 'cached')
                    build.replay(saved.build)
                    return saved
            except (ValueError, KeyError, OSError):
                pass
        fresh = not folder.exists()
        written = [folder / BUILD_FOLDER, *finish_outputs(folder, name)]
        folder.mkdir(parents=True, exist_ok=True)
        build.reset()
        try:
            if options.prompt:
                tracker.enter('reference')
                picture = self.reference(options)
                tracker.leave('cached' if picture.cached else 'done')
                source_image = picture.path
            else:
                tracker.mark('reference', 'skipped', 'image supplied')
                source_image = Path(options.image)
            reference = folder / f'reference{source_image.suffix.lower() or ".png"}'
            written.append(reference)
            shutil.copyfile(source_image, reference)
            build.add('reference', reference)
            tracker.enter('cutout')
            raw = image_to_3d(self.client, self.config.cache_dir, source_image, shape, options.force, tracker.node, build.add, self.on_log)
            if raw.cached:
                tracker.current = None
                for stage in STAGE_KEYS[1:7]:
                    tracker.mark(stage, 'cached')
            else:
                tracker.leave()
            if not self.config.comfy_url:
                self.session.close()
            tracker.enter('finish')
            with self.session.finishing():
                done = finish_mesh(self.config, raw.path, name, folder, finish, raw.digest, reference, self.on_log)
            tracker.leave()
            build.add('final', done.glb)
        except Exception as problem:
            tracker.leave('failed', str(problem))
            if not isinstance(problem, QualityError):
                discard_unfinished(folder, fresh, written)
            raise
        result = AssetResult(
            name=name, out_dir=folder, glb_path=done.glb, preview_sheet=done.sheet, qa_report=done.card, textures=done.textures, views=done.views,
            timings={**tracker.timings, 'total': round(sum(tracker.timings.values()), 2)}, reference_image=reference, prompt=options.prompt,
            settings={k: v for k, v in asdict(options).items() if k not in ('out_dir', 'force')}, request_key=key, build=build.ordered(),
        )
        result.write_manifest()
        return result


def stage_table() -> list[dict]:
    return [{'key': key, 'title': title, 'model': model} for key, title, model in STAGES]
