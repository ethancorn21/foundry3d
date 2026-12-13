from __future__ import annotations

import glob
import os
import shlex
import shutil
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ENV_PREFIX = 'FOUNDRY3D_'
CONFIG_NAME = 'foundry3d.toml'
HOME_DIR = Path('~/.foundry3d')
DEFAULT_PORT = 8198
COMFY_CANDIDATES = ('~/.foundry3d/ComfyUI', '~/ComfyUI', '~/comfyui/ComfyUI', '~/comfyui', '~/comfy/ComfyUI', './ComfyUI')
BLENDER_CANDIDATES = (
    '~/.foundry3d/blender*/blender',
    '~/blender*/blender',
    '/opt/blender*/blender',
    '/Applications/Blender.app/Contents/MacOS/Blender',
    'C:/Program Files/Blender Foundation/Blender*/blender.exe',
)
PYTHON_CANDIDATES = ('venv/bin/python', '.venv/bin/python', '../venv/bin/python', '../.venv/bin/python', 'venv/Scripts/python.exe', '../python_embeded/python.exe')
SETTINGS = ('comfyui_dir', 'comfyui_python', 'comfy_url', 'comfy_port', 'blender', 'models_dir', 'cache_dir', 'output_dir', 'remote_cmd')


@dataclass(frozen=True)
class Config:
    comfyui_dir: Path | None = None
    comfyui_python: Path | None = None
    comfy_url: str | None = None
    comfy_port: int = DEFAULT_PORT
    blender: Path | None = None
    models_dir: Path | None = None
    cache_dir: Path = field(default_factory=lambda: HOME_DIR.expanduser() / 'cache')
    output_dir: Path = field(default_factory=lambda: HOME_DIR.expanduser() / 'assets')
    remote_cmd: tuple[str, ...] = ()
    sources: dict = field(default_factory=dict, compare=False)

    @property
    def remote_comfy(self) -> bool:
        return bool(self.comfy_url)

    def describe(self) -> dict:
        report = {}
        for item in fields(self):
            if item.name == 'sources':
                continue
            value = getattr(self, item.name)
            report[item.name] = {
                'value': ' '.join(value) if isinstance(value, tuple) else None if value is None else str(value),
                'source': self.sources.get(item.name, 'default'),
            }
        return report

    def with_overrides(self, **overrides) -> 'Config':
        given = {key: value for key, value in overrides.items() if value is not None}
        if not given:
            return self
        sources = {**self.sources, **{key: 'argument' for key in given}}
        return replace(self, **{key: _coerce(key, value) for key, value in given.items()}, sources=sources)


def _coerce(key, value):
    if key in ('comfyui_dir', 'comfyui_python', 'blender', 'models_dir', 'cache_dir', 'output_dir'):
        return Path(os.path.abspath(Path(value).expanduser()))
    if key == 'comfy_port':
        return int(value)
    if key == 'comfy_url':
        return str(value).rstrip('/')
    if key == 'remote_cmd':
        return tuple(shlex.split(value)) if isinstance(value, str) else tuple(value)
    return value


def find_config_file(start: Path | None = None, env: dict | None = None) -> Path | None:
    env = os.environ if env is None else env
    named = env.get(f'{ENV_PREFIX}CONFIG')
    if named:
        return Path(named).expanduser()
    for candidate in (Path(start or Path.cwd()) / CONFIG_NAME, HOME_DIR.expanduser() / CONFIG_NAME):
        if candidate.is_file():
            return candidate
    return None


def read_config_file(path: Path | None) -> dict:
    if not path or not Path(path).is_file():
        return {}
    with open(path, 'rb') as handle:
        table = tomllib.load(handle)
    return {key: value for key, value in table.get('foundry3d', table).items() if key in SETTINGS}


def comfy_root(folder: Path) -> Path | None:
    for candidate in (folder, folder / 'ComfyUI'):
        if (candidate / 'main.py').is_file() and (candidate / 'comfy').is_dir():
            return candidate
    return None


def detect_comfyui() -> Path | None:
    for candidate in COMFY_CANDIDATES:
        found = comfy_root(Path(candidate).expanduser())
        if found:
            return found.resolve()
    return None


def detect_python(comfyui_dir: Path | None) -> Path | None:
    if not comfyui_dir:
        return None
    for candidate in PYTHON_CANDIDATES:
        path = (comfyui_dir / candidate)
        if path.is_file():
            return Path(os.path.normpath(path))
    return Path(sys.executable)


def detect_blender() -> Path | None:
    on_path = shutil.which('blender')
    if on_path:
        return Path(on_path)
    for pattern in BLENDER_CANDIDATES:
        matches = sorted(glob.glob(os.path.expanduser(pattern)))
        if matches:
            return Path(matches[-1])
    return None


def load_config(overrides: dict | None = None, env: dict | None = None, start: Path | None = None, detect: bool = True) -> Config:
    env = os.environ if env is None else env
    file_path = find_config_file(start, env)
    values, sources = {}, {}
    for key, value in read_config_file(file_path).items():
        values[key], sources[key] = _coerce(key, value), f'file:{file_path}'
    for key in SETTINGS:
        value = env.get(f'{ENV_PREFIX}{key.upper()}')
        if value:
            values[key], sources[key] = _coerce(key, value), f'env:{ENV_PREFIX}{key.upper()}'
    for key, value in (overrides or {}).items():
        if value is not None and key in SETTINGS:
            values[key], sources[key] = _coerce(key, value), 'argument'
    if values.get('comfyui_dir'):
        values['comfyui_dir'] = comfy_root(values['comfyui_dir']) or values['comfyui_dir']
    if detect:
        if not values.get('comfyui_dir') and not values.get('comfy_url'):
            found = detect_comfyui()
            if found:
                values['comfyui_dir'], sources['comfyui_dir'] = found, 'detected'
        if not values.get('comfyui_python') and values.get('comfyui_dir'):
            values['comfyui_python'], sources['comfyui_python'] = detect_python(values['comfyui_dir']), 'detected'
        if not values.get('blender'):
            found = detect_blender()
            if found:
                values['blender'], sources['blender'] = found, 'detected'
    if not values.get('models_dir') and values.get('comfyui_dir'):
        values['models_dir'], sources['models_dir'] = values['comfyui_dir'] / 'models', 'derived from comfyui_dir'
    return Config(**values, sources=sources)
