from __future__ import annotations

import glob
import json
import os
import re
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
REMOTE_PORT = 7860
COMFY_CANDIDATES = (
    '~/.foundry3d/ComfyUI', '~/ComfyUI', '~/comfyui/ComfyUI', '~/comfyui', '~/comfy/ComfyUI', './ComfyUI',
    '/opt/*/comfyui/ComfyUI', '/opt/comfyui/ComfyUI', '/opt/ComfyUI', '/opt/*/ComfyUI', '/srv/comfyui/ComfyUI',
)
BLENDER_CANDIDATES = (
    '~/.foundry3d/blender*/blender',
    '~/blender*/blender',
    '/opt/blender*/blender',
    '/opt/*/blender*/blender',
    '/opt/*/*/blender*/blender',
    '/usr/local/blender*/blender',
    '/Applications/Blender.app/Contents/MacOS/Blender',
    'C:/Program Files/Blender Foundation/Blender*/blender.exe',
)
PYTHON_CANDIDATES = ('venv/bin/python', '.venv/bin/python', '../venv/bin/python', '../.venv/bin/python', 'venv/Scripts/python.exe', '../python_embeded/python.exe')
SETTINGS = (
    'comfyui_dir', 'comfyui_python', 'comfy_url', 'comfy_port', 'blender', 'models_dir', 'cache_dir', 'output_dir', 'remote_cmd',
    'gpu', 'remote_host', 'remote_port', 'remote_dir', 'remote_bin', 'remote_url', 'remote_token', 'comfy_idle',
)
COMFY_IDLE = 600
REMOTE_KEYS = ('remote_host', 'remote_port', 'remote_dir', 'remote_bin', 'remote_url', 'remote_token')
SECRET_KEYS = ('remote_token',)
TRIMMED_KEYS = ('gpu', 'remote_host', 'remote_dir', 'remote_bin', 'remote_token')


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
    gpu: str | None = None
    remote_host: str | None = None
    remote_port: int = REMOTE_PORT
    remote_dir: str | None = None
    remote_bin: str | None = None
    remote_url: str | None = None
    remote_token: str | None = field(default=None, repr=False)
    comfy_idle: int = COMFY_IDLE
    sources: dict = field(default_factory=dict, compare=False)

    @property
    def remote_comfy(self) -> bool:
        return bool(self.comfy_url)

    @property
    def linked(self) -> str | None:
        return 'ssh' if self.remote_host else 'url' if self.remote_url else None

    def describe(self) -> dict:
        report = {}
        for item in fields(self):
            if item.name == 'sources':
                continue
            value = getattr(self, item.name)
            if item.name in SECRET_KEYS and value:
                value = '***'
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
    if key in ('comfy_port', 'remote_port'):
        return int(value)
    if key == 'comfy_idle':
        return max(0, int(value))
    if key in ('comfy_url', 'remote_url'):
        return str(value).strip().rstrip('/')
    if key == 'remote_cmd':
        return tuple(shlex.split(value)) if isinstance(value, str) else tuple(value)
    if key in TRIMMED_KEYS:
        return str(value).strip() or None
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


def version_key(path: str) -> list:
    return [(0, int(part), '') if part.isdigit() else (1, 0, part) for part in re.split(r'(\d+)', str(path))]


def expand(pattern: str) -> list[str]:
    expanded = os.path.expanduser(pattern)
    if not glob.has_magic(expanded):
        return [expanded]
    return sorted(set(glob.glob(expanded)), key=version_key, reverse=True)


def detect_comfyui() -> Path | None:
    for pattern in COMFY_CANDIDATES:
        for candidate in expand(pattern):
            try:
                found = comfy_root(Path(candidate))
                if found:
                    return found.resolve()
            except OSError:
                continue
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
        matches = [match for match in expand(pattern) if os.path.isfile(match)]
        if matches:
            return Path(matches[0])
    return None


def default_config_path(env: dict | None = None) -> Path:
    env = os.environ if env is None else env
    named = env.get(f'{ENV_PREFIX}CONFIG')
    return Path(named).expanduser() if named else HOME_DIR.expanduser() / CONFIG_NAME


def toml_value(value) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(toml_value(item) for item in value) + ']'
    return json.dumps(str(value))


def toml_key(key: str) -> str:
    return key if re.fullmatch(r'[A-Za-z0-9_-]+', key) else json.dumps(key)


def toml_lines(table: dict) -> list[str]:
    return [f'{toml_key(key)} = {toml_value(value)}' for key, value in table.items() if value is not None and not isinstance(value, dict)]


def render_toml(settings: dict, others: dict | None = None) -> str:
    lines = ['[foundry3d]', *toml_lines(settings)]
    for name, table in (others or {}).items():
        lines += ['', f'[{toml_key(name)}]', *toml_lines(table)]
    return '\n'.join(lines) + '\n'


def split_config_table(table: dict) -> tuple[dict, dict]:
    nested = {key: value for key, value in table.items() if isinstance(value, dict)}
    if 'foundry3d' in nested:
        return dict(nested.pop('foundry3d')), nested
    return {key: value for key, value in table.items() if not isinstance(value, dict)}, nested


def write_config_file(updates: dict, path: Path | None = None, remove: tuple[str, ...] = ()) -> Path:
    path = Path(path or default_config_path()).expanduser()
    table = {}
    if path.is_file():
        with open(path, 'rb') as handle:
            table = tomllib.load(handle)
    settings, others = split_config_table(table)
    for key in remove:
        settings.pop(key, None)
    for key, value in updates.items():
        if value is not None:
            settings[key] = str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value
    path.parent.mkdir(parents=True, exist_ok=True)
    secret = any(settings.get(key) for key in SECRET_KEYS)
    staging = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if secret else 0o644)
    with os.fdopen(descriptor, 'w') as handle:
        handle.write(render_toml(settings, others))
    if secret:
        os.chmod(staging, 0o600)
    os.replace(staging, path)
    return path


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
    values = {key: value for key, value in values.items() if value is not None}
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
