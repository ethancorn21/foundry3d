from pathlib import Path

from foundry3d.config import Config, load_config


def make_comfy(root):
    (root / 'comfy').mkdir(parents=True)
    (root / 'main.py').write_text('')
    return root


def test_defaults_live_under_home_folder(tmp_path):
    config = load_config(env={}, start=tmp_path, detect=False)
    assert config.cache_dir == Path('~/.foundry3d/cache').expanduser()
    assert config.output_dir == Path('~/.foundry3d/assets').expanduser()
    assert config.comfy_url is None and config.remote_cmd == ()


def test_environment_variables_are_read(tmp_path):
    comfy = make_comfy(tmp_path / 'ComfyUI')
    env = {'FOUNDRY3D_COMFYUI_DIR': str(comfy), 'FOUNDRY3D_BLENDER': str(tmp_path / 'blender'), 'FOUNDRY3D_CACHE_DIR': str(tmp_path / 'c'), 'FOUNDRY3D_COMFY_PORT': '9001'}
    config = load_config(env=env, start=tmp_path, detect=False)
    assert config.comfyui_dir == comfy
    assert config.models_dir == comfy / 'models'
    assert config.comfy_port == 9001
    assert config.sources['comfyui_dir'] == 'env:FOUNDRY3D_COMFYUI_DIR'
    assert config.sources['models_dir'] == 'derived from comfyui_dir'


def test_parent_folder_of_a_checkout_is_accepted(tmp_path):
    make_comfy(tmp_path / 'stack' / 'ComfyUI')
    config = load_config(env={'FOUNDRY3D_COMFYUI_DIR': str(tmp_path / 'stack')}, start=tmp_path, detect=False)
    assert config.comfyui_dir == tmp_path / 'stack' / 'ComfyUI'


def test_python_beside_the_checkout_is_found(tmp_path):
    comfy = make_comfy(tmp_path / 'stack' / 'ComfyUI')
    python = tmp_path / 'stack' / 'venv' / 'bin' / 'python'
    python.parent.mkdir(parents=True)
    python.write_text('')
    config = load_config(env={'FOUNDRY3D_COMFYUI_DIR': str(comfy)}, start=tmp_path)
    assert config.comfyui_python == python


def test_precedence_is_argument_then_environment_then_file(tmp_path):
    (tmp_path / 'foundry3d.toml').write_text('[foundry3d]\ncomfy_url = "http://file:1"\ncache_dir = "/from/file"\nmodels_dir = "/models/file"\n')
    env = {'FOUNDRY3D_COMFY_URL': 'http://env:2/', 'FOUNDRY3D_CACHE_DIR': '/from/env'}
    config = load_config({'comfy_url': 'http://arg:3'}, env=env, start=tmp_path, detect=False)
    assert config.comfy_url == 'http://arg:3'
    assert config.cache_dir == Path('/from/env')
    assert config.models_dir == Path('/models/file')
    assert config.sources['models_dir'].startswith('file:')
    assert config.remote_comfy


def test_config_file_named_by_environment(tmp_path):
    named = tmp_path / 'elsewhere.toml'
    named.write_text('remote_cmd = "ssh gpu-box"\n')
    config = load_config(env={'FOUNDRY3D_CONFIG': str(named)}, start=tmp_path, detect=False)
    assert config.remote_cmd == ('ssh', 'gpu-box')


def test_relative_paths_become_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(env={'FOUNDRY3D_CACHE_DIR': 'work/cache'}, start=tmp_path, detect=False)
    assert config.cache_dir == tmp_path / 'work' / 'cache'


PERSONAL = ('/opt/llm', 'aibox', '10.0.10.', '/home/ethan', '/home/claude')


def test_no_machine_specific_paths_in_the_package():
    package = Path(__file__).parent.parent / 'src' / 'foundry3d'
    shipped = [path for path in package.rglob('*') if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc']
    assert any(path.name == 'index.html' for path in shipped) and any(path.suffix == '.py' for path in shipped)
    for path in shipped:
        text = path.read_bytes().decode('utf-8', errors='replace')
        for marker in PERSONAL:
            assert marker not in text, (path, marker)


def test_overrides_return_a_new_config():
    base = Config(sources={})
    changed = base.with_overrides(comfy_url='http://x:1/', blender=None)
    assert changed.comfy_url == 'http://x:1' and base.comfy_url is None
    assert changed.describe()['comfy_url'] == {'value': 'http://x:1', 'source': 'argument'}
