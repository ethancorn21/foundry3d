import http.client
import json
import os
import stat
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

import foundry3d.comfy
import foundry3d.config
import foundry3d.setup_models
from foundry3d import remote
from foundry3d.cli import main
from foundry3d.comfy import ManagedComfy
from foundry3d.config import Config, detect_blender, detect_comfyui, load_config, write_config_file
from foundry3d.errors import FoundryError
from foundry3d.setup_models import parse_gpus, pick_best_gpu
from foundry3d.web.server import PairingGate, make_server

TOKEN = 'test-token-0123456789'
CARDS = [
    {'index': 0, 'name': 'RTX 3090', 'total_gb': 24.0, 'free_gb': 2.5},
    {'index': 1, 'name': 'RTX 3090', 'total_gb': 24.0, 'free_gb': 23.1},
    {'index': 2, 'name': 'RTX 4060 Ti', 'total_gb': 16.0, 'free_gb': 15.8},
]


def done(code=0, out='', err=''):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


def probe_report(**changes):
    report = {
        'hostname': 'gpu-box-host', 'python': '/usr/bin/python3', 'gpus': CARDS,
        'comfyui_dir': '/srv/stack/ComfyUI', 'comfyui_python': '/srv/stack/venv/bin/python', 'blender': '/srv/blender-4.2/blender',
        'foundry3d_bin': '/srv/stack/venv/bin/foundry3d', 'foundry3d_python': '/srv/stack/venv/bin/python', 'foundry3d_version': 'foundry3d 0.1.0',
        'foundry3d_package': '/srv/foundry3d/src/foundry3d', 'editable': True, 'foundry3d_root': '/srv/foundry3d',
        'assets_dir': '/srv/foundry3d/assets', 'cache_dir': '/srv/foundry3d/cache', 'config_path': '/home/me/.foundry3d/foundry3d.toml',
        'config_state': 'missing', 'config': {}, 'server_up': False, 'port_busy': False, 'has_systemd_user': True, 'linger': True,
    }
    report.update(changes)
    return report


class FakeShell:
    def __init__(self, probe=None, start=None):
        self.probe = probe or probe_report()
        self.start = start or done(0, 'foundry3d-mode=systemd\n')
        self.calls = []

    def __call__(self, command, **options):
        self.calls.append((command, options))
        if command[0] == 'ssh' and 'import glob, json, os, re' in command[-1]:
            return done(0, 'motd noise\n' + json.dumps(self.probe) + '\n')
        if command[0] == 'ssh' and 'serve' in command[-1]:
            return self.start
        return done(0)

    def ssh_scripts(self):
        return [command[-1] for command, _ in self.calls if command[0] == 'ssh']


def test_pick_best_gpu_prefers_free_memory_on_the_big_cards():
    assert pick_best_gpu(CARDS)['index'] == 1
    assert pick_best_gpu([CARDS[0], CARDS[2]])['index'] == 0
    assert pick_best_gpu([{'index': 0, 'name': 'a', 'total_gb': 24.0, 'free_gb': 20.0}, {'index': 1, 'name': 'b', 'total_gb': 24.0, 'free_gb': 23.0}])['index'] == 1
    assert pick_best_gpu([CARDS[2]])['index'] == 2
    assert pick_best_gpu([{'index': 3, 'name': 'small', 'total_gb': 8.0, 'free_gb': 1.0}, {'index': 4, 'name': 'small', 'total_gb': 8.0, 'free_gb': 7.0}])['index'] == 4
    assert pick_best_gpu([{'index': 1, 'name': 'x', 'total_gb': 24.0, 'free_gb': None}, {'index': 0, 'name': 'x', 'total_gb': 24.0, 'free_gb': None}])['index'] == 0
    assert pick_best_gpu([]) is None and pick_best_gpu(None) is None


def test_nvidia_smi_listing_keeps_the_old_keys_and_adds_the_index(monkeypatch):
    listing = '0, NVIDIA GeForce RTX 3090, 24576, 2048\n1, NVIDIA GeForce RTX 3090, 24576, 23654\n2, NVIDIA GeForce RTX 4060 Ti, 16380, [N/A]\n'
    monkeypatch.setattr(foundry3d.setup_models.shutil, 'which', lambda name: '/usr/bin/nvidia-smi')
    monkeypatch.setattr(foundry3d.setup_models.subprocess, 'run', lambda *a, **k: done(0, listing))
    cards = foundry3d.setup_models.local_gpus()
    assert cards == parse_gpus(listing)
    assert cards[0] == {'index': 0, 'name': 'NVIDIA GeForce RTX 3090', 'total_gb': 24.0, 'free_gb': 2.0}
    assert cards[2]['free_gb'] is None and pick_best_gpu(cards)['index'] == 1


def comfy_for(tmp_path, gpu=None):
    folder = tmp_path / 'ComfyUI'
    (folder / 'comfy').mkdir(parents=True, exist_ok=True)
    (folder / 'main.py').write_text('')
    return ManagedComfy(Config(comfyui_dir=folder, comfyui_python=Path('/usr/bin/python3'), gpu=gpu, sources={}), tmp_path / 'work')


def test_managed_comfy_runs_on_the_best_or_chosen_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(foundry3d.setup_models, 'local_gpus', lambda: [dict(card) for card in CARDS])
    heard = []
    managed = comfy_for(tmp_path)
    managed.log = heard.append
    chosen = managed.environment()
    assert chosen['CUDA_VISIBLE_DEVICES'] == '1' and chosen['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID' and heard == ['using GPU 1 (RTX 3090, 23.1 GB free)']
    pinned = comfy_for(tmp_path, gpu='2').environment()
    assert pinned['CUDA_VISIBLE_DEVICES'] == '2' and pinned['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    assert comfy_for(tmp_path, gpu='auto').environment()['CUDA_VISIBLE_DEVICES'] == '0'
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    monkeypatch.setattr(foundry3d.setup_models, 'local_gpus', lambda: [dict(CARDS[0])])
    assert 'CUDA_VISIBLE_DEVICES' not in comfy_for(tmp_path).environment()


def test_managed_comfy_passes_the_environment_to_comfyui(tmp_path, monkeypatch):
    monkeypatch.setattr(foundry3d.setup_models, 'local_gpus', lambda: [dict(card) for card in CARDS])
    seen = {}

    class Stop(Exception):
        pass

    def fake_popen(command, **options):
        seen.update(options)
        raise Stop
    monkeypatch.setattr(foundry3d.comfy.subprocess, 'Popen', fake_popen)
    with pytest.raises(Stop):
        comfy_for(tmp_path).start()
    assert seen['env']['CUDA_VISIBLE_DEVICES'] == '1' and seen['env']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID' and seen['env']['PATH'] == os.environ['PATH']


def test_write_config_file_creates_merges_removes_and_round_trips(tmp_path):
    path = tmp_path / 'conf' / 'foundry3d.toml'
    assert write_config_file({'remote_host': 'gpu-box', 'remote_port': 7861, 'gpu': None, 'cache_dir': Path('/c "quoted"')}, path) == path
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    write_config_file({'remote_bin': '/opt/x/bin/foundry3d', 'remote_cmd': ('ssh', 'x')}, path)
    config = load_config(env={'FOUNDRY3D_CONFIG': str(path)}, start=tmp_path, detect=False)
    assert (config.remote_host, config.remote_port, config.remote_bin, config.remote_cmd, config.gpu) == ('gpu-box', 7861, '/opt/x/bin/foundry3d', ('ssh', 'x'), None)
    assert config.cache_dir == Path('/c "quoted"') and config.linked == 'ssh'
    write_config_file({'remote_url': 'http://10.0.0.5:7860/', 'remote_token': 'sekrit'}, path, remove=('remote_host', 'remote_bin'))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    config = load_config(env={'FOUNDRY3D_CONFIG': str(path)}, start=tmp_path, detect=False)
    assert config.remote_host is None and config.remote_url == 'http://10.0.0.5:7860' and config.remote_token == 'sekrit' and config.linked == 'url'
    assert config.describe()['remote_token'] == {'value': '***', 'source': f'file:{path}'}
    assert 'sekrit' not in repr(config)


def test_write_config_file_keeps_flat_files_and_other_tables(tmp_path):
    flat = tmp_path / 'flat.toml'
    flat.write_text('comfy_port = 9001\nremote_cmd = "ssh x"\n')
    write_config_file({'remote_host': 'gpu-box'}, flat)
    assert load_config(env={'FOUNDRY3D_CONFIG': str(flat)}, start=tmp_path, detect=False).comfy_port == 9001
    tabled = tmp_path / 'tabled.toml'
    tabled.write_text('[foundry3d]\ngpu = 1\n\n[other]\nkeep = "me"\n')
    write_config_file({'remote_host': 'gpu-box'}, tabled)
    text = tabled.read_text()
    assert '[other]' in text and 'keep = "me"' in text
    assert load_config(env={'FOUNDRY3D_CONFIG': str(tabled)}, start=tmp_path, detect=False).gpu == '1'


def test_describe_shows_no_token_when_none_is_set():
    assert Config(sources={}).describe()['remote_token'] == {'value': None, 'source': 'default'}
    assert Config(remote_token='abc', sources={}).describe()['remote_token']['value'] == '***'
    changed = Config(sources={}).with_overrides(remote_host='  gpu-box ', remote_url='http://x:1/', gpu=' 2 ')
    assert (changed.remote_host, changed.remote_url, changed.gpu) == ('gpu-box', 'http://x:1', '2')


def test_detection_finds_server_layouts_under_globs(tmp_path, monkeypatch):
    for name in ('alpha', 'beta'):
        stack = tmp_path / 'opt' / name / 'comfyui' / 'ComfyUI'
        if name == 'beta':
            (stack / 'comfy').mkdir(parents=True)
            (stack / 'main.py').write_text('')
        else:
            stack.mkdir(parents=True)
    monkeypatch.setattr(foundry3d.config, 'COMFY_CANDIDATES', (str(tmp_path / 'nothing'), str(tmp_path / 'opt' / '*' / 'comfyui' / 'ComfyUI')))
    assert detect_comfyui() == (tmp_path / 'opt' / 'beta' / 'comfyui' / 'ComfyUI').resolve()
    for version in ('blender-4.2.1-linux-x64', 'blender-4.10.0-linux-x64', 'blender-4.9.3-linux-x64'):
        executable = tmp_path / 'opt' / 'tools' / version / 'blender'
        executable.parent.mkdir(parents=True)
        executable.write_text('')
    monkeypatch.setattr(foundry3d.config.shutil, 'which', lambda name: None)
    monkeypatch.setattr(foundry3d.config, 'BLENDER_CANDIDATES', (str(tmp_path / 'none*' / 'blender'), str(tmp_path / 'opt' / '*' / 'blender*' / 'blender')))
    assert detect_blender() == tmp_path / 'opt' / 'tools' / 'blender-4.10.0-linux-x64' / 'blender'


def test_the_probe_script_runs_and_reports_every_key(tmp_path):
    def local_shell(command, **options):
        return subprocess.run(['sh', '-c', command[-1]], **options)
    found = remote.probe_ssh('gpu-box', 1, runner=local_shell)
    for key in ('hostname', 'gpus', 'best_gpu', 'comfyui_dir', 'comfyui_python', 'blender', 'foundry3d_bin', 'foundry3d_root', 'assets_dir', 'cache_dir', 'server_up', 'has_systemd_user', 'config_state'):
        assert key in found, key
    assert found['server_up'] is False and found['host'] == 'gpu-box' and found['config_state'] == 'missing'


def test_probe_reads_the_remote_json_and_picks_a_gpu():
    shell = FakeShell()
    found = remote.probe_ssh('gpu-box', 7860, runner=shell)
    command, options = shell.calls[0]
    assert command[:6] == ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'gpu-box'] and command[-1].endswith(' 7860')
    assert options['capture_output'] and found['best_gpu']['index'] == 1 and found['hostname'] == 'gpu-box-host'


def test_probe_explains_ssh_failures():
    with pytest.raises(FoundryError, match='without a password prompt'):
        remote.probe_ssh('gpu-box', runner=lambda command, **options: done(255, '', 'ssh: connect to host gpu-box port 22: No route to host'))
    with pytest.raises(FoundryError, match='python3'):
        remote.probe_ssh('gpu-box', runner=lambda command, **options: done(127, '', 'sh: python3: not found'))


def test_a_running_studio_is_left_alone():
    shell = FakeShell()
    result = remote.ensure_remote_server('gpu-box', probe_report(server_up=True), runner=shell)
    assert result['started'] is False and result['running'] and shell.calls == []


def test_a_stopped_studio_is_started_with_systemd_on_the_best_gpu():
    shell = FakeShell()
    result = remote.ensure_remote_server('gpu-box', remote.probe_ssh('gpu-box', runner=shell), runner=shell)
    assert result == {'started': True, 'running': True, 'mode': 'systemd', 'gpu': '1', 'config_written': True}
    script, options = shell.calls[-1][0][-1], shell.calls[-1][1]
    assert 'systemd-run --user' in script and '--unit=foundry3d-studio' in script and '--setenv=CUDA_VISIBLE_DEVICES=1 ' in script and '--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID ' in script
    assert remote.PORT_HELD not in script
    assert '/srv/stack/venv/bin/foundry3d serve --host 127.0.0.1 --port 7860 --out /srv/foundry3d/assets' in script and 'nohup' in script
    written = foundry3d.config.tomllib.loads(options['input'])['foundry3d']
    assert written == {'comfyui_dir': '/srv/stack/ComfyUI', 'comfyui_python': '/srv/stack/venv/bin/python', 'blender': '/srv/blender-4.2/blender', 'output_dir': '/srv/foundry3d/assets', 'cache_dir': '/srv/foundry3d/cache'}


def test_remote_config_keeps_what_the_user_set():
    probe = probe_report(config_state='read', config={'foundry3d': {'comfyui_dir': '/mine', 'output_dir': '/my/assets', 'gpu': '0'}, 'extra': {'a': 1}})
    text = remote.remote_config_text(probe)
    table = foundry3d.config.tomllib.loads(text)
    assert table['foundry3d']['comfyui_dir'] == '/mine' and table['foundry3d']['output_dir'] == '/my/assets' and table['foundry3d']['gpu'] == '0'
    assert table['foundry3d']['blender'] == '/srv/blender-4.2/blender' and table['extra'] == {'a': 1}
    assert foundry3d.config.tomllib.loads(remote.remote_config_text(probe, gpu=2))['foundry3d']['gpu'] == '2'
    full = probe_report(config_state='read', config={'foundry3d': {key: 'x' for key in ('comfyui_dir', 'comfyui_python', 'blender', 'output_dir', 'cache_dir')}})
    assert remote.remote_config_text(full) is None and remote.remote_config_text(probe_report(config_state='unreadable')) is None


def test_without_systemd_the_studio_starts_with_nohup():
    shell = FakeShell(start=done(0, 'foundry3d-mode=nohup\n'))
    result = remote.ensure_remote_server('gpu-box', probe_report(has_systemd_user=False, best_gpu=None, gpus=[]), gpu=None, restart=True, runner=shell)
    script = shell.calls[-1][0][-1]
    assert result['mode'] == 'nohup' and result['gpu'] is None and 'systemd-run' not in script and 'setsid' in script and 'CUDA_VISIBLE_DEVICES' not in script


@pytest.mark.parametrize('systemd', [True, False])
def test_the_start_script_is_valid_shell(systemd):
    script = remote.start_script(probe_report(has_systemd_user=systemd), 7860, '1', 5, True)
    assert subprocess.run(['sh', '-n', '-c', script]).returncode == 0


def test_restart_refuses_a_studio_it_cannot_stop():
    shell = FakeShell(start=done(4, 'foundry3d-port-held\n'))
    with pytest.raises(FoundryError, match='did not start holds port 7860'):
        remote.ensure_remote_server('gpu-box', probe_report(server_up=True), restart=True, runner=shell)
    script = shell.calls[-1][0][-1]
    assert script.index('systemctl --user stop') < script.index(remote.PORT_HELD) < script.index('systemd-run')


def test_start_failures_show_the_remote_log():
    shell = FakeShell(start=done(3, 'foundry3d-mode=systemd\nfoundry3d-start-failed\nTraceback: CUDA out of memory\n'))
    with pytest.raises(FoundryError, match='CUDA out of memory'):
        remote.ensure_remote_server('gpu-box', probe_report(best_gpu=CARDS[1]), runner=shell)


def test_missing_remote_install_and_foreign_ports_are_explained():
    with pytest.raises(FoundryError, match='not installed on gpu-box'):
        remote.ensure_remote_server('gpu-box', probe_report(foundry3d_bin=None), runner=FakeShell())
    with pytest.raises(FoundryError, match='not a foundry3d studio'):
        remote.ensure_remote_server('gpu-box', probe_report(port_busy=True), runner=FakeShell())


def test_link_ssh_saves_the_link_and_unlink_forgets_it(tmp_path):
    path = tmp_path / 'home.toml'
    write_config_file({'remote_url': 'http://old:1', 'remote_token': 'old', 'comfy_port': 9000}, path)
    shell = FakeShell()
    heard = []
    result = remote.link_ssh('gpu-box', config_path=path, runner=shell, log=heard.append)
    assert result['linked'] == 'ssh' and result['server']['started'] and heard == ['probing gpu-box', 'starting the studio on gpu-box']
    config = load_config(env={'FOUNDRY3D_CONFIG': str(path)}, start=tmp_path, detect=False)
    assert (config.remote_host, config.remote_port, config.remote_bin, config.remote_dir) == ('gpu-box', 7860, '/srv/stack/venv/bin/foundry3d', '/srv/foundry3d')
    assert config.remote_url is None and config.remote_token is None and config.comfy_port == 9000
    remote.unlink(path)
    config = load_config(env={'FOUNDRY3D_CONFIG': str(path)}, start=tmp_path, detect=False)
    assert config.linked is None and config.comfy_port == 9000 and 'remote' not in path.read_text()


def test_link_ssh_sync_pushes_src_and_restarts(tmp_path):
    shell = FakeShell(probe=probe_report(server_up=True))
    remote.link_ssh('gpu-box', sync=True, config_path=tmp_path / 'c.toml', runner=shell)
    rsync = [command for command, _ in shell.calls if command[0] == 'rsync'][0]
    assert rsync[:4] == ['rsync', '-a', '--exclude=__pycache__', '--exclude=.claude'] and rsync[-1] == 'gpu-box:/srv/foundry3d/src/' and rsync[-2].endswith('/src/')
    assert any('systemd-run' in script for script in shell.ssh_scripts())
    with pytest.raises(FoundryError, match='checkout'):
        remote.link_ssh('gpu-box', sync=True, config_path=tmp_path / 'c.toml', runner=FakeShell(probe=probe_report(editable=False)))


class Blocking:
    release = threading.Event()

    def __init__(self, on_log):
        self.on_log = on_log

    def generate(self, on_event, out_dir, **request):
        on_event({'status': 'running', 'index': 0, 'stage': 'image'})
        self.on_log('painting the reference')
        Blocking.release.wait(20)
        raise FoundryError('stopped by the test')

    def close(self):
        pass


@pytest.fixture
def gated(tmp_path, ready):
    Blocking.release = threading.Event()
    gate = PairingGate(token=TOKEN)
    settings = ready.with_overrides(remote_token='never-shown', output_dir=tmp_path / 'library')
    server, studio = make_server(settings, '127.0.0.1', 0, foundry_factory=Blocking, gate=gate)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f'http://127.0.0.1:{server.server_address[1]}', gate=gate, studio=studio)
    Blocking.release.set()
    server.shutdown()
    server.server_close()


def call(url, body=None, headers=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json', **(headers or {})}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as problem:
        return problem.code, problem.headers, problem.read()


def test_pairing_codes_are_single_use_and_normalised():
    gate = PairingGate(token=TOKEN)
    code = gate.code
    assert len(code) == 9 and code[4] == '-' and all(letter in 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789' for letter in code.replace('-', ''))
    assert gate.claim('nope-nope') is None
    assert gate.claim(f'  {code.lower().replace("-", " ")} ') == TOKEN
    assert gate.claim(code) is None and gate.code is None


def test_pairing_codes_expire_and_lock_after_ten_misses():
    now = [0.0]
    gate = PairingGate(token=TOKEN, clock=lambda: now[0])
    now[0] = 601.0
    assert gate.claim(gate.code) is None
    gate.renew()
    for _ in range(10):
        assert gate.claim('AAAA-AAAA') is None
    assert gate.claim(gate.code) is None


def test_the_server_token_is_kept_private_and_reused(tmp_path):
    path = tmp_path / 'keys' / 'server_token'
    first = PairingGate(token_path=path).token
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and len(first) >= 32
    assert PairingGate(token_path=path).token == first
    assert PairingGate().token == (Path.home() / '.foundry3d' / 'server_token').read_text().strip()


def test_gate_accepts_bearer_or_cookie_only():
    gate = PairingGate(token=TOKEN)
    assert gate.authorized({'Authorization': f'Bearer {TOKEN}'}) and gate.authorized({'Cookie': f'theme=dark; foundry3d_token={TOKEN}'})
    assert not gate.authorized({}) and not gate.authorized({'Authorization': 'Bearer wrong'}) and not gate.authorized({'Cookie': 'foundry3d_token=wrong'})


def test_a_paired_studio_refuses_strangers_and_admits_the_paired(gated):
    assert call(gated.url + '/api/presets')[0] == 401
    assert call(gated.url + '/')[0] == 401
    assert call(gated.url + '/api/jobs', {'prompt': 'x'})[0] == 401
    assert call(gated.url + '/api/pair', {'code': 'WRONG-CODE'})[0] == 403
    code = gated.gate.code
    status, headers, body = call(gated.url + '/api/pair', {'code': code})
    reply = json.loads(body)
    assert status == 200 and reply['token'] == TOKEN and reply['hostname'] and 'gpu' in reply
    assert headers['Set-Cookie'].startswith(f'foundry3d_token={TOKEN};') and 'HttpOnly' in headers['Set-Cookie'] and 'SameSite=Lax' in headers['Set-Cookie']
    assert call(gated.url + '/api/pair', {'code': code})[0] == 403
    assert call(gated.url + '/api/presets', headers={'Authorization': f'Bearer {TOKEN}'})[0] == 200
    assert call(gated.url + '/api/presets', headers={'Cookie': f'foundry3d_token={TOKEN}'})[0] == 200
    environment = json.loads(call(gated.url + '/api/environment', headers={'Authorization': f'Bearer {TOKEN}'})[2])
    assert environment['config']['remote_token']['value'] == '***' and 'never-shown' not in json.dumps(environment)


def test_a_browser_pairs_with_the_code_in_the_link(gated):
    host = gated.url.split('//')[1]
    connection = http.client.HTTPConnection(host, timeout=10)
    connection.request('GET', f'/?pair={gated.gate.code}')
    answer = connection.getresponse()
    answer.read()
    assert answer.status == 303 and answer.getheader('Location') == '/' and f'foundry3d_token={TOKEN}' in answer.getheader('Set-Cookie')
    connection.request('GET', '/?pair=AAAA-AAAA')
    refused = connection.getresponse()
    refused.read()
    assert refused.status == 403


def test_pair_direct_and_its_refusals(gated):
    code = gated.gate.code
    paired = remote.pair_direct(gated.url.replace('http://', '') + '/', code.lower())
    assert paired['url'] == gated.url and paired['token'] == TOKEN and paired['hostname']
    with pytest.raises(FoundryError, match='refused the pairing code'):
        remote.pair_direct(gated.url, code)
    with pytest.raises(FoundryError, match='could not reach'):
        remote.pair_direct('http://127.0.0.1:9', 'AAAA-AAAA')


def test_normalize_url_adds_scheme_and_studio_port():
    assert remote.normalize_url('10.0.0.5') == 'http://10.0.0.5:7860'
    assert remote.normalize_url('10.0.0.5', 8000) == 'http://10.0.0.5:8000'
    assert remote.normalize_url('10.0.0.5:8000/') == 'http://10.0.0.5:8000'
    assert remote.normalize_url('https://studio.example/') == 'https://studio.example'


@pytest.fixture
def proxy(gated):
    server = remote.make_proxy_server(gated.url, TOKEN, '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f'http://127.0.0.1:{server.server_address[1]}', gated=gated)
    server.shutdown()
    server.server_close()


def read_event(stream) -> dict:
    while True:
        line = stream.readline()
        assert line, 'the event stream ended'
        if line.startswith(b'data: '):
            return json.loads(line[6:])


def test_the_proxy_forwards_pages_jobs_and_live_events(proxy):
    status, headers, page = call(proxy.url + '/')
    assert status == 200 and headers['Content-Type'].startswith('text/html') and b'foundry3d' in page
    assert json.loads(call(proxy.url + '/api/presets')[2])['materials'][0]['name'] == 'native'
    assert call(proxy.url + '/api/jobs/nope')[0] == 404
    assert call(proxy.url + '/api/jobs', {'prompt': 'x'}, {'Origin': 'https://elsewhere.example'})[0] == 403
    status, _, body = call(proxy.url + '/api/jobs', {'prompt': 'a brass lantern'}, {'Origin': proxy.url})
    assert status == 202
    ident = json.loads(body)['id']
    with urllib.request.urlopen(proxy.url + f'/api/jobs/{ident}/events', timeout=10) as stream:
        assert stream.headers['Content-Type'] == 'text/event-stream'
        event = read_event(stream)
        while event['stages'][0]['status'] != 'running':
            event = read_event(stream)
        assert event['status'] == 'running' and not Blocking.release.is_set()
        Blocking.release.set()
        while event['status'] != 'failed':
            event = read_event(stream)
    assert event['error'] == 'stopped by the test'


def test_the_proxy_reports_a_missing_gpu_machine():
    server = remote.make_proxy_server('http://127.0.0.1:9', TOKEN, '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, _, body = call(f'http://127.0.0.1:{server.server_address[1]}/api/presets')
        assert status == 502 and 'did not answer' in json.loads(body)['error']
    finally:
        server.shutdown()
        server.server_close()


def test_the_proxy_without_a_token_is_refused_by_a_paired_studio(gated):
    server = remote.make_proxy_server(gated.url, None, '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert call(f'http://127.0.0.1:{server.server_address[1]}/api/presets')[0] == 401
    finally:
        server.shutdown()
        server.server_close()


class Tunnel:
    def __init__(self, command, **options):
        self.command, self.options = command, options
        self.returncode = None
        self.stopped = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self):
        self.stopped = True

    def kill(self):
        self.stopped = True


def test_serve_via_ssh_tunnels_to_a_spare_port_and_serves_the_studio_with_settings(monkeypatch):
    answers = iter([False, False, True])
    monkeypatch.setattr(remote, 'port_serving_foundry', lambda host, port, *a, **k: next(answers))
    monkeypatch.setattr(remote, 'free_port', lambda host='127.0.0.1': 45678)
    shell, opened, served = FakeShell(probe=probe_report(server_up=True)), [], []

    def popen(command, **options):
        opened.append(Tunnel(command, **options))
        return opened[-1]

    def serve(config, host, port, bridge=None, banner=None):
        served.append((host, port, bridge.mode, bridge.upstream, bridge.target, banner))
        return 0
    config = Config(remote_host='gpu-box', remote_port=7861, sources={})
    assert remote.serve_via_ssh(config, '127.0.0.1', 7860, runner=shell, popen=popen, sleep=lambda seconds: None, serve=serve) == 0
    assert opened[0].command == ['ssh', '-N', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3', '-L', '127.0.0.1:45678:127.0.0.1:7861', 'gpu-box']
    assert served == [('127.0.0.1', 7860, 'ssh', ('http://127.0.0.1:45678', None), 'gpu-box', 'foundry3d  http://127.0.0.1:7860  (linked to gpu-box)')]
    assert opened[0].stopped
    assert not any('serve' in script for script in shell.ssh_scripts()[1:])


def test_serve_via_proxy_serves_the_studio_linked_to_the_paired_url(gated, monkeypatch):
    monkeypatch.setattr(remote, 'port_serving_foundry', lambda *a, **k: False)
    served = []

    def serve(config, host, port, bridge=None, banner=None):
        served.append((bridge.mode, bridge.upstream, bridge.status()['ready'], banner))
        return 0
    config = Config(remote_url=gated.url, remote_token=TOKEN, sources={})
    assert remote.serve_via_proxy(config, '127.0.0.1', 7999, serve=serve) == 0
    assert served == [('url', (gated.url, TOKEN), True, f'foundry3d  http://127.0.0.1:7999  (linked to {gated.url})')]


def test_serve_via_ssh_reuses_a_live_local_studio(monkeypatch, capsys):
    monkeypatch.setattr(remote, 'port_serving_foundry', lambda *a, **k: True)
    failing = lambda *a, **k: pytest.fail('nothing should run')
    assert remote.serve_via_ssh(Config(remote_host='gpu-box', sources={}), runner=failing, popen=failing) == 0
    assert 'already live (via gpu-box)' in capsys.readouterr().err


def test_serve_via_ssh_reports_a_tunnel_that_dies(monkeypatch):
    monkeypatch.setattr(remote, 'port_serving_foundry', lambda *a, **k: False)

    def popen(command, **options):
        dead = Tunnel(command)
        dead.returncode = 255
        return dead
    with pytest.raises(FoundryError, match='tunnel to gpu-box closed'):
        remote.serve_via_ssh(Config(remote_host='gpu-box', sources={}), runner=FakeShell(probe=probe_report(server_up=True)), popen=popen, sleep=lambda s: None, serve=lambda *a, **k: pytest.fail('nothing should be served'))


def serve_in_background(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{server.server_address[1]}'


@pytest.fixture
def laptop(tmp_path):
    made = []

    def build(**bridge_options):
        settings = Config(cache_dir=tmp_path / 'laptop-cache', output_dir=tmp_path / 'laptop', sources={})
        bridge = remote.RemoteBridge(settings, gpus=lambda: [dict(card) for card in CARDS], **bridge_options)
        server, studio = make_server(settings, '127.0.0.1', 0, foundry_factory=Blocking, bridge=bridge)
        made.append(server)
        return SimpleNamespace(url=serve_in_background(server), studio=studio, bridge=bridge)
    yield build
    for server in made:
        server.shutdown()
        server.server_close()


def settings_of(base, headers=None):
    status, _, body = call(base + '/api/settings/gpu', headers=headers)
    assert status == 200
    return json.loads(body)


def switch(base, body):
    status, _, reply = call(base + '/api/settings/gpu', body, {'Origin': base})
    return status, json.loads(reply)


def library_of(base) -> str:
    return json.loads(call(base + '/api/presets')[2])['library']


SETTINGS_KEYS = {'mode', 'ready', 'target', 'port', 'gpu', 'gpus', 'active_gpu', 'hostname', 'can_disconnect'}


def test_settings_describe_this_machine_without_paths_or_secrets(laptop, tmp_path):
    here = laptop()
    info = settings_of(here.url)
    assert set(info) == SETTINGS_KEYS
    assert info['mode'] == 'local' and info['target'] is None and info['can_disconnect'] is False and info['gpu'] == 'auto'
    assert info['gpus'] == CARDS and info['active_gpu'] == 'RTX 3090 (24.0 GB)' and info['ready'] is False and info['hostname']
    assert str(tmp_path) not in json.dumps(info)


def test_settings_pair_with_a_remote_studio_and_route_everything_there(gated, laptop):
    here = laptop()
    assert library_of(here.url).endswith('laptop')
    assert switch(here.url, {'mode': 'remote', 'target': gated.url})[1] == {'error': 'Enter the pairing code shown on your GPU machine.'}
    status, info = switch(here.url, {'mode': 'remote', 'target': gated.url, 'code': gated.gate.code})
    assert status == 200 and info['mode'] == 'url' and info['target'] == gated.url and info['can_disconnect'] and info['ready']
    assert TOKEN not in json.dumps(info)
    saved = load_config(detect=False)
    assert saved.remote_url == gated.url and saved.remote_token == TOKEN and stat.S_IMODE(home_config().stat().st_mode) == 0o600
    assert library_of(here.url).endswith('library') and json.loads(call(here.url + '/api/assets')[2]) == {'assets': []}
    status, _, body = call(here.url + '/api/jobs', {'prompt': 'a brass lantern'}, {'Origin': here.url})
    assert status == 202
    ident = json.loads(body)['id']
    assert ident in gated.studio.jobs and ident not in here.studio.jobs
    with urllib.request.urlopen(here.url + f'/api/jobs/{ident}/events', timeout=10) as stream:
        event = read_event(stream)
        while event['stages'][0]['status'] != 'running':
            event = read_event(stream)
        Blocking.release.set()
        while event['status'] != 'failed':
            event = read_event(stream)
    assert event['error'] == 'stopped by the test'
    again = settings_of(here.url)
    assert again['mode'] == 'url' and again['can_disconnect'] and TOKEN not in json.dumps(again)
    status, info = switch(here.url, {'mode': 'local', 'gpu': '2'})
    assert status == 200 and info['mode'] == 'local' and info['gpu'] == '2' and info['active_gpu'] == 'RTX 4060 Ti (16.0 GB)' and not info['can_disconnect']
    assert library_of(here.url).endswith('laptop') and here.studio.config.gpu == '2' and here.studio.config.remote_url is None
    saved = load_config(detect=False)
    assert saved.linked is None and saved.gpu == '2' and 'remote' not in home_config().read_text()
    assert switch(here.url, {'mode': 'local', 'gpu': 'auto'})[1]['gpu'] == 'auto' and 'gpu' not in home_config().read_text()


def test_a_part_rebuild_is_relayed_to_the_linked_gpu_studio(gated, laptop):
    from conftest import build_glb
    from foundry3d.pipeline import AssetResult
    from test_touchup import FRONT, data_url, png_of, stroke
    folder = Path(gated.studio.config.output_dir) / 'oak-chest'
    folder.mkdir(parents=True)
    AssetResult(name='oak-chest', out_dir=folder, glb_path=build_glb(folder / 'oak-chest.glb', tangents=True), preview_sheet=None, qa_report={'passed': True}, textures={}, views={},
                timings={}, reference_image=None, prompt='an oak chest', settings={}, request_key='x').write_manifest()
    here = laptop()
    assert switch(here.url, {'mode': 'remote', 'target': gated.url, 'code': gated.gate.code})[0] == 200
    asked = {'camera': {**FRONT, 'aspect': 400 / 300}, 'mask': data_url(png_of(stroke())), 'prompt': 'brass lock'}
    status, _, body = call(here.url + '/api/assets/oak-chest/part', asked, {'Origin': here.url})
    assert status == 202, body
    job = json.loads(body)
    assert job['kind'] == 'part' and job['id'] in gated.studio.jobs and job['id'] not in here.studio.jobs
    assert call(here.url + '/api/assets/oak-chest/part', {'camera': {}, 'mask': ''}, {'Origin': here.url})[0] == 400
    assert call(here.url + f'/api/jobs/{job["id"]}/cancel', {}, {'Origin': here.url})[0] in (200, 409)
    assert call(here.url + '/api/jobs/not-a-job/cancel', {}, {'Origin': here.url})[0] == 404


def test_settings_link_an_ssh_host_through_a_managed_tunnel(laptop, tmp_path, monkeypatch):
    far_settings = Config(cache_dir=tmp_path / 'far-cache', output_dir=tmp_path / 'far', sources={})
    far_server, _ = make_server(far_settings, '127.0.0.1', 0, foundry_factory=Blocking)
    far = serve_in_background(far_server)
    far_port = far_server.server_address[1]
    monkeypatch.setattr(remote, 'free_port', lambda host='127.0.0.1': far_port)
    shell, opened = FakeShell(probe=probe_report(server_up=True)), []

    def popen(command, **options):
        opened.append(Tunnel(command, **options))
        return opened[-1]
    try:
        here = laptop(runner=shell, popen=popen, sleep=lambda seconds: None)
        status, info = switch(here.url, {'mode': 'remote', 'target': 'gpu-box'})
        assert status == 200, info
        assert (info['mode'], info['target'], info['port'], info['hostname'], info['active_gpu'], info['ready']) == ('ssh', 'gpu-box', 7860, 'gpu-box-host', 'RTX 3090 (24.0 GB)', True)
        assert opened[0].command[-3:] == ['-L', f'127.0.0.1:{far_port}:127.0.0.1:7860', 'gpu-box']
        assert library_of(here.url) == library_of(far) and library_of(here.url).endswith('far')
        assert load_config(detect=False).remote_host == 'gpu-box'
        assert switch(here.url, {'mode': 'local'})[1]['mode'] == 'local' and opened[0].stopped
        before = len(shell.calls)
        for hostile in ('-oProxyCommand=touch pwned', 'gpu box', 'gpu-box;id'):
            status, reply = switch(here.url, {'mode': 'remote', 'target': hostile})
            assert status == 400 and 'SSH host' in reply['error'], hostile
        assert len(shell.calls) == before
    finally:
        far_server.shutdown()
        far_server.server_close()


def test_settings_detect_a_bare_gpu_server_and_use_it_live(laptop, fake_comfy):
    here = laptop()
    status, info = switch(here.url, {'mode': 'remote', 'target': fake_comfy.url})
    assert status == 200 and info['mode'] == 'comfy' and info['target'] == fake_comfy.url and info['ready'] and info['active_gpu'] == 'Test GPU (24.0 GB)'
    assert here.studio.config.comfy_url == fake_comfy.url and load_config(detect=False).comfy_url == fake_comfy.url
    assert here.bridge.upstream is None and library_of(here.url).endswith('laptop')
    status, reply = switch(here.url, {'mode': 'remote', 'target': 'http://127.0.0.1:9'})
    assert status == 400 and reply['error'] == 'Could not reach a foundry3d or GPU server at that address.'
    assert switch(here.url, {'mode': 'remote', 'target': ''})[0] == 400 and switch(here.url, {'mode': 'elsewhere'})[0] == 400
    assert call(here.url + '/api/settings/gpu', {'mode': 'local'}, {'Origin': 'https://elsewhere.example'})[0] == 403
    assert switch(here.url, {'mode': 'local'})[1]['mode'] == 'local' and here.studio.config.comfy_url is None and load_config(detect=False).comfy_url is None


def test_leaving_a_bare_gpu_server_finds_the_local_install_again(laptop, fake_comfy, tmp_path, monkeypatch):
    install = tmp_path / 'local' / 'ComfyUI'
    monkeypatch.setattr(remote, 'detect_comfyui', lambda: install)
    here = laptop()
    switch(here.url, {'mode': 'remote', 'target': fake_comfy.url})
    assert switch(here.url, {'mode': 'local'})[1]['mode'] == 'local'
    assert here.studio.config.comfyui_dir == install and here.studio.config.models_dir == install / 'models' and here.studio.config.comfyui_python


def test_settings_explain_failures_in_plain_words(laptop, gated):
    here = laptop(runner=lambda command, **options: done(255, '', 'ssh: connect to host gpu-box port 22: No route to host'))
    status, reply = switch(here.url, {'mode': 'remote', 'target': 'gpu-box'})
    assert status == 400 and reply['error'] == 'Could not log in to gpu-box over SSH. Make sure it accepts your SSH key without a password prompt.'
    here = laptop(runner=FakeShell(probe=probe_report(foundry3d_bin=None)))
    assert switch(here.url, {'mode': 'remote', 'target': 'gpu-box'})[1]['error'] == 'foundry3d is not installed on gpu-box. Install it there, then connect again.'
    assert switch(here.url, {'mode': 'remote', 'target': gated.url, 'code': 'AAAA-AAAA'})[1]['error'] == 'That pairing code is wrong or has expired. Get a fresh one on your GPU machine.'
    assert load_config(detect=False).linked is None


def test_settings_need_the_token_on_a_paired_studio(gated):
    assert call(gated.url + '/api/settings/gpu')[0] == 401
    assert call(gated.url + '/api/settings/gpu', {'mode': 'local'})[0] == 401
    info = settings_of(gated.url, {'Authorization': f'Bearer {TOKEN}'})
    assert set(info) == SETTINGS_KEYS and 'never-shown' not in json.dumps(info)


def test_closing_the_studio_closes_the_managed_tunnel(laptop):
    here = laptop()
    tunnel = Tunnel(['ssh'])
    here.bridge.swap('ssh', ('http://127.0.0.1:9', None), 'gpu-box', 7860, tunnel)
    assert settings_of(here.url)['ready'] is False
    status, _, body = call(here.url + '/api/assets')
    assert status == 502 and 'gpu-box did not answer' in json.loads(body)['error']
    here.bridge.close()
    assert tunnel.stopped


def home_config() -> Path:
    return Path.home() / '.foundry3d' / 'foundry3d.toml'


def test_cli_link_status_and_unlink_over_ssh(monkeypatch, capsys):
    shell = FakeShell()
    monkeypatch.setattr(remote.subprocess, 'run', shell)
    assert main(['link', 'gpu-box', '--gpu', '2']) == 0
    out = capsys.readouterr().out
    assert 'linked     gpu-box (gpu-box-host) over SSH' in out and 'gpu        2: RTX 4060 Ti 16.0 GB' in out and 'started (systemd)' in out
    assert '--setenv=CUDA_VISIBLE_DEVICES=2 ' in shell.ssh_scripts()[-1]
    assert load_config(detect=False).remote_host == 'gpu-box' and home_config().is_file()
    assert main(['link', '--status', '--json']) == 0
    status = json.loads(capsys.readouterr().out)
    assert status['linked'] == 'ssh' and status['remote_host'] == 'gpu-box' and status['config_file'] == str(home_config()) and not status['shadowed']
    assert main(['unlink']) == 0
    assert 'unlinked' in capsys.readouterr().out and load_config(detect=False).linked is None
    assert main(['link', '--status']) == 0 and 'runs on this machine' in capsys.readouterr().out


def test_cli_link_needs_a_target_or_a_code(capsys):
    assert main(['link']) == 1 and 'SSH host' in capsys.readouterr().err
    assert main(['link', 'http://10.0.0.5:7860']) == 1 and '--code' in capsys.readouterr().err


def test_cli_link_by_code_then_doctor_reads_the_remote_report(gated, capsys):
    assert main(['link', gated.url, '--code', gated.gate.code, '--json']) == 0
    linked = json.loads(capsys.readouterr().out)
    assert linked['linked'] == 'url' and linked['url'] == gated.url and TOKEN not in json.dumps(linked)
    assert stat.S_IMODE(home_config().stat().st_mode) == 0o600
    config = load_config(detect=False)
    assert config.remote_url == gated.url and config.remote_token == TOKEN
    code = main(['doctor', '--json'])
    report = json.loads(capsys.readouterr().out)
    assert report['linked'] == gated.url and report['checks'][0]['name'] == 'link' and report['checks'][0]['status'] == 'ok'
    assert {check['name'] for check in report['checks']} >= {'comfyui', 'gpu', 'checkpoints', 'blender'} and code == (0 if report['ok'] else 1)
    assert main(['doctor']) in (0, 1) and f'paired with {gated.url}' in capsys.readouterr().out
    assert main(['link', '--status', '--json']) == 0 and json.loads(capsys.readouterr().out)['reachable'] is True


def test_cli_doctor_reports_a_stale_pairing(capsys):
    write_config_file({'remote_url': 'http://127.0.0.1:9', 'remote_token': 'old'})
    assert main(['doctor', '--json']) == 1
    report = json.loads(capsys.readouterr().out)
    assert report['ok'] is False and report['checks'][0]['name'] == 'link' and 'did not answer' in report['checks'][0]['detail']


def test_cli_generate_runs_on_the_linked_machine_and_copies_the_asset_back(monkeypatch, capsys, tmp_path):
    write_config_file({'remote_host': 'gpu-box', 'remote_bin': '/srv/venv/bin/foundry3d'})
    calls = []
    picture = tmp_path / 'my vase.png'
    picture.write_bytes(b'png')

    def fake_run(command, **options):
        calls.append((command, options))
        if 'cat >' in command[-1]:
            return SimpleNamespace(returncode=0, stdout=b'/home/me/.foundry3d/uploads/abc\n', stderr=b'')
        if command[0] == 'scp':
            return done(0)
        return done(0, json.dumps({'ok': True, 'glb_path': '/srv/assets/a-jug/a-jug.glb', 'out_dir': '/srv/assets/a-jug'}, indent=1) + '\n')
    monkeypatch.setattr(remote.subprocess, 'run', fake_run)
    assert main(['generate', '--image', str(picture), '--tris', '900', '--out', str(tmp_path / 'mine'), '--json']) == 0
    upload, run, copy = calls
    assert upload[1]['input'] == b'png' and "'my vase.png'" in upload[0][-1]
    assert run[0][-1] == "env FOUNDRY3D_REMOTE_CHILD=1 /srv/venv/bin/foundry3d generate --image '/home/me/.foundry3d/uploads/abc/my vase.png' --tris 900 --json"
    assert copy[0] == ['scp', '-rq', '-o', 'BatchMode=yes', 'gpu-box:/srv/assets/a-jug', str(tmp_path / 'mine')]
    result = json.loads(capsys.readouterr().out)
    assert result['glb_path'] == str(tmp_path / 'mine' / 'a-jug' / 'a-jug.glb')


def test_cli_setup_and_doctor_forward_unless_local(monkeypatch, capsys):
    write_config_file({'remote_host': 'gpu-box'})
    calls = []
    monkeypatch.setattr(remote.subprocess, 'run', lambda command, **options: calls.append(command) or done(4))
    assert main(['setup', '--dry-run']) == 4 and calls[-1][-1] == 'env FOUNDRY3D_REMOTE_CHILD=1 foundry3d setup --dry-run'
    assert main(['doctor', '--json', '--local']) == 1 and len(calls) == 1
    assert json.loads(capsys.readouterr().out)['checks'][0]['name'] == 'python packages'
    monkeypatch.setenv('FOUNDRY3D_REMOTE_CHILD', '1')
    assert main(['doctor', '--json']) == 1 and len(calls) == 1


def test_cli_serve_picks_tunnel_proxy_or_local(monkeypatch, capsys):
    import foundry3d.web.server
    seen = []
    monkeypatch.setattr(remote, 'serve_via_ssh', lambda config, host, port: seen.append(('ssh', config.remote_host, host, port)) or 0)
    monkeypatch.setattr(remote, 'serve_via_proxy', lambda config, host, port: seen.append(('url', config.remote_url, host, port)) or 0)
    monkeypatch.setattr(foundry3d.web.server, 'serve', lambda config, host, port, pair=False: seen.append(('local', pair, host, port)) or 0)
    monkeypatch.setattr(foundry3d.setup_models, 'local_gpus', lambda: None)
    write_config_file({'remote_host': 'gpu-box'})
    assert main(['serve', '--port', '7999']) == 0 and seen[-1] == ('ssh', 'gpu-box', '127.0.0.1', 7999)
    assert main(['serve', '--local']) == 0 and seen[-1] == ('local', False, '127.0.0.1', 7860)
    assert 'tip: no local GPU found' in capsys.readouterr().err
    assert main(['serve', '--pair']) == 0 and seen[-1] == ('local', True, '127.0.0.1', 7860)
    write_config_file({'remote_url': 'http://10.0.0.5:7860', 'remote_token': 't'}, remove=('remote_host',))
    assert main(['serve']) == 0 and seen[-1] == ('url', 'http://10.0.0.5:7860', '127.0.0.1', 7860)


def test_the_pairing_banner(monkeypatch):
    from foundry3d.web import server as web
    monkeypatch.setattr(web, 'lan_address', lambda: '10.0.0.5')
    gate = PairingGate(token=TOKEN)
    banner = web.pairing_banner('0.0.0.0', 7860, gate).splitlines()
    assert banner[0] == 'foundry3d  http://10.0.0.5:7860'
    assert banner[1] == f'pair code  {gate.code}  (valid 10m)'
    assert banner[2] == f'connect    foundry3d link http://10.0.0.5:7860 --code {gate.code}'
