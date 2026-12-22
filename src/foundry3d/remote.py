from __future__ import annotations

import contextlib
import hashlib
import json
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import REMOTE_KEYS, REMOTE_PORT, Config, default_config_path, find_config_file, render_toml, split_config_table, write_config_file
from .errors import FoundryError
from .setup_models import pick_best_gpu

SSH_OPTIONS = ('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10')
TUNNEL_OPTIONS = ('-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3')
UNIT = 'foundry3d-studio'
PORT_HELD = 'foundry3d-port-held'
REMOTE_CHILD = 'FOUNDRY3D_REMOTE_CHILD'
REMOTE_HOME = '~/.foundry3d'
START_WAIT = 20.0
TUNNEL_WAIT = 10.0
CHUNK = 1 << 16
PROXY_TIMEOUT = 120
FORWARDED_REQUEST_HEADERS = ('Content-Type', 'Accept', 'Last-Event-ID')
FORWARDED_RESPONSE_HEADERS = ('Content-Type', 'Content-Length', 'Content-Disposition', 'Cache-Control', 'X-Content-Type-Options', 'X-Accel-Buffering', 'Location')
PACKAGE_ROOT = Path(__file__).resolve().parents[2]

PROBE = r"""
import glob, json, os, re, shutil, socket, subprocess, sys, urllib.error, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
home = os.path.expanduser('~')
def order(text):
    return [(0, int(part), '') if part.isdigit() else (1, 0, part) for part in re.split(r'(\d+)', text)]
def matches(patterns):
    found = []
    for pattern in patterns:
        for match in sorted(set(glob.glob(os.path.expanduser(pattern))), key=order, reverse=True):
            if match not in found:
                found.append(match)
    return found
def runnable(path):
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)
def first(patterns, test):
    for match in matches(patterns):
        if test(match):
            return os.path.abspath(match)
    return None
def run(command, timeout=20):
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=timeout)
        return done.returncode, done.stdout
    except (OSError, subprocess.SubprocessError):
        return None, ''
def comfy_root(path):
    for candidate in (path, os.path.join(path, 'ComfyUI')):
        if os.path.isfile(os.path.join(candidate, 'main.py')) and os.path.isdir(os.path.join(candidate, 'comfy')):
            return os.path.abspath(candidate)
    return None
def plain(value):
    return value if isinstance(value, (str, int, float, bool)) or value is None else [plain(item) for item in value] if isinstance(value, list) else {key: plain(item) for key, item in value.items()} if isinstance(value, dict) else str(value)
READ_TOML = "import json, sys\ntry:\n    import tomllib as toml\nexcept ImportError:\n    import tomli as toml\nprint(json.dumps(toml.load(open(sys.argv[1], 'rb')), default=str))"
def read_toml(path, python):
    try:
        try:
            import tomllib as toml
        except ImportError:
            import tomli as toml
        with open(path, 'rb') as handle:
            return plain(toml.load(handle))
    except ImportError:
        pass
    except Exception:
        return None
    if python:
        code, out = run([python, '-c', READ_TOML, path])
        if code == 0:
            try:
                return json.loads(out)
            except ValueError:
                return None
    return None
gpus = []
if shutil.which('nvidia-smi'):
    code, out = run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free', '--format=csv,noheader,nounits'])
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) == 4 and parts[0].isdigit() and parts[2].isdigit():
            gpus.append({'index': int(parts[0]), 'name': parts[1], 'total_gb': round(int(parts[2]) / 1024, 1), 'free_gb': round(int(parts[3]) / 1024, 1) if parts[3].isdigit() else None})
comfyui_dir = None
for candidate in matches(['~/ComfyUI', '~/.foundry3d/ComfyUI', '/opt/*/comfyui/ComfyUI', '/opt/comfyui/ComfyUI', '/opt/ComfyUI', '/opt/*/ComfyUI', '/srv/comfyui/ComfyUI']):
    comfyui_dir = comfy_root(candidate)
    if comfyui_dir:
        break
comfyui_python = None
if comfyui_dir:
    for relative in ('venv/bin/python', '../venv/bin/python', '.venv/bin/python', '../.venv/bin/python'):
        candidate = os.path.normpath(os.path.join(comfyui_dir, relative))
        if runnable(candidate):
            comfyui_python = candidate
            break
blender = shutil.which('blender') or first(['~/blender*/blender', '/opt/blender*/blender', '/opt/*/blender*/blender', '/opt/*/*/blender*/blender'], runnable)
bin_patterns = ['~/.foundry3d/venv/bin/foundry3d', '~/.local/bin/foundry3d', '/opt/*/comfyui/venv/bin/foundry3d', '/opt/*/foundry3d/.venv/bin/foundry3d', '/opt/*/foundry3d/venv/bin/foundry3d', '~/foundry3d/.venv/bin/foundry3d']
if comfyui_python:
    bin_patterns.insert(0, os.path.join(os.path.dirname(comfyui_python), 'foundry3d'))
foundry3d_bin = shutil.which('foundry3d') or first(bin_patterns, runnable)
foundry3d_python = foundry3d_version = package = None
if foundry3d_bin:
    try:
        with open(foundry3d_bin) as handle:
            head = handle.readline()
        words = head[2:].split() if head.startswith('#!') else []
    except (OSError, UnicodeDecodeError):
        words = []
    if words and os.path.basename(words[0]) == 'env' and len(words) > 1:
        words = [shutil.which(words[1]) or words[1]]
    if words and runnable(words[0]):
        foundry3d_python = words[0]
        code, out = run([foundry3d_python, '-c', 'import foundry3d, os; print(os.path.dirname(os.path.abspath(foundry3d.__file__)))'])
        package = out.strip() if code == 0 and out.strip() else None
    code, out = run([foundry3d_bin, '--version'])
    foundry3d_version = out.strip() or None
editable = bool(package) and 'site-packages' not in package and 'dist-packages' not in package
foundry3d_root = None
if editable:
    parent = os.path.dirname(package)
    foundry3d_root = os.path.dirname(parent) if os.path.basename(parent) == 'src' else parent
if not foundry3d_root:
    foundry3d_root = first(['/opt/*/foundry3d'], lambda path: os.path.isfile(os.path.join(path, 'pyproject.toml'))) or os.path.join(home, '.foundry3d')
config_path = os.path.join(home, '.foundry3d', 'foundry3d.toml')
config_doc, config_state = {}, 'missing'
if os.path.isfile(config_path):
    config_doc = read_toml(config_path, foundry3d_python)
    config_state = 'unreadable' if config_doc is None else 'read'
    config_doc = config_doc or {}
settings = config_doc.get('foundry3d', config_doc) if isinstance(config_doc.get('foundry3d', config_doc), dict) else {}
def folder(key, name):
    if settings.get(key):
        return os.path.expanduser(str(settings[key]))
    inside = os.path.join(foundry3d_root, name)
    return inside if os.path.isdir(inside) else os.path.join(home, '.foundry3d', name)
server_up = port_busy = False
try:
    with urllib.request.urlopen('http://127.0.0.1:%d/api/presets' % port, timeout=3) as response:
        server_up = 'materials' in json.loads(response.read() or b'{}')
        port_busy = True
except urllib.error.HTTPError:
    port_busy = True
except Exception:
    pass
has_systemd_user = bool(shutil.which('systemd-run') and shutil.which('systemctl')) and run(['systemctl', '--user', 'show-environment'])[0] == 0
user = os.environ.get('USER') or os.environ.get('LOGNAME') or ''
linger = bool(user) and os.path.exists('/var/lib/systemd/linger/' + user)
print(json.dumps({
    'hostname': socket.gethostname(), 'python': sys.executable, 'gpus': gpus,
    'comfyui_dir': comfyui_dir, 'comfyui_python': comfyui_python, 'blender': blender,
    'foundry3d_bin': foundry3d_bin, 'foundry3d_python': foundry3d_python, 'foundry3d_version': foundry3d_version, 'foundry3d_package': package, 'editable': editable,
    'foundry3d_root': foundry3d_root, 'assets_dir': folder('output_dir', 'assets'), 'cache_dir': folder('cache_dir', 'cache'),
    'config_path': config_path, 'config_state': config_state, 'config': config_doc,
    'server_up': server_up, 'port_busy': port_busy, 'has_systemd_user': has_systemd_user, 'linger': linger,
}))
"""

POLL = r"""
import json, sys, time, urllib.request
port, patience = int(sys.argv[1]), float(sys.argv[2])
deadline = time.time() + patience
while time.time() < deadline:
    try:
        with urllib.request.urlopen('http://127.0.0.1:%d/api/presets' % port, timeout=2) as response:
            if 'materials' in json.loads(response.read() or b'{}'):
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.5)
sys.exit(1)
"""


def remote_python(script: str, *arguments) -> str:
    words = ' '.join(shlex.quote(str(argument)) for argument in arguments)
    return f'"$(command -v python3 || command -v python)" -c {shlex.quote(script)} {words}'.rstrip()


def ssh(host: str, command: str, runner=None, timeout: float = 90, data: str | None = None):
    runner = runner or subprocess.run
    try:
        return runner(['ssh', *SSH_OPTIONS, host, command], input=data, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise FoundryError('the `ssh` client is not installed on this machine') from None
    except subprocess.TimeoutExpired:
        raise FoundryError(f'{host} did not answer over SSH within {timeout:.0f}s') from None


def unreachable(host: str, done) -> FoundryError:
    detail = (done.stderr or '').strip().splitlines()
    return FoundryError(
        f"could not reach {host} over SSH: {detail[-1] if detail else f'exit code {done.returncode}'}. "
        f'Check that `ssh {host}` logs in without a password prompt (a key in ssh-agent or ~/.ssh/config) and that the host is reachable.'
    )


def last_json(text: str) -> dict | None:
    for line in reversed((text or '').strip().splitlines()):
        line = line.strip()
        if line.startswith('{'):
            with contextlib.suppress(ValueError):
                return json.loads(line)
    return None


def probe_ssh(host: str, port: int = REMOTE_PORT, runner=None) -> dict:
    done = ssh(host, remote_python(PROBE, port), runner)
    if done.returncode == 255:
        raise unreachable(host, done)
    found = last_json(done.stdout)
    if done.returncode != 0 or found is None:
        detail = (done.stderr or done.stdout or '').strip()[-800:]
        raise FoundryError(f'probing {host} failed (is python3 installed there?): {detail or f"exit code {done.returncode}"}')
    found['best_gpu'] = pick_best_gpu(found.get('gpus'))
    found['host'], found['port'] = host, port
    return found


def chosen_gpu(probe: dict, gpu) -> str | None:
    if gpu not in (None, '', 'auto'):
        return str(gpu).strip()
    best = probe.get('best_gpu')
    return str(best['index']) if best and 'index' in best else None


def remote_config_text(probe: dict, gpu=None) -> str | None:
    if probe.get('config_state') == 'unreadable':
        return None
    settings, others = split_config_table(probe.get('config') or {})
    detected = {
        'comfyui_dir': probe.get('comfyui_dir'), 'comfyui_python': probe.get('comfyui_python'), 'blender': probe.get('blender'),
        'output_dir': probe.get('assets_dir'), 'cache_dir': probe.get('cache_dir'),
    }
    fill = {key: value for key, value in detected.items() if value and key not in settings}
    if gpu not in (None, '', 'auto') and str(settings.get('gpu')) != str(gpu):
        fill['gpu'] = str(gpu)
    if not fill:
        return None
    return render_toml({**settings, **fill}, others)


def start_script(probe: dict, port: int, gpu: str | None, wait: float, write_config: bool) -> str:
    binary = probe['foundry3d_bin']
    serve = [binary, 'serve', '--host', '127.0.0.1', '--port', str(port)]
    if probe.get('assets_dir'):
        serve += ['--out', probe['assets_dir']]
    env = {REMOTE_CHILD: '1'}
    if gpu is not None:
        env.update({'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': gpu, 'FOUNDRY3D_GPU': gpu})
    home = REMOTE_HOME
    steps = [f'mkdir -p {home}']
    if write_config:
        steps.append(f'cat > {home}/.foundry3d.toml.part && mv {home}/.foundry3d.toml.part {home}/foundry3d.toml')
    steps.append(f'{{ old=$(cat {home}/studio.pid 2>/dev/null); [ -n "$old" ] && grep -qa serve "/proc/$old/cmdline" 2>/dev/null && kill "$old" >/dev/null 2>&1 && sleep 1; rm -f {home}/studio.pid; }}')
    if probe.get('has_systemd_user'):
        steps.append(f'{{ systemctl --user stop {UNIT} >/dev/null 2>&1; systemctl --user reset-failed {UNIT} >/dev/null 2>&1; }}')
    if probe.get('server_up'):
        steps.append(f'{{ if {remote_python(POLL, port, 1)}; then echo {PORT_HELD}; exit 4; fi; }}')
    nohup = f'cd ~ && {{ env {" ".join(shlex.quote(f"{key}={value}") for key, value in env.items())} nohup setsid {shlex.join(serve)} > {home}/studio.log 2>&1 < /dev/null & echo $! > {home}/studio.pid; }} && echo foundry3d-mode=nohup'
    if probe.get('has_systemd_user'):
        setenv = ' '.join(shlex.quote(f'--setenv={key}={value}') for key, value in env.items())
        systemd = (
            f'cd ~ && systemd-run --user --quiet --collect --same-dir --unit={UNIT} {setenv} {shlex.join(serve)} && echo foundry3d-mode=systemd'
        )
        lingering = '{ [ -e "/var/lib/systemd/linger/$(id -un)" ] || loginctl enable-linger >/dev/null 2>&1; }'
        steps.append(f'if {lingering}; then {systemd}; else {nohup}; fi')
    else:
        steps.append(nohup)
    logs = f'{{ journalctl --user -u {UNIT} -n 30 --no-pager 2>/dev/null; tail -n 30 {home}/studio.log 2>/dev/null; }}'
    steps.append(f'{{ {remote_python(POLL, port, wait)} || {{ echo foundry3d-start-failed; {logs}; exit 3; }}; }}')
    return ' ; '.join(steps[:1]) + ' && ' + ' ; '.join(steps[1:])


def ensure_remote_server(host: str, probe: dict, port: int = REMOTE_PORT, gpu=None, restart: bool = False, runner=None, wait: float = START_WAIT) -> dict:
    if probe.get('server_up') and not restart:
        return {'started': False, 'running': True, 'mode': 'existing', 'gpu': None, 'config_written': False}
    if probe.get('port_busy') and not probe.get('server_up') and not restart:
        raise FoundryError(f'port {port} on {host} is taken by something that is not a foundry3d studio; pick another with --port')
    if not probe.get('foundry3d_bin'):
        raise FoundryError(
            f'foundry3d is not installed on {host}. Install it there next to ComfyUI, for example '
            f'`ssh {host} "python3 -m venv ~/.foundry3d/venv && ~/.foundry3d/venv/bin/pip install foundry3d"` '
            f'(or `pip install -e` a checkout), then run `foundry3d link {host}` again.'
        )
    index = chosen_gpu(probe, gpu)
    config_text = remote_config_text(probe, gpu)
    done = ssh(host, start_script(probe, port, index, wait, config_text is not None), runner, timeout=wait + 60, data=config_text or '')
    if done.returncode == 255:
        raise unreachable(host, done)
    output = done.stdout or ''
    if PORT_HELD in output:
        raise FoundryError(f'a studio that `foundry3d link` did not start holds port {port} on {host}; stop it there, or link with another --port')
    mode = 'systemd' if 'foundry3d-mode=systemd' in output else 'nohup' if 'foundry3d-mode=nohup' in output else None
    if done.returncode != 0:
        tail = output.split('foundry3d-start-failed', 1)[-1].strip()[-2000:] or (done.stderr or '').strip()[-2000:]
        raise FoundryError(f'the studio on {host} did not come up within {wait:.0f}s{":" if tail else ""}\n{tail}'.rstrip())
    return {'started': True, 'running': True, 'mode': mode, 'gpu': index, 'config_written': config_text is not None}


def local_checkout() -> Path:
    if not (PACKAGE_ROOT / 'pyproject.toml').is_file() or not (PACKAGE_ROOT / 'src' / 'foundry3d').is_dir():
        raise FoundryError('--sync needs foundry3d installed from a source checkout on this machine (pip install -e .)')
    return PACKAGE_ROOT


def sync_to_remote(host: str, local_root: Path, remote_root: str, runner=None) -> None:
    runner = runner or subprocess.run
    command = ['rsync', '-a', '--exclude=__pycache__', '--exclude=.claude', '-e', 'ssh -o BatchMode=yes', f'{Path(local_root)}/src/', f'{host}:{remote_root}/src/']
    try:
        done = runner(command, capture_output=True, text=True, timeout=300)
    except FileNotFoundError:
        raise FoundryError('--sync needs rsync installed on this machine') from None
    if done.returncode != 0:
        raise FoundryError(f'syncing src/ to {host}:{remote_root} failed: {(done.stderr or "").strip()[-800:]}')


def normalize_url(url: str, port: int = REMOTE_PORT) -> str:
    text = str(url).strip()
    if '://' not in text:
        text = f'http://{text}'
    parsed = urllib.parse.urlparse(text)
    if not parsed.hostname:
        raise FoundryError(f'{url!r} is not a URL or host:port')
    if parsed.port is None and '://' not in str(url):
        parsed = parsed._replace(netloc=f'{parsed.netloc}:{port}')
    return urllib.parse.urlunparse(parsed._replace(path=parsed.path.rstrip('/'), params='', query='', fragment=''))


def pair_direct(url: str, code: str, opener=urllib.request.urlopen, port: int = REMOTE_PORT) -> dict:
    base = normalize_url(url, port)
    request = urllib.request.Request(f'{base}/api/pair', data=json.dumps({'code': str(code).strip()}).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with opener(request, timeout=15) as response:
            reply = json.loads(response.read() or b'{}')
    except urllib.error.HTTPError as refusal:
        if refusal.code in (401, 403, 410):
            raise FoundryError(f'{base} refused the pairing code (wrong, already used or expired). Run `foundry3d serve --pair` on the GPU machine for a fresh one.') from None
        if refusal.code == 404:
            raise FoundryError(f'{base} is not accepting pairing; start it with `foundry3d serve --pair`') from None
        raise FoundryError(f'{base} answered {refusal.code} to the pairing request') from None
    except (urllib.error.URLError, OSError) as problem:
        raise FoundryError(f'could not reach {base}: {getattr(problem, "reason", problem)}') from None
    except ValueError:
        raise FoundryError(f'{base} did not answer like a foundry3d studio') from None
    if not reply.get('token'):
        raise FoundryError(f'{base} did not hand out a token')
    return {'url': base, 'token': reply['token'], 'hostname': reply.get('hostname'), 'gpu': reply.get('gpu')}


def link_ssh(host: str, port: int = REMOTE_PORT, gpu=None, sync: bool = False, restart: bool = False, config_path: Path | None = None, runner=None, log=None) -> dict:
    log = log or (lambda text: None)
    log(f'probing {host}')
    probe = probe_ssh(host, port, runner)
    if sync:
        if not probe.get('editable') or not probe.get('foundry3d_root'):
            raise FoundryError(f'--sync needs foundry3d on {host} installed from a checkout (pip install -e); found {probe.get("foundry3d_package") or "no foundry3d"}')
        log(f"syncing src/ to {host}:{probe['foundry3d_root']}")
        sync_to_remote(host, local_checkout(), probe['foundry3d_root'], runner)
        restart = True
    if restart or not probe.get('server_up'):
        log(f'starting the studio on {host}')
    server = ensure_remote_server(host, probe, port, gpu, restart, runner)
    path = write_config_file(
        {'remote_host': host, 'remote_port': port, 'remote_dir': probe.get('foundry3d_root'), 'remote_bin': probe.get('foundry3d_bin')},
        config_path, remove=('remote_url', 'remote_token'),
    )
    return {'linked': 'ssh', 'host': host, 'port': port, 'probe': probe, 'server': server, 'config': str(path)}


def link_url(url: str, code: str, config_path: Path | None = None, opener=urllib.request.urlopen, port: int = REMOTE_PORT) -> dict:
    paired = pair_direct(url, code, opener, port)
    path = write_config_file({'remote_url': paired['url'], 'remote_token': paired['token']}, config_path, remove=('remote_host', 'remote_bin', 'remote_dir', 'remote_port'))
    return {'linked': 'url', 'url': paired['url'], 'hostname': paired['hostname'], 'gpu': paired['gpu'], 'config': str(path)}


def unlink(config_path: Path | None = None) -> Path:
    return write_config_file({}, config_path, remove=REMOTE_KEYS)


def connect_host(host: str) -> str:
    return '127.0.0.1' if host in ('', '0.0.0.0') else '::1' if host == '::' else host


def http_host(host: str) -> str:
    return f'[{host}]' if ':' in host else host


def port_serving_foundry(host: str, port: int, token: str | None = None, opener=urllib.request.urlopen, timeout: float = 1.5) -> bool:
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    request = urllib.request.Request(f'http://{http_host(connect_host(host))}:{port}/api/presets', headers=headers)
    try:
        with opener(request, timeout=timeout) as response:
            return 'materials' in json.loads(response.read() or b'{}')
    except (OSError, ValueError):
        return False


def say(text: str, stream=None):
    print(text, file=stream or sys.stderr, flush=True)


def serve_via_ssh(config: Config, local_host: str = '127.0.0.1', local_port: int = REMOTE_PORT, runner=None, popen=None, wait: float = TUNNEL_WAIT, sleep=time.sleep) -> int:
    runner = runner or subprocess.run
    popen = popen or subprocess.Popen
    host, remote_port = config.remote_host, config.remote_port
    shown = f'http://{http_host(connect_host(local_host))}:{local_port}'
    if port_serving_foundry(local_host, local_port):
        say(f'foundry3d  {shown}  is already live (via {host})')
        return 0
    probe = probe_ssh(host, remote_port, runner)
    if not probe.get('server_up'):
        say(f'starting the studio on {host}')
        ensure_remote_server(host, probe, remote_port, runner=runner)
    command = ['ssh', '-N', *TUNNEL_OPTIONS, '-L', f'{local_host}:{local_port}:127.0.0.1:{remote_port}', host]
    try:
        tunnel = popen(command, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise FoundryError('the `ssh` client is not installed on this machine') from None
    try:
        deadline = time.monotonic() + wait
        while not port_serving_foundry(local_host, local_port):
            if tunnel.poll() is not None:
                raise FoundryError(f'the SSH tunnel to {host} closed (exit {tunnel.returncode}); is {local_host}:{local_port} already taken here? Try --port.')
            if time.monotonic() > deadline:
                raise FoundryError(f'the studio on {host} did not answer through the tunnel within {wait:.0f}s')
            sleep(0.2)
        say(f'foundry3d  {shown}  (linked to {host})')
        try:
            code = tunnel.wait()
        except KeyboardInterrupt:
            return 0
        if code not in (0, None):
            say(f'the SSH tunnel to {host} closed (exit {code})')
            return 1
        return 0
    finally:
        if tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(5)
            except subprocess.TimeoutExpired:
                tunnel.kill()


def make_proxy_server(remote_url: str, token: str | None, host: str = '127.0.0.1', port: int = REMOTE_PORT, opener=urllib.request.urlopen) -> ThreadingHTTPServer:
    upstream = str(remote_url).rstrip('/')

    class Proxy(BaseHTTPRequestHandler):
        server_version = 'foundry3d-link'

        def log_message(self, pattern, *args):
            return

        def send_problem(self, status: int, message: str):
            body = json.dumps({'error': message}).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def forward(self):
            if self.command == 'POST':
                origin = self.headers.get('Origin')
                if origin and urllib.parse.urlparse(origin).netloc != self.headers.get('Host'):
                    return self.send_problem(403, 'cross-site requests are refused')
            length = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(length) if length > 0 else (b'' if self.command == 'POST' else None)
            headers = {name: self.headers[name] for name in FORWARDED_REQUEST_HEADERS if self.headers.get(name)}
            if token:
                headers['Authorization'] = f'Bearer {token}'
            request = urllib.request.Request(upstream + self.path, data=body, headers=headers, method=self.command)
            try:
                response = opener(request, timeout=PROXY_TIMEOUT)
            except urllib.error.HTTPError as refusal:
                response = refusal
            except (urllib.error.URLError, OSError) as problem:
                return self.send_problem(502, f'the GPU machine at {upstream} did not answer: {getattr(problem, "reason", problem)}')
            with contextlib.closing(response):
                self.relay(response)

        def relay(self, response):
            self.send_response(getattr(response, 'status', None) or response.getcode())
            for name in FORWARDED_RESPONSE_HEADERS:
                value = response.headers.get(name)
                if value:
                    self.send_header(name, value)
            self.end_headers()
            if self.command == 'HEAD':
                return
            read = getattr(response, 'read1', None) or response.read
            try:
                while True:
                    chunk = read(CHUNK)
                    if not chunk:
                        return
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except OSError:
                return

        def do_GET(self):
            self.forward()

        def do_HEAD(self):
            self.forward()

        def do_POST(self):
            self.forward()

    server = ThreadingHTTPServer((host, port), Proxy)
    server.daemon_threads = True
    return server


def remote_get(config: Config, path: str, opener=urllib.request.urlopen, timeout: float = PROXY_TIMEOUT) -> dict:
    headers = {'Authorization': f'Bearer {config.remote_token}'} if config.remote_token else {}
    request = urllib.request.Request(f'{config.remote_url}{path}', headers=headers)
    try:
        with opener(request, timeout=timeout) as response:
            return json.loads(response.read() or b'{}')
    except urllib.error.HTTPError as refusal:
        if refusal.code == 401:
            raise FoundryError(f'{config.remote_url} refused the saved token; pair again with `foundry3d link {config.remote_url} --code XXXX-XXXX`') from None
        raise FoundryError(f'{config.remote_url}{path} answered {refusal.code}') from None
    except (urllib.error.URLError, OSError) as problem:
        raise FoundryError(f'the GPU machine at {config.remote_url} did not answer: {getattr(problem, "reason", problem)}') from None
    except ValueError:
        raise FoundryError(f'{config.remote_url} did not answer like a foundry3d studio') from None


def serve_via_proxy(config: Config, local_host: str = '127.0.0.1', local_port: int = REMOTE_PORT, opener=urllib.request.urlopen) -> int:
    shown = f'http://{http_host(connect_host(local_host))}:{local_port}'
    if port_serving_foundry(local_host, local_port):
        say(f'foundry3d  {shown}  is already live (via {config.remote_url})')
        return 0
    remote_get(config, '/api/presets', opener, timeout=15)
    server = make_proxy_server(config.remote_url, config.remote_token, local_host, local_port, opener)
    say(f'foundry3d  {shown}  (linked to {config.remote_url})')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def link_status(config: Config, opener=urllib.request.urlopen, local_port: int = REMOTE_PORT) -> dict:
    active, target = find_config_file(), default_config_path()
    report = {
        'linked': config.linked, 'remote_host': config.remote_host, 'remote_port': config.remote_port if config.remote_host else None,
        'remote_bin': config.remote_bin, 'remote_dir': config.remote_dir, 'remote_url': config.remote_url, 'token': bool(config.remote_token),
        'config_file': str(active) if active else None, 'link_file': str(target),
        'shadowed': bool(active) and Path(active).expanduser().resolve() != Path(target).expanduser().resolve(),
        'local_studio': port_serving_foundry('127.0.0.1', local_port),
    }
    if config.remote_url:
        try:
            report['reachable'] = 'materials' in remote_get(config, '/api/presets', opener, timeout=3)
        except FoundryError:
            report['reachable'] = False
    return report


def option_value(argv: list[str], name: str) -> str | None:
    for position, word in enumerate(argv):
        if word == name and position + 1 < len(argv):
            return argv[position + 1]
        if word.startswith(f'{name}='):
            return word.split('=', 1)[1]
    return None


def without(argv: list[str], flags: tuple[str, ...] = (), options: tuple[str, ...] = ()) -> list[str]:
    kept, skip = [], False
    for word in argv:
        if skip:
            skip = False
        elif word in options:
            skip = True
        elif word in flags or any(word.startswith(f'{name}=') for name in options):
            continue
        else:
            kept.append(word)
    return kept


def replace_option(argv: list[str], name: str, value: str) -> list[str]:
    changed, swap = [], False
    for word in argv:
        if swap:
            changed.append(value)
            swap = False
        elif word == name:
            changed.append(word)
            swap = True
        elif word.startswith(f'{name}='):
            changed.append(f'{name}={value}')
        else:
            changed.append(word)
    return changed


def forwarded_command(config: Config, words: list[str]) -> list[str]:
    binary = config.remote_bin or 'foundry3d'
    return ['ssh', *SSH_OPTIONS, config.remote_host, f'env {REMOTE_CHILD}=1 {shlex.join([binary, *words])}']


def upload_image(config: Config, image: Path, runner=None) -> str:
    runner = runner or subprocess.run
    data = Path(image).read_bytes()
    folder = f'{REMOTE_HOME}/uploads/{hashlib.sha1(data).hexdigest()[:12]}'
    name = Path(image).name
    command = ['ssh', *SSH_OPTIONS, config.remote_host, f'mkdir -p {folder} && cat > {folder}/{shlex.quote(name)} && cd {folder} && pwd']
    done = runner(command, input=data, capture_output=True, timeout=300)
    if done.returncode != 0:
        raise FoundryError(f'could not copy {image} to {config.remote_host}: {(done.stderr or b"").decode(errors="replace").strip()[-400:]}')
    remote = done.stdout.decode(errors='replace').strip().splitlines()
    return f'{remote[-1]}/{name}' if remote else f'{folder}/{name}'


def remote_asset_folder(output: str) -> str | None:
    with contextlib.suppress(ValueError):
        found = json.loads(output)
        return str(Path(found['glb_path']).parent) if isinstance(found, dict) and found.get('glb_path') else None
    for line in output.splitlines():
        label, _, value = line.partition(' ')
        if label == 'asset' and value.strip():
            return str(Path(value.strip()).parent)
    return None


def run_over_ssh(config: Config, argv: list[str], runner=None) -> int:
    runner = runner or subprocess.run
    words = without(argv, flags=('--local',), options=('--remote-cmd',))
    command = forwarded_command(config, words)
    print(f'running on {config.remote_host}: {shlex.join([config.remote_bin or "foundry3d", *words])}', file=sys.stderr, flush=True)
    return runner(command).returncode


def generate_over_ssh(config: Config, argv: list[str], quiet: bool = False, runner=None) -> int:
    runner = runner or subprocess.run
    words = without(argv, flags=('--local',), options=('--remote-cmd', '--out'))
    destination = Path(option_value(argv, '--out') or config.output_dir).expanduser()
    image = option_value(words, '--image')
    if image and Path(image).expanduser().is_file():
        words = replace_option(words, '--image', upload_image(config, Path(image).expanduser(), runner))
    if not quiet:
        print(f'running on {config.remote_host}', file=sys.stderr, flush=True)
    done = runner(forwarded_command(config, words), stdout=subprocess.PIPE, text=True)
    output = done.stdout or ''
    folder = remote_asset_folder(output) if done.returncode == 0 else None
    if folder:
        destination.mkdir(parents=True, exist_ok=True)
        copied = runner(['scp', '-rq', '-o', 'BatchMode=yes', f'{config.remote_host}:{folder}', str(destination)], capture_output=True, text=True)
        if copied.returncode == 0:
            output = output.replace(folder, str(destination / Path(folder).name))
        elif not quiet:
            print(f'could not copy the asset back ({(copied.stderr or "").strip()[-300:]}); it is on {config.remote_host} at {folder}', file=sys.stderr, flush=True)
    sys.stdout.write(output)
    sys.stdout.flush()
    return done.returncode
