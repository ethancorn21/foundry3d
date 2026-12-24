from __future__ import annotations

import base64
import contextlib
import json
import os
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from .config import Config
from .errors import ComfyError, ConfigError

START_TIMEOUT = 300
RUN_TIMEOUT = 3600
POLL = 1.0
IDLE_CHECK = 15.0
PRESSURE_FREE_MB = 4096
SMI = 'nvidia-smi'
SMI_TIMEOUT = 15
NODE_PACK = Path(__file__).parent / 'comfy_nodes'


class ProgressSocket(threading.Thread):
    def __init__(self, url: str, client_id: str, on_message):
        super().__init__(daemon=True)
        parsed = urllib.parse.urlparse(url)
        self.host, self.port = parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80)
        self.secure = parsed.scheme == 'https'
        self.path = f'{parsed.path.rstrip("/")}/ws?clientId={client_id}'
        self.on_message = on_message
        self.sock = None
        self.closed = threading.Event()

    def connect(self) -> bool:
        try:
            sock = socket.create_connection((self.host, self.port), timeout=10)
            if self.secure:
                import ssl
                sock = ssl.create_default_context().wrap_socket(sock, server_hostname=self.host)
            key = base64.b64encode(os.urandom(16)).decode()
            sock.sendall(f'GET {self.path} HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode())
            head = b''
            while b'\r\n\r\n' not in head:
                chunk = sock.recv(1)
                if not chunk:
                    return False
                head += chunk
            if b' 101 ' not in head.split(b'\r\n', 1)[0]:
                return False
            sock.settimeout(None)
            self.sock = sock
            return True
        except OSError:
            return False

    def _read(self, count: int) -> bytes:
        data = b''
        while len(data) < count:
            chunk = self.sock.recv(count - len(data))
            if not chunk:
                raise OSError('socket closed')
            data += chunk
        return data

    def _send(self, opcode: int, payload: bytes = b''):
        mask = os.urandom(4)
        head = bytes([0x80 | opcode, 0x80 | len(payload)]) if len(payload) < 126 else bytes([0x80 | opcode, 0x80 | 126]) + struct.pack('>H', len(payload))
        self.sock.sendall(head + mask + bytes(b ^ mask[k % 4] for k, b in enumerate(payload)))

    def run(self):
        try:
            while not self.closed.is_set():
                first, second = self._read(2)
                opcode, size = first & 0x0F, second & 0x7F
                if size == 126:
                    size = struct.unpack('>H', self._read(2))[0]
                elif size == 127:
                    size = struct.unpack('>Q', self._read(8))[0]
                payload = self._read(size)
                if opcode == 0x9:
                    self._send(0xA, payload[:125])
                elif opcode == 0x8:
                    return
                elif opcode == 0x1:
                    with contextlib.suppress(ValueError):
                        self.on_message(json.loads(payload.decode('utf-8', 'replace')))
        except (OSError, struct.error):
            return

    def close(self):
        self.closed.set()
        if self.sock:
            with contextlib.suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                self.sock.close()


class ComfyClient:
    def __init__(self, url: str, alive=None, output_dir: Path | None = None):
        self.url = url.rstrip('/')
        self.alive = alive or (lambda: None)
        self.output_dir = output_dir

    def request(self, path: str, body=None, headers=None, timeout=60, raw=False):
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data, headers=headers or ({'Content-Type': 'application/json'} if body is not None else {}))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
        return payload if raw else json.loads(payload or b'{}')

    def system_stats(self) -> dict:
        return self.request('/system_stats', timeout=15)

    def object_info(self) -> dict:
        return self.request('/object_info', timeout=120)

    def installed(self, classes) -> set[str]:
        found = set()
        for name in classes:
            with contextlib.suppress(OSError, ValueError):
                if name in self.request(f'/object_info/{urllib.parse.quote(name)}', timeout=30):
                    found.add(name)
        return found

    def upload_image(self, path: Path, name: str | None = None) -> str:
        boundary = uuid.uuid4().hex
        name = name or Path(path).name
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n'.encode(),
            Path(path).read_bytes(),
            f'\r\n--{boundary}--\r\n'.encode(),
        ]
        reply = self.request('/upload/image', b''.join(parts), {'Content-Type': f'multipart/form-data; boundary={boundary}'}, timeout=120)
        folder = reply.get('subfolder') or ''
        return f"{folder}/{reply['name']}" if folder else reply['name']

    def view(self, item: dict) -> bytes:
        query = urllib.parse.urlencode({'filename': item['filename'], 'subfolder': item.get('subfolder', ''), 'type': item.get('type', 'output')})
        try:
            return self.request(f'/view?{query}', timeout=600, raw=True)
        except urllib.error.HTTPError:
            if not self.output_dir:
                raise
            return (self.output_dir / item.get('subfolder', '') / item['filename']).read_bytes()

    def run(self, graph: dict, on_node=None, timeout: float = RUN_TIMEOUT, on_output=None) -> dict:
        client_id = uuid.uuid4().hex
        state = {'prompt': None, 'error': None}

        def heard(message):
            data = message.get('data') or {}
            if state['prompt'] and data.get('prompt_id') not in (None, state['prompt']):
                return
            if message.get('type') == 'executing' and data.get('node') and on_node:
                on_node(str(data['node']), None)
            elif message.get('type') == 'progress' and on_node and data.get('max'):
                on_node(str(data.get('node')), data['value'] / data['max'])
            elif message.get('type') == 'executed' and on_output and data.get('node') and isinstance(data.get('output'), dict):
                with contextlib.suppress(Exception):
                    on_output(str(data['node']), data['output'])
            elif message.get('type') == 'execution_error':
                state['error'] = f"{data.get('node_type')}: {data.get('exception_message', '').strip()}"

        listener = ProgressSocket(self.url, client_id, heard) if on_node or on_output else None
        if listener and listener.connect():
            listener.start()
        else:
            listener = None
        try:
            try:
                state['prompt'] = self.request('/prompt', {'prompt': graph, 'client_id': client_id})['prompt_id']
            except urllib.error.HTTPError as refusal:
                raise ComfyError(f'ComfyUI refused the graph: {refusal.read().decode("utf-8", "replace")[:3000]}') from refusal
            deadline = time.time() + timeout
            while time.time() < deadline:
                time.sleep(POLL)
                failure = self.alive()
                if failure:
                    raise ComfyError(failure)
                entry = self.request(f"/history/{state['prompt']}").get(state['prompt'])
                if entry:
                    status = entry.get('status') or {}
                    if status.get('status_str') == 'error':
                        raise ComfyError(state['error'] or _history_error(status))
                    return entry
            raise ComfyError(f'ComfyUI did not finish within {timeout:.0f}s')
        finally:
            if listener:
                listener.close()


def _history_error(status: dict) -> str:
    for kind, data in status.get('messages') or []:
        if kind == 'execution_error':
            return f"{data.get('node_type')}: {str(data.get('exception_message', '')).strip()}"
    return f'ComfyUI reported an error: {json.dumps(status)[:2000]}'


def saved_files(entry: dict, suffixes: tuple[str, ...]) -> list[dict]:
    found = []
    for output in (entry.get('outputs') or {}).values():
        for group in output.values():
            if isinstance(group, list):
                found += [item for item in group if isinstance(item, dict) and str(item.get('filename', '')).lower().endswith(suffixes)]
    return found


def node_files(entry: dict, node: str, suffixes: tuple[str, ...]) -> list[dict]:
    return saved_files({'outputs': {node: (entry.get('outputs') or {}).get(node) or {}}}, suffixes)


def first_device(visible: str | None) -> str | None:
    first = str(visible or '').split(',')[0].strip()
    return first or None


def smi_table(runner, kind: str, columns: str) -> list[list[str]] | None:
    try:
        done = runner([SMI, f'--query-{kind}={columns}', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=SMI_TIMEOUT)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if getattr(done, 'returncode', 1) != 0:
        return None
    return [[cell.strip() for cell in line.split(',')] for line in str(done.stdout or '').splitlines() if line.strip()]


def megabytes(text) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def target_card(cards: list[list[str]], wanted) -> list[str] | None:
    cards = [card for card in cards if len(card) >= 3]
    if wanted is None:
        return next((card for card in cards if card[0] == '0'), cards[0] if cards else None)
    wanted = str(wanted).strip()
    for card in cards:
        if wanted in (card[0], card[1]) or wanted.startswith('GPU-') and card[1].startswith(wanted):
            return card
    return None


def gpu_under_pressure(gpu_index: int | str | None, own_pids: set[int], min_free_mb: int = PRESSURE_FREE_MB, runner=subprocess.run) -> bool:
    wanted = gpu_index if gpu_index is not None else first_device(os.environ.get('CUDA_VISIBLE_DEVICES'))
    card = target_card(smi_table(runner, 'gpu', 'index,uuid,memory.free') or [], wanted)
    free = megabytes(card[2]) if card else None
    if free is None or free >= min_free_mb:
        return False
    for row in smi_table(runner, 'compute-apps', 'gpu_uuid,pid,used_memory') or []:
        if len(row) >= 2 and row[0] == card[1] and row[1].isdigit() and int(row[1]) not in own_pids:
            return True
    return False


def gpu_environment(config: Config, log=None, cards=None) -> dict:
    from .setup_models import local_gpus, pick_best_gpu
    say = log or (lambda text: None)
    env = os.environ.copy()
    chosen = str(config.gpu or '').strip()
    if chosen and chosen.lower() != 'auto':
        env['CUDA_VISIBLE_DEVICES'] = chosen
        env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
        say(f'using GPU {chosen}')
    elif 'CUDA_VISIBLE_DEVICES' not in env:
        cards = (local_gpus() or []) if cards is None else cards
        best = pick_best_gpu(cards)
        if len(cards) > 1 and best and 'index' in best:
            env['CUDA_VISIBLE_DEVICES'] = str(best['index'])
            env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
            say(f"using GPU {best['index']} ({best['name']}, {best['free_gb']} GB free)")
    return env


class ManagedComfy:
    def __init__(self, config: Config, work: Path, log=None):
        if not config.comfyui_dir or not (config.comfyui_dir / 'main.py').is_file():
            raise ConfigError('ComfyUI was not found. Set FOUNDRY3D_COMFYUI_DIR to a ComfyUI checkout, or pass --comfy-url for a running server. `foundry3d doctor` shows what was detected.')
        self.config, self.work, self.log = config, Path(work).absolute(), log or (lambda text: None)
        self.proc = None
        self.gpu = None
        self.url = f'http://127.0.0.1:{config.comfy_port}'

    def failure(self) -> str | None:
        if self.proc and self.proc.poll() is not None:
            return f'ComfyUI exited with code {self.proc.returncode}; see {self.work / "comfy.log"}\n{self.tail()}'
        return None

    def tail(self, lines: int = 25) -> str:
        with contextlib.suppress(OSError):
            return '\n'.join((self.work / 'comfy.log').read_text(errors='replace').splitlines()[-lines:])
        return ''

    def environment(self) -> dict:
        env = gpu_environment(self.config, self.log)
        self.gpu = first_device(env.get('CUDA_VISIBLE_DEVICES'))
        return env

    @property
    def pids(self) -> set[int]:
        return {self.proc.pid} if self.proc else set()

    def start(self) -> ComfyClient:
        for sub in ('output', 'temp', 'user', 'input'):
            (self.work / sub).mkdir(parents=True, exist_ok=True)
        client = ComfyClient(self.url, self.failure, self.work / 'output')
        if self.proc:
            return client
        command = [str(self.config.comfyui_python), str(self.config.comfyui_dir / 'main.py'), '--listen', '127.0.0.1', '--port', str(self.config.comfy_port)]
        for flag, sub in (('--output-directory', 'output'), ('--temp-directory', 'temp'), ('--user-directory', 'user'), ('--input-directory', 'input')):
            command += [flag, str(self.work / sub)]
        extras = self.work / 'foundry3d_paths.yaml'
        extras.write_text(f'foundry3d:\n  custom_nodes: {json.dumps(str(NODE_PACK))}\n')
        command += ['--extra-model-paths-config', str(extras)]
        env = self.environment()
        self.log(f'starting ComfyUI on port {self.config.comfy_port}')
        with open(self.work / 'comfy.log', 'w') as log:
            self.proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(self.config.comfyui_dir), env=env)
        for _ in range(START_TIMEOUT):
            time.sleep(1)
            failure = self.failure()
            if failure:
                self.proc = None
                raise ComfyError(failure)
            try:
                client.system_stats()
                return client
            except (OSError, ValueError):
                continue
        self.stop()
        raise ComfyError(f'ComfyUI did not answer within {START_TIMEOUT}s; see {self.work / "comfy.log"}')

    def stop(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None


class ComfySession:
    def __init__(self, config: Config, log=None, keep_warm: bool = False, check_interval: float = IDLE_CHECK, clock=time.monotonic, pressure=None):
        self.config = config
        self.quiet = log or (lambda text: None)
        self.log = self.quiet
        self.keep_warm = keep_warm
        self.check_interval, self.clock = check_interval, clock
        self.pressure = pressure or gpu_under_pressure
        self.managed = None
        self.client = None
        self.busy = False
        self.lent = 0
        self.last_used = clock()
        self.lock = threading.RLock()
        self.ended = threading.Event()
        self.watchdog = None

    @property
    def warm(self) -> bool:
        return self.keep_warm and not self.config.comfy_url and self.config.comfy_idle > 0 and not self.ended.is_set()

    @property
    def running(self) -> bool:
        return self.managed is not None

    def get(self, log=None) -> ComfyClient:
        with self.lock:
            self.busy = True
            if log:
                self.log = log
            if self.managed and self.managed.failure():
                self.log('ComfyUI had stopped; starting it again')
                self.stop_managed()
            if self.client:
                return self.client
            if self.config.comfy_url:
                client = ComfyClient(self.config.comfy_url)
                try:
                    client.system_stats()
                except (OSError, ValueError) as problem:
                    raise ComfyError(f'no ComfyUI server answered at {self.config.comfy_url}: {problem}') from problem
                self.client = client
            else:
                managed = ManagedComfy(self.config, self.config.cache_dir / 'comfy', lambda text: self.log(text))
                self.client = managed.start()
                self.managed = managed
                if self.warm:
                    self.watch()
            return self.client

    def close(self):
        with self.lock:
            self.busy = False
            self.last_used = self.clock()
            self.log = self.quiet
            if self.warm and self.managed:
                return
            self.stop_managed()

    release = close

    @contextlib.contextmanager
    def finishing(self):
        with self.lock:
            self.lent += 1
        try:
            yield self
        finally:
            with self.lock:
                self.lent -= 1
                self.last_used = self.clock()

    def stop_managed(self):
        managed, self.managed, self.client = self.managed, None, None
        if managed:
            managed.stop()

    def tick(self) -> str | None:
        with self.lock:
            if self.busy or not self.managed:
                return None
            reason = f'idle for {self.config.comfy_idle}s' if self.clock() - self.last_used >= self.config.comfy_idle else None
            gpu, pids, lent = self.managed.gpu, self.managed.pids | {os.getpid()}, self.lent > 0
        if reason is None and not lent and self.pressure(gpu, pids):
            reason = 'another program needs the GPU memory'
        if reason is None:
            return None
        with self.lock:
            if self.busy or not self.managed:
                return None
            self.log(f'stopping the warm ComfyUI: {reason}')
            self.stop_managed()
        return reason

    def watch(self):
        if self.watchdog:
            return
        self.watchdog = threading.Thread(target=self.patrol, name='foundry3d-comfy-idle', daemon=True)
        self.watchdog.start()

    def patrol(self):
        while not self.ended.wait(self.check_interval):
            try:
                self.tick()
            except Exception as problem:
                self.log(f'the ComfyUI idle check failed: {problem}')
            with self.lock:
                if not self.managed:
                    self.watchdog = None
                    return
        with self.lock:
            self.watchdog = None

    def shutdown(self):
        self.ended.set()
        with self.lock:
            self.busy = False
            self.stop_managed()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
