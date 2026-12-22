import contextlib
import json
import subprocess
import threading
import time

import pytest

import foundry3d.comfy
from foundry3d.comfy import ComfySession, first_device, gpu_under_pressure
from foundry3d.config import Config, load_config
from foundry3d.pipeline import Foundry
from foundry3d.web.server import make_server

ONE_CARD = '0, GPU-aaaa-1111, {free}\n'
TWO_CARDS = '0, GPU-aaaa-1111, {free}\n1, GPU-bbbb-2222, {free}\n'


def smi(gpus, apps, code=0):
    calls = []

    def runner(command, **options):
        calls.append(command)
        if command[0] != 'nvidia-smi':
            raise FileNotFoundError(command[0])
        text = gpus if '--query-gpu=index,uuid,memory.free' in command else apps
        return subprocess.CompletedProcess(command, code, stdout=text, stderr='')
    runner.calls = calls
    return runner


def missing(command, **options):
    raise FileNotFoundError('nvidia-smi')


def test_no_nvidia_smi_or_a_failing_one_is_never_pressure():
    assert gpu_under_pressure(0, set(), runner=missing) is False
    assert gpu_under_pressure(0, set(), runner=smi(ONE_CARD.format(free=100), 'GPU-aaaa-1111, 77, 9000\n', code=9)) is False

    def slow(command, **options):
        raise subprocess.TimeoutExpired(command, 15)
    assert gpu_under_pressure(0, set(), runner=slow) is False


def test_another_program_on_a_full_card_is_pressure():
    busy = smi(ONE_CARD.format(free=1200), 'GPU-aaaa-1111, 4242, 9000\nGPU-aaaa-1111, 77, 18000\n')
    assert gpu_under_pressure(None, {77}, runner=busy) is True
    assert gpu_under_pressure(None, {77, 4242}, runner=busy) is False
    roomy = smi(ONE_CARD.format(free=9000), 'GPU-aaaa-1111, 4242, 9000\n')
    assert gpu_under_pressure(None, {77}, runner=roomy) is False
    assert gpu_under_pressure(None, {77}, 12000, runner=roomy) is True
    unknown = smi(ONE_CARD.format(free='[N/A]'), 'GPU-aaaa-1111, 4242, 9000\n')
    assert gpu_under_pressure(None, {77}, runner=unknown) is False
    hidden = smi(ONE_CARD.format(free=100), 'GPU-aaaa-1111, [N/A], [N/A]\n')
    assert gpu_under_pressure(None, {77}, runner=hidden) is False


def test_only_the_card_comfy_runs_on_counts(monkeypatch):
    other_card = smi(TWO_CARDS.format(free=500), 'GPU-aaaa-1111, 4242, 9000\n')
    assert gpu_under_pressure(1, {77}, runner=other_card) is False
    assert gpu_under_pressure(0, {77}, runner=other_card) is True
    assert gpu_under_pressure('GPU-aaaa', {77}, runner=other_card) is True
    assert gpu_under_pressure('GPU-bbbb-2222', {77}, runner=other_card) is False
    assert gpu_under_pressure(7, {77}, runner=other_card) is False
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1,0')
    assert gpu_under_pressure(None, {77}, runner=other_card) is False
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    assert gpu_under_pressure(None, {77}, runner=other_card) is True
    assert first_device(' 2 , 3') == '2' and first_device('') is None and first_device(None) is None


def test_idle_setting_is_read_from_the_environment(tmp_path):
    assert Config(sources={}).comfy_idle == 600
    assert load_config(env={'FOUNDRY3D_COMFY_IDLE': '45'}, start=tmp_path, detect=False).comfy_idle == 45
    assert load_config(env={'FOUNDRY3D_COMFY_IDLE': '0'}, start=tmp_path, detect=False).comfy_idle == 0
    assert Config(sources={}).with_overrides(comfy_idle='-5').comfy_idle == 0


class FakeManaged:
    made = []

    def __init__(self, config, work, log=None):
        self.config, self.log = config, log
        self.gpu, self.proc, self.stopped, self.dead = '0', None, False, False
        FakeManaged.made.append(self)

    @property
    def pids(self):
        return {99}

    def start(self):
        return f'client-{len(FakeManaged.made)}'

    def failure(self):
        return 'gone' if self.dead else None

    def stop(self):
        self.stopped = True


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def managed(monkeypatch):
    FakeManaged.made = []
    monkeypatch.setattr(foundry3d.comfy, 'ManagedComfy', FakeManaged)
    return FakeManaged.made


@pytest.fixture
def local(tmp_path):
    return Config(cache_dir=tmp_path / 'cache', output_dir=tmp_path / 'assets', comfy_idle=60, sources={})


def warm_session(config, clock, interval=3600.0):
    return ComfySession(config, keep_warm=True, check_interval=interval, clock=clock, pressure=lambda gpu, pids: False)


def test_a_one_shot_session_stops_comfy_on_close(managed, local):
    session = ComfySession(local)
    assert session.get() == 'client-1' and session.running
    session.close()
    assert managed[0].stopped and not session.running and session.watchdog is None


def test_a_warm_session_keeps_comfy_until_the_idle_time_passes(managed, local):
    clock = Clock()
    session = warm_session(local, clock)
    first = session.get()
    session.close()
    assert not managed[0].stopped and session.running
    clock.now += 59
    assert session.tick() is None and not managed[0].stopped
    assert session.get() == first and len(managed) == 1
    clock.now += 600
    assert session.tick() is None and not managed[0].stopped
    session.close()
    clock.now += 60
    assert session.tick() == 'idle for 60s' and managed[0].stopped and not session.running
    assert session.get() == 'client-2' and len(managed) == 2
    session.shutdown()
    assert managed[1].stopped


def test_a_warm_session_steps_aside_when_another_program_needs_the_gpu(managed, local):
    clock = Clock()
    seen = []
    session = ComfySession(local, keep_warm=True, check_interval=3600.0, clock=clock, pressure=lambda gpu, pids: seen.append((gpu, set(pids))) or True)
    session.get()
    assert session.tick() is None and not seen
    session.close()
    assert session.tick() == 'another program needs the GPU memory' and managed[0].stopped
    assert seen[0][0] == '0' and 99 in seen[0][1]


def test_warm_retention_is_off_for_remote_comfy_or_zero_idle(managed, local, fake_comfy):
    clock = Clock()
    cold = warm_session(local.with_overrides(comfy_idle=0), clock)
    cold.get()
    cold.close()
    assert managed[0].stopped and not cold.warm
    remote = warm_session(local.with_overrides(comfy_url=fake_comfy.url), clock)
    assert remote.get().url == fake_comfy.url and not remote.warm
    remote.close()
    assert remote.client is None and len(managed) == 1


def test_a_crashed_warm_comfy_is_started_again(managed, local):
    session = warm_session(local, Clock())
    session.get()
    session.close()
    managed[0].dead = True
    assert session.get() == 'client-2' and managed[0].stopped
    session.shutdown()


def test_the_watchdog_thread_spins_comfy_down_on_its_own(managed, local):
    clock = Clock()
    session = warm_session(local, clock, interval=0.01)
    session.get()
    session.close()
    assert session.watchdog is not None and session.watchdog.daemon
    clock.now += 61
    for _ in range(300):
        if managed[0].stopped and session.watchdog is None:
            break
        time.sleep(0.01)
    assert managed[0].stopped and session.watchdog is None


def test_shutdown_ends_warm_retention(managed, local):
    session = warm_session(local, Clock(), interval=0.01)
    session.get()
    session.close()
    session.shutdown()
    assert managed[0].stopped and session.ended.is_set()
    session.get()
    session.close()
    assert managed[1].stopped


class SharedSession:
    def __init__(self):
        self.closed = 0
        self.shut = 0

    def close(self):
        self.closed += 1

    def shutdown(self):
        self.shut += 1

    def finishing(self):
        return contextlib.nullcontext(self)


def test_a_foundry_hands_a_shared_session_back_instead_of_owning_it(ready):
    shared = SharedSession()
    with Foundry(ready, session=shared) as foundry:
        assert foundry.session is shared
    assert shared.closed == 1 and shared.shut == 0


def test_the_studio_shares_one_warm_session_and_shuts_it_down(local):
    server, studio = make_server(local, '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        first, second = studio.foundry_factory(lambda text: None), studio.foundry_factory(lambda text: None)
        assert first.session is second.session and first.session.keep_warm and first.session.warm
    finally:
        server.shutdown()
        server.server_close()
    assert first.session.ended.is_set() and studio.session is None
    cold, _ = make_server(local.with_overrides(comfy_idle=0), '127.0.0.1', 0)
    try:
        assert not cold.studio.foundry_factory(lambda text: None).session.keep_warm
    finally:
        cold.server_close()


def test_studio_jobs_reuse_one_warm_comfy_and_its_own_finish_is_not_pressure(ready, config, fake_comfy, monkeypatch):
    import foundry3d.pipeline
    from foundry3d.comfy import ComfyClient
    from test_web import fetch
    started, stopped, during = [], [], []

    class Warm:
        def __init__(self, config, work, log=None):
            self.gpu, self.proc = '0', None

        @property
        def pids(self):
            return {99}

        def start(self):
            started.append(self)
            return ComfyClient(fake_comfy.url)

        def failure(self):
            return None

        def stop(self):
            stopped.append(self)

    monkeypatch.setattr(foundry3d.comfy, 'ManagedComfy', Warm)
    monkeypatch.setattr(foundry3d.comfy, 'gpu_under_pressure', lambda gpu, pids: True)
    real = foundry3d.pipeline.finish_mesh

    def finishing(*args, **named):
        during.append(app.session.tick())
        return real(*args, **named)
    monkeypatch.setattr(foundry3d.pipeline, 'finish_mesh', finishing)
    server, app = make_server(config, '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    try:
        for prompt in ('a wooden spoon', 'a stone bowl'):
            ident = json.loads(fetch(base + '/api/jobs', {'prompt': prompt})[2])['id']
            for _ in range(400):
                job = json.loads(fetch(f'{base}/api/jobs/{ident}')[2])
                if job['status'] in ('done', 'failed'):
                    break
                time.sleep(0.05)
            assert job['status'] == 'done', job['error']
        assert len(started) == 1 and stopped == [] and during == [None, None] and app.session.running
        assert app.session.tick() == 'another program needs the GPU memory' and len(stopped) == 1
    finally:
        server.shutdown()
        server.server_close()
