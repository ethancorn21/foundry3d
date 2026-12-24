import base64
import json
import re
import threading
import time
import urllib.request

import pytest

from conftest import subject_picture
from foundry3d.pipeline import Foundry
from foundry3d.web.server import FINISHED, make_server
from test_web import fetch


@pytest.fixture
def studio(ready):
    server, app = make_server(ready, '127.0.0.1', 0, foundry_factory=lambda on_log: Foundry(ready, on_log=on_log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()
    server.server_close()


def wait_until(base, ident, wanted):
    for _ in range(400):
        job = json.loads(fetch(f'{base}/api/jobs/{ident}')[2])
        if job['status'] in wanted:
            return job
        time.sleep(0.05)
    raise AssertionError(f'job never reached {wanted}')


def pictures_drawn(fake_comfy):
    return sum(1 for graph in fake_comfy.prompts if any(node['class_type'] == 'TextEncodeQwenImage21' for node in graph.values()))


def references(job):
    return [entry for entry in job['previews'] if entry['kind'] == 'reference']


def test_review_pauses_after_the_picture_then_builds_once_approved(studio, fake_comfy):
    status, _, body = fetch(studio + '/api/jobs', {'prompt': 'a brass oil lamp', 'approve_image': True, 'options': {'tris': 2500}})
    assert status == 202
    ident = json.loads(body)['id']
    job = wait_until(studio, ident, ('awaiting_approval', 'failed'))
    assert job['status'] == 'awaiting_approval' and job['approve_image'] is True and job['approved'] is False and job['asset'] is None
    assert job['stages'][0]['status'] == 'done' and all(stage['status'] == 'pending' for stage in job['stages'][1:])
    assert [entry['url'] for entry in references(job)] == [f'/api/jobs/{ident}/reference?v=1']
    assert pictures_drawn(fake_comfy) == 1 and len(fake_comfy.prompts) == 1
    status, headers, png = fetch(f'{studio}/api/jobs/{ident}/reference?v=1')
    assert status == 200 and headers['Content-Type'] == 'image/png' and png[:8] == b'\x89PNG\r\n\x1a\n'
    assert fake_comfy.prompts[0]['noise']['inputs']['noise_seed'] == 42

    status, _, body = fetch(f'{studio}/api/jobs/{ident}/retry', {})
    assert status == 200 and json.loads(body)['status'] in ('queued', 'running', 'awaiting_approval')
    job = wait_until(studio, ident, ('awaiting_approval', 'failed'))
    assert job['status'] == 'awaiting_approval' and [entry['url'] for entry in references(job)] == [f'/api/jobs/{ident}/reference?v=1', f'/api/jobs/{ident}/reference?v=2']
    assert pictures_drawn(fake_comfy) == 2 and fake_comfy.prompts[-1]['noise']['inputs']['noise_seed'] == 43

    status, _, body = fetch(f'{studio}/api/jobs/{ident}/approve', {})
    assert status == 200 and json.loads(body)['approved'] is True
    job = wait_until(studio, ident, FINISHED)
    assert job['status'] == 'done' and job['error'] is None and job['asset']['name'] == 'a-brass-oil-lamp'
    assert pictures_drawn(fake_comfy) == 2
    assert len(references(job)) == 2 and {'cutout', 'final'} <= {entry['kind'] for entry in job['previews']}
    assert job['asset']['settings']['seed'] == 43 and job['asset']['triangles'] == 12
    assert fetch(studio + job['asset']['glb'])[0] == 200
    assert fetch(f'{studio}/api/jobs/{ident}/reference?v=2')[0] == 404
    assert fetch(f'{studio}/api/jobs/{ident}/approve', {})[0] == 409
    assert fetch(f'{studio}/api/jobs/{ident}/retry', {})[0] == 409


def test_a_paused_job_can_be_cancelled(studio, fake_comfy):
    ident = json.loads(fetch(studio + '/api/jobs', {'prompt': 'a tin robot', 'approve_image': True})[2])['id']
    wait_until(studio, ident, ('awaiting_approval',))
    status, _, body = fetch(f'{studio}/api/jobs/{ident}/cancel', {})
    assert status == 200 and json.loads(body)['status'] == 'cancelled'
    job = json.loads(fetch(f'{studio}/api/jobs/{ident}')[2])
    assert job['status'] == 'cancelled' and job['asset'] is None and 'finished' in job
    assert fetch(f'{studio}/api/jobs/{ident}/reference')[0] == 404
    assert fetch(f'{studio}/api/jobs/{ident}/approve', {})[0] == 409 and fetch(f'{studio}/api/jobs/{ident}/cancel', {})[0] == 409
    assert json.loads(fetch(studio + '/api/assets')[2])['assets'] == [] and len(fake_comfy.prompts) == 1


def test_the_event_stream_stays_open_while_paused_and_closes_on_cancel(studio):
    ident = json.loads(fetch(studio + '/api/jobs', {'prompt': 'a paper crane', 'approve_image': True})[2])['id']
    wait_until(studio, ident, ('awaiting_approval',))
    heard = []
    with urllib.request.urlopen(f'{studio}/api/jobs/{ident}/events', timeout=20) as stream:
        first = stream.readline()
        heard.append(json.loads(first[len(b'data: '):])['status'])
        threading.Timer(0.3, lambda: fetch(f'{studio}/api/jobs/{ident}/cancel', {})).start()
        for line in stream:
            if line.startswith(b'data: '):
                heard.append(json.loads(line[len(b'data: '):])['status'])
    assert heard[0] == 'awaiting_approval' and heard[-1] == 'cancelled'


def test_unknown_jobs_and_actions_are_refused(studio):
    assert fetch(f'{studio}/api/jobs/nope/approve', {})[0] == 404
    assert fetch(f'{studio}/api/jobs/nope/reference')[0] == 404
    assert fetch(f'{studio}/api/jobs/nope/explode', {})[0] == 404
    assert fetch(f'{studio}/api/jobs/nope/cancel', {}, {'Origin': 'https://elsewhere.example'})[0] == 403


def test_an_uploaded_picture_skips_the_review(studio, tmp_path):
    data = 'data:image/png;base64,' + base64.b64encode(subject_picture(tmp_path / 'vase.png').read_bytes()).decode()
    ident = json.loads(fetch(studio + '/api/jobs', {'image': {'name': 'vase.png', 'data': data}, 'approve_image': True})[2])['id']
    job = wait_until(studio, ident, FINISHED)
    assert job['status'] == 'done' and job['approve_image'] is False and job['stages'][0]['status'] == 'skipped'


def test_a_bad_review_request_fails_before_any_picture(studio, fake_comfy):
    job = wait_until(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'x', 'approve_image': True, 'options': {'tris': 5}})[2])['id'], FINISHED)
    assert job['status'] == 'failed' and 'triangle budget' in job['error'] and fake_comfy.prompts == []


def test_a_queued_job_can_be_cancelled_before_it_starts(ready):
    gate = threading.Event()

    class Slow:
        def __init__(self, on_log):
            self.inner = Foundry(ready, on_log=on_log)

        def generate(self, **options):
            gate.wait(10)
            return self.inner.generate(**options)

        def close(self):
            self.inner.close()

    server, app = make_server(ready, '127.0.0.1', 0, foundry_factory=Slow)
    try:
        first = app.submit({'prompt': 'first thing'})
        second = app.submit({'prompt': 'second thing'})
        assert app.cancel(second['id'])['status'] == 'cancelled'
        gate.set()
        for _ in range(400):
            if app.job(first['id'])['status'] in FINISHED:
                break
            time.sleep(0.05)
        time.sleep(0.2)
        assert app.job(first['id'])['status'] == 'done' and app.job(second['id'])['status'] == 'cancelled'
    finally:
        gate.set()
        server.server_close()


def visible_text(page):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', re.sub(r'<(script|style)[^>]*>.*?</\1>', ' ', page, flags=re.S)))


def test_the_composer_offers_review_and_quality_without_jargon(studio):
    page = fetch(studio + '/')[2].decode()
    script = fetch(studio + '/static/app.js')[2].decode()
    for ident in ('mode-toggle', 'mode-label', 'quality-toggle', 'quality-label', 'quality-level', 'approval', 'approval-continue', 'approval-retry', 'approval-cancel'):
        assert f'id="{ident}"' in page, ident
    assert re.search(r'id="approval"[^>]*hidden', page)
    words = visible_text(page).lower()
    assert 'continue' in words and 'regenerate' in words and 'cancel' in words and 'standard' in words and 'auto' in words
    attributes = ' '.join(re.findall(r'(?:title|aria-label|placeholder)="([^"]*)"', page)).lower()
    for jargon in ('triangle', 'tris', 'voxel', 'texture', 'resolution', 'px', 'seed'):
        assert jargon not in words and jargon not in attributes, jargon
    for label in ("'Draft'", "'Standard'", "'High'", "'Ultra'", "'Review image'", "'Auto'"):
        assert label in script, label
    labels = ' '.join(re.findall(r"label: '([^']*)'", script)).lower()
    for jargon in ('triangle', 'tris', 'voxel', 'texture', 'px'):
        assert jargon not in labels, jargon
    assert 'approve_image' in script and "'awaiting_approval'" in script and "'cancelled'" in script
    assert 'tris: 120000, texture_res: 4096' in script and 'tris: 10000, texture_res: 1024, voxels: 1024' in script
    assert 'tris: 50000, texture_res: 2048, voxels: 1536' in script and 'tris: 120000, texture_res: 4096, voxels: 1536' in script and 'tris: 20000, texture_res: 2048, voxels: 1536' in script and 'tris: 10000, texture_res: 1024, voxels: 1024' in script
    assert 'voxels: 2048' not in script
