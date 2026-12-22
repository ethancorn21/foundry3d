import base64
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from conftest import subject_picture
from foundry3d.pipeline import Foundry
from foundry3d.web.server import make_server


@pytest.fixture
def studio(ready):
    server, app = make_server(ready, '127.0.0.1', 0, foundry_factory=lambda on_log: Foundry(ready, on_log=on_log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()
    server.server_close()


def fetch(url, body=None, headers=None):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json', **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as problem:
        return problem.code, problem.headers, problem.read()


def wait_for(base, ident):
    for _ in range(400):
        job = json.loads(fetch(f'{base}/api/jobs/{ident}')[2])
        if job['status'] in ('done', 'failed'):
            return job
        time.sleep(0.05)
    raise AssertionError('job did not finish')


def test_page_and_modules_are_served(studio):
    status, headers, body = fetch(studio + '/')
    assert status == 200 and headers['Content-Type'].startswith('text/html') and b'foundry3d' in body and b'importmap' in body
    for path, kind in (('/static/app.js', 'text/javascript'), ('/static/viewer.js', 'text/javascript'), ('/static/style.css', 'text/css'), ('/static/vendor/three.module.min.js', 'text/javascript'), ('/static/vendor/addons/loaders/GLTFLoader.js', 'text/javascript')):
        status, headers, body = fetch(studio + path)
        assert status == 200 and headers['Content-Type'].startswith(kind) and len(body) > 500, path


def test_presets_describe_the_form(studio):
    presets = json.loads(fetch(studio + '/api/presets')[2])
    assert [m['name'] for m in presets['materials']][:4] == ['native', 'bronze', 'marble', 'terracotta']
    assert [p['name'] for p in presets['plinths']] == ['none', 'beveled', 'slab', 'cylinder']
    assert len(presets['stages']) == 8 and presets['stages'][0]['model'] == 'Qwen-Image 2.1' and presets['stages'][7]['model'] == 'Blender'
    assert presets['defaults']['material'] == 'native' and presets['defaults']['plinth'] == 'none'


def test_prompt_job_runs_to_a_downloadable_asset(studio):
    status, _, body = fetch(studio + '/api/jobs', {'prompt': 'painted ceramic teapot', 'options': {'material': 'Wood', 'plinth': 'slab', 'tris': 2500, 'seed': 3, 'out_dir': '/etc', 'bogus': 1}})
    assert status == 202
    job = json.loads(body)
    assert job['status'] in ('queued', 'running', 'done') and len(job['stages']) == 8
    job = wait_for(studio, job['id'])
    assert job['status'] == 'done' and job['error'] is None
    assert [stage['status'] for stage in job['stages']][-1] == 'done' and 'fake finish complete' in job['log']
    asset = job['asset']
    assert asset['name'] == 'painted-ceramic-teapot' and asset['passed'] and asset['material'] == 'aged-wood' and asset['plinth'] == 'slab'
    assert set(asset['views']) == {'front', 'quarter', 'side', 'back', 'top', 'detail', 'base_contact'}
    status, headers, glb = fetch(studio + asset['glb'])
    assert status == 200 and headers['Content-Type'] == 'model/gltf-binary' and glb[:4] == b'glTF'
    assert fetch(studio + asset['glb'] + '?download=1')[1]['Content-Disposition'].startswith('attachment')
    assert fetch(studio + asset['sheet'])[1]['Content-Type'] == 'image/jpeg'
    listing = json.loads(fetch(studio + '/api/assets')[2])['assets']
    assert [entry['name'] for entry in listing] == ['painted-ceramic-teapot']
    assert json.loads(fetch(studio + '/api/assets/painted-ceramic-teapot')[2])['triangles'] == 12


def test_image_upload_job(studio, tmp_path):
    data = 'data:image/png;base64,' + base64.b64encode(subject_picture(tmp_path / 'amphora.png').read_bytes()).decode()
    status, _, body = fetch(studio + '/api/jobs', {'image': {'name': 'amphora.png', 'data': data}, 'options': {}})
    assert status == 202
    job = wait_for(studio, json.loads(body)['id'])
    assert job['status'] == 'done' and job['asset']['name'] == 'amphora' and job['stages'][0]['status'] == 'skipped'


def test_bad_requests_are_refused(studio):
    assert fetch(studio + '/api/jobs', {})[0] == 400
    assert fetch(studio + '/api/jobs', {'prompt': 'x', 'image': {'name': 'a.png', 'data': 'AAAA'}})[0] == 400
    assert fetch(studio + '/api/jobs', {'image': {'name': 'a.exe', 'data': 'AAAA'}})[0] == 400
    assert fetch(studio + '/api/jobs', {'prompt': 'x', 'options': {'material': 'plasma'}})[0] == 400
    assert fetch(studio + '/api/jobs', {'prompt': 'x'}, {'Origin': 'https://elsewhere.example'})[0] == 403
    assert fetch(studio + '/api/nothing')[0] == 404 and fetch(studio + '/api/jobs/nope')[0] == 404


def test_failed_job_reports_its_error(studio):
    job = wait_for(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'x', 'options': {'tris': 5}})[2])['id'])
    assert job['status'] == 'failed' and 'triangle budget' in job['error'] and job['asset'] is None


def test_files_cannot_escape_the_library(studio, ready):
    (ready.output_dir.parent / 'secret.txt').write_text('private')
    wait_for(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'a bell'})[2])['id'])
    for path in ('/files/a-bell/../../secret.txt', '/files/a-bell/%2e%2e/%2e%2e/secret.txt', '/files/../secret.txt', '/static/../server.py', '/static/%2e%2e/server.py', '/files/a-bell/absent.glb'):
        status, _, body = fetch(studio + path)
        assert status == 404 and b'private' not in body, path


def test_environment_endpoint(studio):
    report = json.loads(fetch(studio + '/api/environment')[2])
    assert {check['name'] for check in report['checks']} >= {'comfyui', 'gpu', 'checkpoints', 'blender'}


def test_best_effort_job_is_done_and_listed_as_warn(studio, torn):
    job = wait_for(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'a pair of shoes'})[2])['id'])
    assert job['status'] == 'done' and job['error'] is None
    asset = job['asset']
    assert asset['verdict'] == 'warn' and asset['passed'] is False and asset['openEdges'] == 4 and asset['problems'] == ['4 non-manifold edges']
    assert fetch(studio + asset['glb'])[0] == 200
    listing = json.loads(fetch(studio + '/api/assets')[2])['assets']
    assert [(entry['name'], entry['verdict'], entry['openEdges']) for entry in listing] == [('a-pair-of-shoes', 'warn', 4)]


def test_failed_job_names_its_stage_and_leaves_no_folder(studio, broken):
    job = wait_for(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'a doomed thing'})[2])['id'])
    assert job['status'] == 'failed' and 'no closed mesh' in job['error'] and job['asset'] is None
    assert [stage['key'] for stage in job['stages'] if stage['status'] == 'failed'] == ['finish']
    assert json.loads(fetch(studio + '/api/assets')[2])['assets'] == [] and list(broken.output_dir.iterdir()) == []
    assert json.loads(fetch(studio + '/api/jobs')[2])['jobs'][0]['id'] == job['id']


LEAKS = ('Native PBR', 'Triangle budget', 'Plinth', 'Contact sheet', 'Finishing log', 'Bounds + QA', 'QUALITY GATE', 'non-manifold', 'VRAM', 'albedo check', 'environment ready', 'Qwen-Image', 'BiRefNet', 'MoGe', 'DINOv3', 'Pixal3D', 'TRELLIS', 'Describe one object', 'ComfyUI', 'Blender', 'CUDA')


def test_the_page_is_a_minimal_studio(studio):
    page = fetch(studio + '/')[2].decode()
    script = fetch(studio + '/static/app.js')[2].decode()
    for ident in ('canvas', 'prompt', 'material-input', 'material-menu', 'material-toggle', 'download', 'alert', 'alert-close', 'history', 'go', 'file', 'progress-bar'):
        assert f'id="{ident}"' in page, ident
    for ident in ('settings-open', 'settings-dot', 'settings-modal', 'settings-title', 'settings-status', 'settings-close', 'mode-local', 'mode-remote', 'pane-local', 'pane-remote',
                  'local-gpu-single', 'local-gpu-select', 'local-gpu-none', 'local-save', 'remote-form', 'remote-target', 'remote-code', 'settings-error', 'remote-disconnect', 'remote-connect'):
        assert f'id="{ident}"' in page, ident
    assert '<title>foundry3d</title>' in page and 'window.alert' not in script
    assert 'id="settings-modal" hidden' in page and 'aria-label="Settings"' in page and '/api/settings/gpu' in script


def test_the_studio_says_where_its_gpu_is(studio, ready, fake_comfy, tmp_path):
    status, _, body = fetch(studio + '/api/settings/gpu')
    info = json.loads(body)
    assert status == 200 and info['mode'] == 'comfy' and info['target'] == fake_comfy.url and info['ready'] is True and info['can_disconnect'] is True
    assert info['active_gpu'] == 'Test GPU (24.0 GB)' and isinstance(info['gpus'], list) and info['gpu'] == 'auto'
    assert 'token' not in body.decode() and str(tmp_path) not in body.decode()


def test_the_page_never_talks_about_the_backend(studio):
    for path in ('/', '/static/app.js', '/static/viewer.js', '/static/materialize.js', '/static/style.css'):
        text = fetch(studio + path)[2].decode()
        for leak in LEAKS:
            assert leak.lower() not in text.lower(), (path, leak)


def test_prompt_job_can_name_any_material(studio):
    job = wait_for(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'a carved dragon', 'options': {'material': 'native', 'material_prompt': ' frosted jade '}})[2])['id'])
    assert job['status'] == 'done' and job['asset']['material'] == 'native'
    settings = job['asset']['settings']
    assert settings['material_prompt'] == 'frosted jade' and settings['material'] == 'native'
    plain = wait_for(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'a carved dragon', 'options': {'material_prompt': '  '}})[2])['id'])
    assert plain['status'] == 'done' and plain['asset']['name'] != job['asset']['name'] and plain['asset']['settings']['material_prompt'] is None
    assert len(json.loads(fetch(studio + '/api/assets')[2])['assets']) == 2


def test_image_job_refuses_a_custom_material(studio, tmp_path):
    data = 'data:image/png;base64,' + base64.b64encode(subject_picture(tmp_path / 'amphora.png').read_bytes()).decode()
    status, _, body = fetch(studio + '/api/jobs', {'image': {'name': 'amphora.png', 'data': data}, 'options': {'material_prompt': 'frosted jade'}})
    assert status == 400 and 'preset' in json.loads(body)['error']
    assert fetch(studio + '/api/jobs', {'image': {'name': 'amphora.png', 'data': data}, 'options': {'material': 'bronze', 'material_prompt': ''}})[0] == 202


def test_strict_cannot_be_switched_on_from_the_web_form(studio, torn):
    job = wait_for(studio, json.loads(fetch(studio + '/api/jobs', {'prompt': 'a pair of shoes', 'options': {'strict': True}})[2])['id'])
    assert job['status'] == 'done' and job['asset']['verdict'] == 'warn'
