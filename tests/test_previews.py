import io
import json
import socket
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import VOXEL_CELLS, build_depth_glb, subject_picture
from foundry3d import cli, previews
from foundry3d.comfy import NODE_PACK, ManagedComfy
from foundry3d.errors import FoundryError
from foundry3d.graphs import PREVIEW_CLASSES, PREVIEW_TAPS, STAGE_KEYS, image_to_3d_graph, preview_taps, required_nodes, validate_graph
from foundry3d.inspect_glb import accessor, read_glb
from foundry3d.mcp_server import McpServer
from foundry3d.pipeline import AssetResult, Foundry
from foundry3d.web.server import make_server

ALL_KINDS = ['reference', 'cutout', 'points', 'voxels', 'clay', 'painted', 'final']
TAP_TAGS = ('_points', '_voxels', '_clay', '_painted')
FAKE_MAIN = '''import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
Path(__file__).with_name("argv.json").write_text(json.dumps(sys.argv))
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
'''


def preview_events(events):
    return [event for event in events if event['status'] == 'preview']


def test_cutout_card_keeps_the_reference_frame_and_reports_the_subject_box(tmp_path):
    picture = Image.new('RGB', (200, 100), (240, 240, 240))
    solid = np.zeros((100, 200), dtype=bool)
    solid[20:80, 50:150] = True
    card = previews.cutout_card(picture, solid)
    assert card.mode == 'RGBA' and card.size == (200, 100)
    alpha = np.asarray(card)[..., 3]
    assert alpha[50, 100] == 255 and alpha[5, 5] == 0
    card.save(tmp_path / 'cutout.png')
    assert previews.alpha_box(tmp_path / 'cutout.png') == pytest.approx([0.25, 0.2, 0.75, 0.8], abs=0.02)
    picture.save(tmp_path / 'flat.png')
    assert previews.alpha_box(tmp_path / 'flat.png') is None
    large = previews.cutout_card(Image.new('RGB', (4096, 2048)), np.ones((2048, 4096), dtype=bool))
    assert large.size == (previews.CARD_SIDE, previews.CARD_SIDE // 2)


def test_point_cloud_is_a_small_coloured_grounded_points_glb(tmp_path):
    source = build_depth_glb(tmp_path / 'depth.glb', side=24, backdrop=4)
    report = previews.write_point_cloud(source.read_bytes(), tmp_path / 'points.glb')
    assert report['points'] == 24 * 20
    document, binary = read_glb(tmp_path / 'points.glb')
    primitive = document['meshes'][0]['primitives'][0]
    assert primitive['mode'] == 0 and set(primitive['attributes']) == {'POSITION', 'COLOR_0'} and 'images' not in document
    points = accessor(document, binary, primitive['attributes']['POSITION'])
    low, high = points.min(axis=0), points.max(axis=0)
    assert low[1] == pytest.approx(0.0, abs=1e-5) and high[1] == pytest.approx(1.0, abs=1e-5)
    assert low[0] == pytest.approx(-high[0], abs=1e-5) and low[2] == pytest.approx(-high[2], abs=1e-5) and high[2] > 0.01
    tint = document['accessors'][primitive['attributes']['COLOR_0']]
    assert tint['normalized'] and tint['type'] == 'VEC4' and tint['componentType'] == 5123
    colours = accessor(document, binary, primitive['attributes']['COLOR_0']) / 65535
    assert colours[:, 3].min() == 1.0 and colours[0, 0] == pytest.approx(float(previews.to_linear(np.array(200 / 255))), abs=1e-3)
    assert (tmp_path / 'points.glb').stat().st_size < 64 * 1024


def test_point_cloud_is_capped_and_rejects_bad_input(tmp_path):
    source = build_depth_glb(tmp_path / 'dense.glb', side=160, backdrop=0)
    points, colours = previews.point_cloud(source.read_bytes())
    assert len(points) == previews.POINT_LIMIT == len(colours)
    with pytest.raises(FoundryError):
        previews.point_cloud(b'not a glb at all, just text')
    with pytest.raises(FoundryError):
        previews.point_cloud(build_depth_glb(tmp_path / 'empty.glb', side=8, backdrop=8).read_bytes())


def test_voxel_layout_is_validated_sorted_and_tiny(tmp_path):
    raw = json.dumps({'resolution': [32, 32, 32], 'cells': [[5, 9, 1], [1, 2, 3], [5, 9, 1], [0, 2, 3]]}).encode()
    assert previews.voxel_layout(raw) == {'resolution': 32, 'count': 3, 'cells': [[0, 2, 3], [1, 2, 3], [5, 9, 1]]}
    report = previews.write_voxels(json.dumps({'resolution': [32, 32, 32], 'cells': VOXEL_CELLS}).encode(), tmp_path / 'voxels.json')
    assert report == {'cells': len(VOXEL_CELLS), 'resolution': 32}
    assert json.loads((tmp_path / 'voxels.json').read_text())['cells'][0] == [3, 2, 4] and (tmp_path / 'voxels.json').stat().st_size < 4096
    for bad in (b'{', b'{"resolution": [32, 32, 32], "cells": []}', b'{"resolution": [32, 32, 32], "cells": [[40, 1, 1]]}', b'{"resolution": [4096], "cells": [[1, 1, 1]]}', b'{"cells": [[1, 1, 1]]}'):
        with pytest.raises(FoundryError):
            previews.voxel_layout(bad)


def test_mesh_preview_must_be_a_glb(tmp_path, cube_glb):
    previews.write_mesh(cube_glb.read_bytes(), tmp_path / 'clay.glb')
    assert (tmp_path / 'clay.glb').read_bytes() == cube_glb.read_bytes()
    with pytest.raises(FoundryError):
        previews.write_mesh(b'<html>not a mesh</html>', tmp_path / 'bad.glb')
    assert not (tmp_path / 'bad.glb').exists()


def test_preview_taps_follow_what_the_server_has(fake_comfy):
    full = preview_taps('foundry3d/abc')
    assert {name for name in full if name in PREVIEW_TAPS} == set(PREVIEW_TAPS)
    assert full['clay']['inputs']['mesh'] == ['solid', 0] and full['save_voxels']['inputs']['voxel'] == ['layout_voxels', 0]
    assert full['points_mesh']['inputs']['moge_geometry'] == ['depth', 0] and full['painted']['inputs']['voxel_colors'] == ['colour_voxels', 0]
    assert validate_graph({**image_to_3d_graph('a', 'b', 'foundry3d/abc'), **full}, fake_comfy.object_info) == []
    assert set(preview_taps('foundry3d/abc', set())) == {'clay', 'save_clay'}
    assert not set(PREVIEW_CLASSES) & set(required_nodes())
    assert set(previews.WRITERS) == set(PREVIEW_TAPS.values()) and all(previews.BUILD_STAGE[kind] in STAGE_KEYS for kind in previews.BUILD_KINDS)


def test_generation_emits_a_preview_for_every_stage_and_saves_the_build(ready, fake_comfy):
    events = []
    with Foundry(ready) as foundry:
        result = foundry.generate(prompt='ornate oil lamp', on_event=events.append)
    shown = preview_events(events)
    assert [event['kind'] for event in shown] == ALL_KINDS
    assert [event['stage'] for event in shown] == ['reference', 'cutout', 'camera', 'shape', 'decode', 'texture', 'finish']
    assert [event['index'] for event in shown] == [0, 1, 2, 4, 5, 6, 7]
    assert fake_comfy.problems == [] and all(node in fake_comfy.prompts[2] for node in PREVIEW_TAPS)
    assert [step['kind'] for step in result.build] == ALL_KINDS and all(step['path'].is_file() for step in result.build)
    folder = result.out_dir / 'build'
    assert sorted(path.name for path in folder.iterdir()) == ['clay.glb', 'cutout.png', 'painted.glb', 'points.glb', 'voxels.json']
    assert json.loads((folder / 'voxels.json').read_text())['count'] == len(VOXEL_CELLS)
    assert read_glb(folder / 'points.glb')[0]['meshes'][0]['primitives'][0]['mode'] == 0
    cutout = next(step for step in result.build if step['kind'] == 'cutout')
    assert len(cutout['box']) == 4 and 0.1 < cutout['box'][0] < cutout['box'][2] < 0.9
    assert result.build[0]['path'] == result.reference_image and result.build[-1]['path'] == result.glb_path
    saved = json.loads((result.out_dir / 'asset.json').read_text())['build']
    assert [step['file'] for step in saved][1:3] == ['build/cutout.png', 'build/points.glb'] and 'path' not in saved[0]
    again = AssetResult.from_manifest(result.out_dir)
    assert [step['kind'] for step in again.build] == ALL_KINDS and again.to_dict()['build'][3]['path'].endswith('voxels.json')
    finished = next(k for k, event in enumerate(events) if event['stage'] == 'finish' and event['status'] == 'done')
    assert events.index(shown[-1]) > finished > events.index(shown[2])


def test_previews_stream_while_the_graph_is_still_running(ready, fake_comfy):
    fake_comfy.hold = 0.4
    events = []
    with Foundry(ready) as foundry:
        foundry.generate(prompt='a bell', on_event=events.append)
    early = [name for name in fake_comfy.early if any(tag in name for tag in TAP_TAGS)]
    assert len(early) == 4
    assert [event['kind'] for event in preview_events(events)] == ALL_KINDS


def test_cached_raw_mesh_replays_its_previews_into_a_new_asset(ready, fake_comfy):
    with Foundry(ready) as foundry:
        foundry.generate(prompt='a clay jug')
        sent = len(fake_comfy.prompts)
        events = []
        second = foundry.generate(prompt='a clay jug', material='bronze', on_event=events.append)
    assert len(fake_comfy.prompts) == sent and second.out_dir.name == 'a-clay-jug-2'
    assert [event['kind'] for event in preview_events(events)] == ALL_KINDS
    assert (second.out_dir / 'build' / 'clay.glb').is_file() and (second.out_dir / 'build' / 'voxels.json').is_file()
    assert {event['stage'] for event in events if event['status'] == 'cached'} >= {'cutout', 'shape', 'texture'}


def test_library_hit_replays_the_saved_build(ready):
    with Foundry(ready) as foundry:
        foundry.generate(prompt='a clay jug')
        events = []
        again = foundry.generate(prompt='a clay jug', on_event=events.append)
    assert again.cached and [event['kind'] for event in preview_events(events)] == ALL_KINDS
    assert [event['status'] for event in events[:len(STAGE_KEYS)]] == ['cached'] * len(STAGE_KEYS)


def test_missing_preview_nodes_and_broken_previews_never_fail_the_asset(ready, fake_comfy):
    fake_comfy.missing = set(PREVIEW_CLASSES)
    fake_comfy.depth = b'garbage'
    notes = []
    with Foundry(ready, on_log=notes.append) as foundry:
        first = foundry.generate(prompt='plain vase')
        fake_comfy.missing = set()
        second = foundry.generate(prompt='another vase', seed=7)
    assert first.passed and [step['kind'] for step in first.build] == ['reference', 'cutout', 'clay', 'final']
    assert not any(node in fake_comfy.prompts[2] for node in ('save_points', 'save_voxels', 'save_painted'))
    assert second.passed and [step['kind'] for step in second.build] == ['reference', 'cutout', 'voxels', 'clay', 'painted', 'final']
    assert any('preview points skipped' in note for note in notes)


def test_forced_rerun_drops_stale_build_files(ready):
    with Foundry(ready) as foundry:
        first = foundry.generate(prompt='a clay jug', name='jug')
        stale = first.out_dir / 'build' / 'leftover.bin'
        stale.write_bytes(b'old')
        again = foundry.generate(prompt='a clay jug', name='jug', force=True)
    assert not stale.exists() and [step['kind'] for step in again.build] == ALL_KINDS


def test_image_input_with_alpha_gets_a_cutout_without_a_matte_graph(ready, fake_comfy, tmp_path):
    pixels = np.asarray(Image.open(subject_picture(tmp_path / 'lamp.png')).convert('RGBA')).copy()
    pixels[..., 3] = np.where(np.abs(pixels[..., :3].astype(int) - 236).sum(axis=2) > 30, 255, 0)
    Image.fromarray(pixels, 'RGBA').save(tmp_path / 'lamp.png')
    events = []
    with Foundry(ready) as foundry:
        result = foundry.generate(image=tmp_path / 'lamp.png', on_event=events.append)
    assert [event['kind'] for event in preview_events(events)] == ALL_KINDS
    assert all('MaskToImage' not in {node['class_type'] for node in graph.values()} for graph in fake_comfy.prompts)
    assert Image.open(result.out_dir / 'build' / 'cutout.png').mode == 'RGBA'


def test_cli_and_mcp_progress_ignore_preview_events(capsys):
    show = cli.stage_printer(False)
    show({'stage': 'camera', 'index': 2, 'status': 'preview', 'kind': 'points', 'path': '/x/points.glb', 'progress': None, 'seconds': None})
    assert capsys.readouterr().err == ''
    sent = io.StringIO()
    server = McpServer.__new__(McpServer)
    server.send = lambda message: sent.write(json.dumps(message))
    report = server.progress('token')
    report({'stage': 'camera', 'index': 2, 'status': 'preview', 'kind': 'points'})
    assert sent.getvalue() == ''
    report({'stage': 'camera', 'index': 2, 'status': 'done'})
    assert 'camera: done' in sent.getvalue()


def test_managed_comfy_loads_the_bundled_voxel_node(config, tmp_path):
    comfy = tmp_path / 'ComfyUI'
    comfy.mkdir()
    (comfy / 'main.py').write_text(FAKE_MAIN)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    managed = ManagedComfy(config.with_overrides(comfyui_dir=comfy, comfyui_python=Path(sys.executable), comfy_port=port), tmp_path / 'work')
    try:
        managed.start()
        argv = json.loads((comfy / 'argv.json').read_text())
    finally:
        managed.stop()
    listed = Path(argv[argv.index('--extra-model-paths-config') + 1]).read_text()
    assert 'custom_nodes' in listed and str(NODE_PACK) in listed
    source = (NODE_PACK / 'foundry3d_previews' / '__init__.py').read_text()
    assert 'Foundry3DSaveVoxels' in source and 'OUTPUT_NODE = True' in source


@pytest.fixture
def studio(ready):
    server, _ = make_server(ready, '127.0.0.1', 0, foundry_factory=lambda on_log: Foundry(ready, on_log=on_log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()
    server.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=20) as response:
        return response.status, response.headers, response.read()


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read())


def stream(url):
    heard = []
    with urllib.request.urlopen(url, timeout=30) as response:
        assert response.headers['Content-Type'] == 'text/event-stream'
        for line in response:
            if line.startswith(b'data: '):
                heard.append(json.loads(line[6:]))
    return heard


def test_job_events_stream_stage_updates_and_preview_links(studio):
    job = post(studio + '/api/jobs', {'prompt': 'bronze bell'})
    assert job['previews'] == [] and job['version'] >= 0
    heard = stream(f"{studio}/api/jobs/{job['id']}/events")
    assert heard[-1]['status'] == 'done' and heard[-1]['asset']['name'] == 'bronze-bell'
    versions = [snapshot['version'] for snapshot in heard]
    assert versions == sorted(set(versions))
    shown = heard[-1]['previews']
    assert [entry['kind'] for entry in shown] == ALL_KINDS
    assert [entry['label'] for entry in shown][2:5] == ['3D depth point cloud', '32³ voxel structure', 'Clay sculpt']
    assert [entry['index'] for entry in shown] == [0, 1, 2, 4, 5, 6, 7] and all(entry['at'] >= 0 for entry in shown)
    assert shown[1]['box'] and shown[3]['url'] == '/files/bronze-bell/build/voxels.json'
    kinds = {'reference': 'image/png', 'cutout': 'image/png', 'points': 'model/gltf-binary', 'voxels': 'application/json', 'clay': 'model/gltf-binary', 'painted': 'model/gltf-binary', 'final': 'model/gltf-binary'}
    for entry in shown:
        status, headers, body = get(studio + entry['url'])
        assert status == 200 and headers['Content-Type'] == kinds[entry['kind']] and len(body) > 100, entry
    assert json.loads(get(studio + shown[3]['url'])[2])['resolution'] == 32
    replayed = stream(f"{studio}/api/jobs/{job['id']}/events")
    assert len(replayed) == 1 and replayed[0]['status'] == 'done'
    with pytest.raises(urllib.error.HTTPError) as missing:
        get(studio + '/api/jobs/nope/events')
    assert missing.value.code == 404


def test_build_endpoint_and_asset_summary_list_the_replay_steps(studio):
    job = post(studio + '/api/jobs', {'prompt': 'stone idol'})
    stream(f"{studio}/api/jobs/{job['id']}/events")
    build = json.loads(get(studio + '/api/assets/stone-idol/build')[2])
    assert build['name'] == 'stone-idol' and [step['kind'] for step in build['steps']] == ALL_KINDS
    assert build['steps'][0]['url'] == '/files/stone-idol/reference.png' and build['steps'][-1]['url'] == '/files/stone-idol/stone-idol.glb'
    assert build['steps'][5] == {'kind': 'painted', 'stage': 'texture', 'index': 6, 'label': 'PBR textures', 'url': '/files/stone-idol/build/painted.glb'}
    assert json.loads(get(studio + '/api/assets/stone-idol')[2])['build'] == build['steps']
    assert json.loads(get(studio + '/api/assets')[2])['assets'][0]['build'] == build['steps']
    presets = json.loads(get(studio + '/api/presets')[2])
    assert [step['kind'] for step in presets['build']] == ALL_KINDS and presets['build'][3]['index'] == 4
    for path in ('/api/assets/nope/build', '/api/assets/..%2F..%2Fetc/build'):
        with pytest.raises(urllib.error.HTTPError) as missing:
            get(studio + path)
        assert missing.value.code == 404


def test_failed_job_closes_its_event_stream(studio):
    job = post(studio + '/api/jobs', {'prompt': 'x', 'options': {'tris': 5}})
    heard = stream(f"{studio}/api/jobs/{job['id']}/events")
    assert heard[-1]['status'] == 'failed' and 'triangle budget' in heard[-1]['error'] and heard[-1]['previews'] == []


def test_assets_without_a_saved_build_still_load(studio, ready):
    job = post(studio + '/api/jobs', {'prompt': 'old relic'})
    stream(f"{studio}/api/jobs/{job['id']}/events")
    manifest = ready.output_dir / 'old-relic' / 'asset.json'
    saved = json.loads(manifest.read_text())
    saved.pop('build')
    manifest.write_text(json.dumps(saved))
    assert json.loads(get(studio + '/api/assets/old-relic/build')[2]) == {'name': 'old-relic', 'steps': []}
    saved['build'] = [{'kind': 'clay', 'file': 'build/gone.glb'}, {'kind': 'mystery', 'file': 'asset.json'}, {'kind': 'final', 'file': saved['glb']}]
    manifest.write_text(json.dumps(saved))
    assert [step['kind'] for step in json.loads(get(studio + '/api/assets/old-relic/build')[2])['steps']] == ['final']


def test_studio_serves_the_materialization_script(studio):
    status, headers, body = get(studio + '/static/materialize.js')
    assert status == 200 and headers['Content-Type'].startswith('text/javascript') and b'InstancedMesh' in body and b'clippingPlanes' in body
    page = get(studio + '/')[2]
    script = get(studio + '/static/app.js')[2]
    assert b'/static/app.js' in page and b"from '/static/materialize.js'" in script and b'materializer.step(' in script
    assert b'id="stage-badge"' not in page and b'id="tool-replay"' not in page


def test_point_cloud_drops_stray_depths(tmp_path):
    source = build_depth_glb(tmp_path / 'depth.glb', side=24, backdrop=0)
    document, binary = read_glb(source)
    spots = np.frombuffer(binary, dtype=np.float32, count=24 * 24 * 3).reshape(-1, 3).copy()
    spots[:5, 2] = -40.0
    previews.write_glb(tmp_path / 'stray.glb', document, spots.tobytes() + binary[spots.nbytes:])
    points, _ = previews.point_cloud((tmp_path / 'stray.glb').read_bytes())
    assert len(points) == 24 * 24 - 5 and np.ptp(points[:, 2]) < 0.5
