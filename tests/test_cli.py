import json
import subprocess
import sys

import pytest

from conftest import subject_picture
from foundry3d import cli
from foundry3d.cli import main, strip_remote


def run(argv, ready, capsys):
    code = main([*argv, '--comfy-url', ready.comfy_url, '--blender', str(ready.blender), '--cache-dir', str(ready.cache_dir)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_generate_json_prints_exactly_one_document(ready, capsys, tmp_path):
    code, out, err = run(['generate', 'ornate terracotta oil lamp', '--out', str(tmp_path / 'lib'), '--tris', '4000', '--json'], ready, capsys)
    assert code == 0 and err == ''
    result = json.loads(out)
    assert result['ok'] and result['passed'] and result['name'] == 'ornate-terracotta-oil-lamp'
    assert result['glb_path'].endswith('ornate-terracotta-oil-lamp.glb') and result['preview_sheet'].endswith('_sheet.jpg')
    assert result['settings']['tris'] == 4000 and result['settings']['material'] == 'native' and result['settings']['plinth'] == 'none'
    assert set(result['views']) == {'front', 'quarter', 'side', 'back', 'top', 'detail', 'base_contact'}


def test_generate_text_output_reports_stages_and_paths(ready, capsys, tmp_path):
    code, out, err = run(['generate', 'a jug', '--out', str(tmp_path / 'lib'), '--material', 'bronze', '--plinth', 'slab'], ready, capsys)
    assert code == 0
    assert 'asset ' in out and 'sheet ' in out and out.strip().splitlines()[0].endswith('a-jug.glb')
    assert '8/8 Game-ready finish (Blender)' in err and 'PASS' in err


def test_generate_from_image(ready, capsys, tmp_path):
    picture = subject_picture(tmp_path / 'vase.png')
    code, out, _ = run(['generate', '--image', str(picture), '--out', str(tmp_path / 'lib'), '--json'], ready, capsys)
    assert code == 0 and json.loads(out)['name'] == 'vase'


def test_errors_are_json_when_json_is_asked_for(ready, capsys, tmp_path):
    code, out, err = run(['generate', 'a jug', '--material', 'unobtainium', '--json'], ready, capsys)
    assert code == 1 and err == ''
    assert json.loads(out) == {'ok': False, 'error': 'ValueError', 'message': json.loads(out)['message'], 'quality_gate': False}
    assert 'unobtainium' in json.loads(out)['message']


def test_prompt_and_image_together_are_refused(ready, capsys, tmp_path):
    code, out, _ = run(['generate', 'a jug', '--image', str(tmp_path / 'x.png'), '--json'], ready, capsys)
    assert code == 1 and json.loads(out)['ok'] is False


def test_materials_listing(capsys):
    assert main(['materials', '--json']) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing['materials'][0]['name'] == 'native' and set(listing['plinths']) == {'none', 'beveled', 'slab', 'cylinder'}


def test_doctor_json_against_a_remote_server(ready, capsys):
    code, out, _ = run(['doctor', '--json'], ready, capsys)
    report = json.loads(out)
    by_name = {check['name']: check for check in report['checks']}
    assert by_name['comfyui']['status'] == 'ok' and by_name['comfyui nodes']['status'] == 'ok' and by_name['checkpoints']['status'] == 'ok' and by_name['gpu']['status'] == 'ok'
    assert by_name['blender']['status'] == 'fail' and code == 1
    assert report['config']['comfy_url']['source'] == 'argument'


def test_remote_cmd_reruns_the_command_through_the_wrapper(monkeypatch, capsys):
    calls = {}

    class Done:
        returncode = 7

    def fake_run(command, env):
        calls['command'], calls['child'] = command, env.get(cli.REMOTE_CHILD)
        return Done()
    monkeypatch.setattr(cli.subprocess, 'run', fake_run)
    monkeypatch.delenv(cli.REMOTE_CHILD, raising=False)
    assert main(['generate', 'a jug', '--remote-cmd', 'ssh gpu-box', '--tris', '900']) == 7
    assert calls['command'] == ['ssh', 'gpu-box', 'foundry3d', 'generate', 'a jug', '--tris', '900'] and calls['child'] == '1'
    assert strip_remote(['doctor', '--remote-cmd=ssh x', '--json']) == ['doctor', '--json']


def test_module_entry_point_and_help():
    done = subprocess.run([sys.executable, '-m', 'foundry3d', '--help'], capture_output=True, text=True)
    assert done.returncode == 0
    for command in ('generate', 'inspect', 'setup', 'doctor', 'serve', 'mcp'):
        assert command in done.stdout


@pytest.mark.parametrize('flag', ['--out', '--tris', '--material', '--plinth', '--texture-res', '--seed', '--json', '--image', '--strict'])
def test_generate_documents_every_promised_flag(flag, capsys):
    with pytest.raises(SystemExit):
        main(['generate', '--help'])
    assert flag in capsys.readouterr().out


def test_best_effort_is_the_default_and_prints_warn(torn, capsys, tmp_path):
    code, out, err = run(['generate', 'a pair of shoes', '--out', str(tmp_path / 'lib')], torn, capsys)
    assert code == 0 and 'WARN' in err and '4 non-manifold edges' in err and 'PASS' not in err
    assert out.strip().splitlines()[0].endswith('a-pair-of-shoes.glb')
    code, out, _ = run(['generate', 'a pair of shoes', '--out', str(tmp_path / 'lib'), '--json'], torn, capsys)
    assert code == 0 and json.loads(out)['verdict'] == 'warn' and json.loads(out)['passed'] is False


def test_strict_exits_2_on_the_quality_gate(torn, capsys, tmp_path):
    code, out, err = run(['generate', 'a pair of shoes', '--out', str(tmp_path / 'lib'), '--strict', '--json'], torn, capsys)
    assert code == 2 and json.loads(out)['quality_gate'] is True and '4 non-manifold edges' in json.loads(out)['message']


def test_generate_accepts_2048_voxels_and_sends_the_fine_cage(ready, capsys, tmp_path, fake_comfy):
    code, out, err = run(['generate', 'ornate brass lantern', '--out', str(tmp_path / 'lib'), '--tris', '4000', '--voxels', '2048', '--json'], ready, capsys)
    assert code == 0 and json.loads(out)['ok']
    shaped = [graph for graph in fake_comfy.prompts if 'solid' in graph]
    assert shaped and shaped[0]['upsample_stage']['inputs']['target_resolution'] == 2048
    assert (shaped[0]['solid']['inputs']['resolution'], shaped[0]['solid']['inputs']['project_back'], shaped[0]['solid']['inputs']['smooth_iters']) == (1280, 0.7, 3)
