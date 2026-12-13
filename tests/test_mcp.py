import json
import subprocess
import sys

from foundry3d.mcp_server import TOOL_NAMES, McpServer
from foundry3d.pipeline import Foundry


def call(server, method, params=None, ident=1):
    return server.handle({'jsonrpc': '2.0', 'id': ident, 'method': method, 'params': params or {}})


def test_initialize_negotiates_protocol_and_announces_tools(config):
    reply = call(McpServer(config), 'initialize', {'protocolVersion': '2025-03-26', 'capabilities': {}, 'clientInfo': {'name': 't', 'version': '0'}})
    assert reply['result']['protocolVersion'] == '2025-03-26'
    assert reply['result']['serverInfo']['name'] == 'foundry3d' and 'tools' in reply['result']['capabilities']
    assert 'preview_sheet' in reply['result']['instructions']
    assert call(McpServer(config), 'initialize', {'protocolVersion': '1999-01-01'})['result']['protocolVersion'] == '2025-06-18'


def test_tool_discovery_lists_the_five_tools_with_schemas(config):
    tools = call(McpServer(config), 'tools/list')['result']['tools']
    assert [tool['name'] for tool in tools] == ['generate_3d_asset', 'image_to_3d_asset', 'inspect_3d_asset', 'list_material_presets', 'check_environment']
    by_name = {tool['name']: tool for tool in tools}
    generate = by_name['generate_3d_asset']['inputSchema']
    assert generate['required'] == ['prompt'] and {'prompt', 'tris', 'material', 'plinth', 'out_dir'} <= set(generate['properties'])
    assert generate['properties']['material']['default'] == 'native' and generate['properties']['plinth']['default'] == 'none'
    assert by_name['image_to_3d_asset']['inputSchema']['required'] == ['image_path']
    assert all(tool['description'] and tool['inputSchema']['type'] == 'object' for tool in tools)


def test_notifications_get_no_reply_and_unknown_methods_get_an_error(config):
    server = McpServer(config)
    assert server.handle({'jsonrpc': '2.0', 'method': 'notifications/initialized'}) is None
    assert call(server, 'ping')['result'] == {}
    assert call(server, 'resources/list')['error']['code'] == -32601
    assert call(server, 'tools/call', {'name': 'melt_gpu'})['error']['code'] == -32602


def test_list_material_presets_and_inspect_need_no_gpu(config, cube_glb):
    server = McpServer(config)
    presets = call(server, 'tools/call', {'name': 'list_material_presets', 'arguments': {}})['result']
    assert presets['isError'] is False and presets['structuredContent']['default_material'] == 'native'
    assert json.loads(presets['content'][0]['text']) == presets['structuredContent']
    report = call(server, 'tools/call', {'name': 'inspect_3d_asset', 'arguments': {'glb_path': str(cube_glb)}})['result']
    assert report['structuredContent']['passed'] and report['structuredContent']['triangles'] == 12


def test_generate_tool_runs_the_pipeline_and_reports_progress(ready, tmp_path):
    sent = []
    server = McpServer(ready, foundry_factory=lambda: Foundry(ready), send=sent.append)
    reply = call(server, 'tools/call', {'name': 'generate_3d_asset', 'arguments': {'prompt': 'iron lantern', 'tris': 3000, 'out_dir': str(tmp_path / 'lib')}, '_meta': {'progressToken': 'tok'}})
    result = reply['result']
    assert result['isError'] is False
    payload = result['structuredContent']
    assert payload['passed'] and payload['glb_path'].endswith('iron-lantern.glb') and payload['preview_sheet'].endswith('_sheet.jpg')
    assert 'look at it before accepting' in payload['review']
    assert sent and all(note['method'] == 'notifications/progress' and note['params']['progressToken'] == 'tok' for note in sent)
    assert sent[-1]['params']['progress'] == 8 and sent[-1]['params']['total'] == 8


def test_image_tool_maps_image_path(ready, tmp_path):
    from conftest import subject_picture
    picture = subject_picture(tmp_path / 'bowl.png')
    server = McpServer(ready, foundry_factory=lambda: Foundry(ready))
    result = call(server, 'tools/call', {'name': 'image_to_3d_asset', 'arguments': {'image_path': str(picture), 'material': 'marble', 'plinth': 'cylinder', 'out_dir': str(tmp_path / 'lib')}})['result']
    assert result['isError'] is False and result['structuredContent']['qa_report']['material'] == 'marble'


def test_tool_failures_are_results_not_protocol_errors(config, tmp_path):
    server = McpServer(config)
    missing = call(server, 'tools/call', {'name': 'inspect_3d_asset', 'arguments': {'glb_path': str(tmp_path / 'none.glb')}})['result']
    assert missing['isError'] is True and missing['structuredContent']['error'] == 'FoundryError'
    bad = call(server, 'tools/call', {'name': 'generate_3d_asset', 'arguments': {'prompt': 'x', 'material': 'plasma'}})['result']
    assert bad['isError'] is True and 'plasma' in bad['structuredContent']['message']


def test_check_environment_reports_fixes(config):
    report = call(McpServer(config), 'tools/call', {'name': 'check_environment', 'arguments': {}})['result']['structuredContent']
    assert report['ok'] is False and any(check['fix'] for check in report['checks'])


def test_stdio_server_speaks_only_json_rpc_on_stdout(cube_glb, tmp_path):
    messages = [
        {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 'pytest', 'version': '0'}}},
        {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
        {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
        {'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {'name': 'inspect_3d_asset', 'arguments': {'glb_path': str(cube_glb)}}},
        {'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call', 'params': {'name': 'list_material_presets', 'arguments': {}}},
    ]
    done = subprocess.run([sys.executable, '-m', 'foundry3d', 'mcp', '--cache-dir', str(tmp_path / 'c')], input='\n'.join(json.dumps(m) for m in messages) + '\nnot json\n', capture_output=True, text=True, timeout=60)
    assert done.returncode == 0
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [reply.get('id') for reply in replies] == [1, 2, 3, 4, None]
    assert all(reply['jsonrpc'] == '2.0' for reply in replies)
    assert tuple(tool['name'] for tool in replies[1]['result']['tools']) == TOOL_NAMES
    assert replies[2]['result']['structuredContent']['watertight'] is True
    assert replies[4]['error']['code'] == -32700
