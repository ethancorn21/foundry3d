from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import materials
from .config import load_config
from .errors import FoundryError, QualityError
from .finish_mesh import BASES, LEGACY_VIEWS, PROTECTIONS, VIEW_MODES, open_edges_of
from .graphs import ASPECTS, STAGES
from .prompt_to_image import DEFAULT_NEGATIVE

REMOTE_CHILD = 'FOUNDRY3D_REMOTE_CHILD'
FORWARDED = ('generate', 'setup', 'doctor', 'refine')
MARKS = {'ok': '✓', 'warn': '!', 'fail': '✗', 'done': '✓', 'cached': '✓', 'skipped': '-', 'failed': '✗', 'running': '…'}
TINTS = {'ok': 32, 'done': 32, 'cached': 36, 'warn': 33, 'skipped': 90, 'fail': 31, 'failed': 31, 'running': 34}


def paint(text: str, status: str, stream) -> str:
    return f'\033[{TINTS.get(status, 0)}m{text}\033[0m' if stream.isatty() and not os.environ.get('NO_COLOR') else text


def say(text: str = ''):
    print(text, file=sys.stderr, flush=True)


def emit(payload: dict):
    print(json.dumps(payload, indent=1), flush=True)


def environment_options() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    group = shared.add_argument_group('environment')
    group.add_argument('--comfy-url', help='use a running ComfyUI server (for example http://gpu-box:8188) instead of starting one')
    group.add_argument('--comfyui-dir', help='ComfyUI checkout to start locally')
    group.add_argument('--comfyui-python', help='Python interpreter that runs ComfyUI')
    group.add_argument('--blender', help='Blender 4.2+ executable')
    group.add_argument('--models-dir', help="ComfyUI's models folder")
    group.add_argument('--cache-dir', help='where reference pictures and raw meshes are cached')
    group.add_argument('--remote-cmd', help='run this whole command through a wrapper on a GPU machine, for example "ssh gpu-box" or "srun --gres=gpu:1"')
    group.add_argument('--gpu', help='GPU index to run on, or auto (default: the card with the most free memory)')
    group.add_argument('--local', action='store_true', help='run on this machine even when a GPU machine is linked')
    return shared


def build_parser() -> argparse.ArgumentParser:
    shared = environment_options()
    parser = argparse.ArgumentParser(prog='foundry3d', description='Text prompt or picture to a game-ready, quality-checked 3D asset, entirely on your own hardware.')
    parser.add_argument('--version', action='version', version='foundry3d 0.1.0')
    commands = parser.add_subparsers(dest='command', required=True)

    generate = commands.add_parser('generate', parents=[shared], help='make a 3D asset from a prompt or a picture')
    generate.add_argument('prompt', nargs='?', help='what to make, for example "carved wooden tankard with iron bands"')
    generate.add_argument('--image', help='start from this picture of one object instead of a prompt')
    generate.add_argument('--out', help='folder that receives one subfolder per asset (default ~/.foundry3d/assets)')
    generate.add_argument('--name', help='asset name; default is taken from the prompt or picture')
    generate.add_argument('--tris', type=int, default=15000, help='triangle budget of the finished mesh (default 15000)')
    generate.add_argument('--material', default='native', help=f"surface: {', '.join(materials.MATERIALS)} (default native)")
    generate.add_argument('--plinth', default='none', choices=list(materials.PLINTHS), help='pedestal under the object (default none)')
    generate.add_argument('--plinth-height', type=float, default=0.05, help='pedestal height as a share of the object size (default 0.05)')
    generate.add_argument('--plinth-color', help='pedestal colour as hex, for example #6b6257 (default: matched to the object)')
    generate.add_argument('--texture-res', type=int, default=2048, choices=materials.TEXTURE_SIZES, help='baked texture size in pixels (default 2048)')
    generate.add_argument('--seed', type=int, default=42)
    generate.add_argument('--negative', default=DEFAULT_NEGATIVE, help='negative prompt for the reference picture; only acts when --guidance is above 1')
    generate.add_argument('--aspect', default='1:1', choices=list(ASPECTS), help='reference picture aspect ratio (default 1:1)')
    generate.add_argument('--guidance', type=float, default=1.0, help='classifier-free guidance for the reference picture (default 1.0, the turbo setting)')
    generate.add_argument('--raw-prompt', action='store_true', help='send the prompt as written, without the studio-photograph wrapper')
    generate.add_argument('--roughness-scale', type=float, default=1.0)
    generate.add_argument('--metallic-scale', type=float, default=1.0)
    generate.add_argument('--ao-strength', type=float, default=0.5, help='strength of the baked cavity occlusion, 0 to 1 (default 0.5)')
    generate.add_argument('--base', default='auto', help=f"what to do under the object: {', '.join(BASES)}, or a cut height as a share of the height (default auto: trim the soles flat)")
    generate.add_argument('--no-level', action='store_true', help='keep the generated tilt instead of levelling the object onto its base')
    generate.add_argument('--align', action='store_true', help='turn the long horizontal axis onto x')
    generate.add_argument('--yaw', type=float, default=0.0, help='turn the object about the vertical axis, in degrees')
    generate.add_argument('--size', type=float, default=1.0, help='longest dimension of the object in metres (default 1.0)')
    generate.add_argument('--protect', default='thin', choices=PROTECTIONS, help='what decimation spares: thin features, the top (heads), or nothing (default thin)')
    generate.add_argument('--protect-strength', type=float, default=0.5)
    generate.add_argument('--voxels', type=int, default=1536, choices=(512, 1024, 1536, 2048), help='O-Voxel resolution of the shape stage (default 1536 with a 1024 cage; 1024 drafts with a 768 cage; 2048 uses a 1280 cage and needs more than 24 GB of VRAM headroom for some subjects)')
    generate.add_argument('--no-views', action='store_true', help='skip the 7-angle contact sheet')
    generate.add_argument('--views', default='all', choices=VIEW_MODES, help='all: 7 angles and a contact sheet (default); thumb: one small quarter view; none: no renders')
    generate.add_argument('--force', action='store_true', help='ignore cached pictures, meshes and assets')
    generate.add_argument('--strict', action='store_true', help='fail (exit 2) unless the mesh is closed, grounded and within budget; by default a mesh that could not be fully closed is still finished and marked WARN')
    generate.add_argument('--part', help='build this named detail on its own at full resolution and attach it flush, for example "antique brass lock clasp"')
    generate.add_argument('--json', action='store_true', help='print one JSON document on stdout and nothing else')

    refine = commands.add_parser('refine', parents=[shared], help='sharpen the most detailed regions of an asset with close-up Qwen-Image passes and MoGe-2 normals')
    refine.add_argument('target', help='asset folder, asset name in the output folder, asset.json or .glb file')
    refine.add_argument('--out', help='write a refined copy into this folder and leave the original untouched (for A/B comparison)')
    refine.add_argument('--zones', type=int, default=2, help='how many high-detail regions to refine, 1 to 4 (default 2)')
    refine.add_argument('--resolution', type=int, default=1024, help='close-up render size in pixels (default 1024)')
    refine.add_argument('--texture-res', type=int, choices=materials.TEXTURE_SIZES, help='upgrade the base colour and normal atlas to this size while projecting (default: keep)')
    refine.add_argument('--prompt', help="what the object is (default: the asset's prompt, or its name)")
    refine.add_argument('--normal-strength', type=float, default=0.0, help='how much synthesized surface detail enters the normal map, 0 to 1; 0 skips MoGe-2 (default 0.0)')
    refine.add_argument('--seed', type=int, default=42)
    refine.add_argument('--views', default='all', choices=VIEW_MODES, help='re-render all 7 angles and the sheet (default), one quarter thumbnail, or none')
    refine.add_argument('--json', action='store_true', help='print one JSON document on stdout and nothing else')

    inspect = commands.add_parser('inspect', help='quality report for any .glb file')
    inspect.add_argument('glb')
    inspect.add_argument('--json', action='store_true')

    setup = commands.add_parser('setup', parents=[shared], help='download the model checkpoints into ComfyUI')
    setup.add_argument('--dry-run', action='store_true', help='show what would be downloaded')
    setup.add_argument('--only', nargs='*', help='limit to these checkpoint keys or file names')
    setup.add_argument('--json', action='store_true')

    doctor = commands.add_parser('doctor', parents=[shared], help='check GPU, ComfyUI, checkpoints and Blender')
    doctor.add_argument('--deep', action='store_true', help='start ComfyUI and validate every graph input')
    doctor.add_argument('--json', action='store_true')

    serve = commands.add_parser('serve', parents=[shared], help='open the local web studio')
    serve.add_argument('--port', type=int, default=7860)
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--out', help='asset library folder (default ~/.foundry3d/assets)')
    serve.add_argument('--pair', action='store_true', help='let other machines on the LAN or tailnet link to this studio with a one-time pairing code')

    link = commands.add_parser('link', help='link a GPU machine: an SSH host, or a URL with a pairing code')
    link.add_argument('target', nargs='?', help='SSH host such as gpu-box or user@10.0.0.5, or with --code a URL such as http://10.0.0.5:7860')
    link.add_argument('--code', help='pairing code printed by `foundry3d serve --pair` on the GPU machine')
    link.add_argument('--port', type=int, default=7860, help='studio port on the GPU machine (default 7860)')
    link.add_argument('--gpu', help='GPU index to use on the GPU machine (default: the card with the most free memory)')
    link.add_argument('--sync', action='store_true', help='copy this checkout\'s src/ to the remote editable checkout and restart its studio')
    link.add_argument('--restart', action='store_true', help='restart the studio on the GPU machine')
    link.add_argument('--status', action='store_true', help='show the current link without changing it')
    link.add_argument('--json', action='store_true')

    unlink = commands.add_parser('unlink', help='forget the linked GPU machine and run on this one again')
    unlink.add_argument('--json', action='store_true')

    commands.add_parser('mcp', parents=[shared], help='run the MCP server on stdio for AI agents')

    listing = commands.add_parser('materials', help='list material presets and plinths')
    listing.add_argument('--json', action='store_true')
    return parser


def config_from(args) -> 'Config':
    overrides = {key: getattr(args, key, None) for key in ('comfy_url', 'comfyui_dir', 'comfyui_python', 'blender', 'models_dir', 'cache_dir', 'remote_cmd', 'gpu')}
    if getattr(args, 'out', None) and args.command == 'serve':
        overrides['output_dir'] = args.out
    return load_config(overrides)


def strip_remote(argv: list[str]) -> list[str]:
    kept, skip = [], False
    for word in argv:
        if skip:
            skip = False
        elif word == '--remote-cmd':
            skip = True
        elif not word.startswith('--remote-cmd='):
            kept.append(word)
    return kept


def run_remote(config, argv: list[str]) -> int:
    command = [*config.remote_cmd, 'foundry3d', *strip_remote(argv)]
    say(f"running remotely: {' '.join(command)}")
    return subprocess.run(command, env={**os.environ, REMOTE_CHILD: '1'}).returncode


def stage_printer(quiet: bool):
    titles = {key: f'{k + 1}/{len(STAGES)} {title} ({model})' for k, (key, title, model) in enumerate(STAGES)}
    last = {}

    def show(event):
        if quiet or event['status'] == 'preview' or event['status'] == 'running' and (event.get('progress') is not None or last.get(event['stage']) == 'running'):
            return
        last[event['stage']] = event['status']
        took = f" {event['seconds']:.1f}s" if event.get('seconds') and event['status'] == 'done' else ''
        note = f" {event['status']}" if event['status'] in ('cached', 'skipped', 'failed') else ''
        say(paint(f"  {MARKS[event['status']]} {titles[event['stage']]}{note}{took}", event['status'], sys.stderr))
    return show


def command_generate(args, config) -> int:
    from .pipeline import Foundry
    if bool(args.prompt) == bool(args.image):
        raise FoundryError('give a prompt or --image, not both and not neither')
    if not args.json:
        say(f"foundry3d: {args.prompt or args.image}")
    foundry = Foundry(config, on_log=(lambda text: None) if args.json else (lambda text: say(f'    {text}')))
    try:
        result = foundry.generate(
            prompt=args.prompt, image=args.image, on_event=stage_printer(args.json), out_dir=args.out, name=args.name, tris=args.tris, material=args.material,
            plinth=args.plinth, plinth_height=args.plinth_height, plinth_color=args.plinth_color, texture_res=args.texture_res, seed=args.seed,
            negative_prompt=args.negative, aspect=args.aspect, guidance=args.guidance, raw_prompt=args.raw_prompt, roughness_scale=args.roughness_scale,
            metallic_scale=args.metallic_scale, ao_strength=args.ao_strength, base=args.base, level=not args.no_level, align=args.align, yaw=args.yaw,
            size=args.size, protect=args.protect, protect_strength=args.protect_strength, voxels=args.voxels, views=False if args.no_views else LEGACY_VIEWS.get(args.views, args.views), force=args.force, strict=args.strict, part=args.part,
        )
    finally:
        foundry.close()
    if args.json:
        emit({'ok': True, **result.to_dict()})
        return 0
    qa = result.qa_report
    say()
    warned = result.verdict == 'warn'
    say(paint(f"  {'WARN' if warned else 'PASS'}  {qa['triangles']:,} triangles, {qa['solids']} solid(s), {open_edges_of(qa)} non-manifold edges, z min {qa['zMin']:.3f}", 'warn' if warned else 'ok', sys.stderr))
    for problem in qa.get('problems', []) if warned else []:
        say(paint(f'  ! {problem}', 'warn', sys.stderr))
    print(f'asset      {result.glb_path}')
    if result.preview_sheet:
        print(f'sheet      {result.preview_sheet}')
    print(f'report     {result.out_dir / (result.name + ".json")}')
    print(f"time       {result.timings.get('total', 0):.0f}s{' (cached)' if result.cached else ''}")
    return 0


def command_refine(args, config) -> int:
    from .refine import refine_asset
    if not args.json:
        say(f'foundry3d refine: {args.target}')
    result = refine_asset(
        config, args.target, zones=args.zones, resolution=args.resolution, texture_res=args.texture_res, prompt=args.prompt, normal_strength=args.normal_strength,
        seed=args.seed, out_dir=args.out, views=args.views, on_log=(lambda text: None) if args.json else (lambda text: say(f'    {text}')),
    )
    if args.json:
        emit({'ok': True, **result})
        return 0
    say()
    for zone in result['zones']:
        share = f"{100 * zone['scale_share']:.0f}% of the object" if zone.get('scale_share') else 'close-up'
        say(paint(f"  {MARKS['done']} zone {zone['index']}: {zone['view']} view, {share}, {zone['texels']:,} texels{' + normals' if zone['normal'] else ''}", 'done', sys.stderr))
    for problem in result['geometry_drift']:
        say(paint(f'  ! geometry {problem}', 'warn', sys.stderr))
    print(f"asset      {result['glb_path']}")
    if result['preview_sheet']:
        print(f"sheet      {result['preview_sheet']}")
    print(f"textures   {result['texture_size']} px, {result['refined_texels']:,} texels refined")
    if result['copied']:
        print(f"original   {result['source_glb']}")
    print(f"time       {result['timings'].get('total', 0):.0f}s")
    return 0


def refine_over_ssh(args, config, argv) -> int:
    from . import remote
    from .refine import resolve_target, staged
    source = resolve_target(config, args.target)
    destination = Path(args.out).expanduser().resolve() if args.out else source['folder']
    if source['manifest']:
        return remote.refine_over_ssh(config, argv, args.target, source['folder'], destination, quiet=args.json)
    with tempfile.TemporaryDirectory(prefix='foundry3d-upload-') as holder:
        packed = staged(source, Path(holder) / source['name'])
        return remote.refine_over_ssh(config, argv, args.target, packed['folder'], destination, quiet=args.json)


def command_inspect(args) -> int:
    from .inspect_glb import inspect_glb
    report = inspect_glb(Path(args.glb))
    if args.json:
        emit({'ok': report['passed'], **report})
        return 0 if report['passed'] else 1
    verdict = 'PASS' if report['passed'] else 'FAIL'
    print(paint(f"{verdict}  {report['file']}", 'ok' if report['passed'] else 'fail', sys.stdout))
    vram = report['vramEstimateMB']
    for label, value in (
        ('triangles', f"{report['triangles']:,}"), ('vertices', f"{report['vertices']:,}"), ('closed solids', report['solids']),
        ('non-manifold edges', report['nonManifoldEdges']), ('inside-out solids', report['insideOutSolids']), ('winding faults', report['misorientedEdges']),
        ('size (x, y, z)', ' x '.join(f'{v:.4f}' for v in report['size'])), ('z min', f"{report['zMin']:.6f}"),
        ('tangents', 'MikkTSpace TANGENT on every primitive' if report['hasTangents'] else 'none (engines will derive their own)'),
        ('textures', ', '.join(f"{'/'.join(t['roles']) or 'unused'} {t.get('width')}x{t.get('height')}" for t in report['textures']) or 'none'),
        ('VRAM estimate', f"{vram['total']} MB uncompressed ({vram['geometry']} MB geometry), about {round(vram['geometry'] + vram['texturesBlockCompressed'], 2)} MB block-compressed"),
        ('file size', f"{report['fileBytes'] / 2 ** 20:.2f} MB"),
    ):
        print(f'  {label:<20}{value}')
    for problem in report['problems']:
        print(paint(f'  ✗ {problem}', 'fail', sys.stdout))
    for warning in report['warnings']:
        print(paint(f'  ! {warning}', 'warn', sys.stdout))
    return 0 if report['passed'] else 1


def command_setup(args, config) -> int:
    from .setup_models import setup
    seen = {}

    def progress(checkpoint, have):
        share = int(have * 20 / checkpoint.size)
        if seen.get(checkpoint.key) != share:
            seen[checkpoint.key] = share
            say(f'    {checkpoint.filename} {have / 1e9:.2f} / {checkpoint.size / 1e9:.2f} GB')

    report = setup(config, args.only, args.dry_run, None if args.json else progress, None if args.json else say)
    if args.json:
        emit({'ok': True, **report})
        return 0
    print(f"models folder  {report['models_dir']}")
    for entry in report['checkpoints']:
        print(f"  {entry['action']:<15}{entry['bytes'] / 1e9:6.2f} GB  {entry['file']}  [{entry['license']}]")
    if args.dry_run:
        print(f"to download    {report['pending_bytes'] / 1e9:.1f} GB (free on disk: {report['free_bytes'] / 1e9:.0f} GB)")
    return 0


def linked_doctor(config) -> dict:
    from . import remote
    from .setup_models import check
    try:
        report = remote.remote_get(config, '/api/environment')
    except FoundryError as problem:
        return {'ok': False, 'checks': [check('link', 'fail', str(problem), f'Pair again with `foundry3d link {config.remote_url} --code XXXX-XXXX`, or `foundry3d unlink`.')], 'linked': config.remote_url}
    link = check('link', 'ok', f'paired with {config.remote_url}; the checks below ran there')
    return {**report, 'checks': [link, *report.get('checks', [])], 'linked': config.remote_url}


def command_doctor(args, config) -> int:
    from .setup_models import doctor
    report = linked_doctor(config) if config.remote_url and not args.local and not args.comfy_url else doctor(config, args.deep)
    if args.json:
        emit(report)
        return 0 if report['ok'] else 1
    for entry in report['checks']:
        print(paint(f"{MARKS[entry['status']]} {entry['name']:<16}{entry['detail']}", entry['status'], sys.stdout))
        if entry['fix'] and entry['status'] != 'ok':
            print(f"  {'':<16}fix: {entry['fix']}")
    print(paint('ready' if report['ok'] else 'not ready', 'ok' if report['ok'] else 'fail', sys.stdout))
    return 0 if report['ok'] else 1


def describe_gpu(card: dict | None) -> str:
    if not card:
        return 'none found'
    free = f", {card['free_gb']} GB free" if card.get('free_gb') is not None else ''
    return f"{card.get('index', '?')}: {card['name']} {card['total_gb']} GB{free}"


def print_status(report: dict):
    if report['linked'] == 'ssh':
        print(f"linked     {report['remote_host']} over SSH (studio port {report['remote_port']})")
        print(f"remote     {report['remote_bin'] or 'foundry3d'}")
    elif report['linked'] == 'url':
        print(f"linked     {report['remote_url']} ({'reachable' if report.get('reachable') else 'not answering'})")
    else:
        print('linked     nothing; foundry3d runs on this machine')
    print(f"config     {report['config_file'] or report['link_file']}")
    if report['shadowed']:
        print(paint(f"  ! {report['config_file']} is read before {report['link_file']}, where links are saved", 'warn', sys.stdout))
    if report['local_studio']:
        print('studio     http://127.0.0.1:7860 is live')


def print_link(result: dict):
    from .config import find_config_file
    if result['linked'] == 'url':
        print(f"linked     {result['url']}" + (f" ({result['hostname']})" if result.get('hostname') else ''))
        if result.get('gpu'):
            print(f"gpu        {result['gpu']}")
    else:
        probe, server = result['probe'], result['server']
        cards = {str(card.get('index')): card for card in probe.get('gpus') or []}
        card = cards.get(str(server.get('gpu'))) if server.get('gpu') is not None else probe.get('best_gpu')
        print(f"linked     {result['host']} ({probe.get('hostname')}) over SSH")
        print(f"gpu        {describe_gpu(card)}")
        print(f"remote     {probe.get('foundry3d_bin')} ({probe.get('foundry3d_version') or 'unknown version'})")
        state = 'already running' if not server['started'] else f"started ({server.get('mode') or 'background'})"
        print(f"studio     {state} on {result['host']}:{result['port']}")
    print(f"config     {result['config']}")
    active = find_config_file()
    if active and Path(active).resolve() != Path(result['config']).resolve():
        print(paint(f'  ! {active} is read first and may override this link', 'warn', sys.stdout))
    print('next       foundry3d serve    (studio at http://127.0.0.1:7860, running on the GPU machine)')


def command_link(args) -> int:
    from . import remote
    if args.status:
        report = remote.link_status(load_config(detect=False))
        if args.json:
            emit({'ok': True, **report})
        else:
            print_status(report)
        return 0
    if not args.target:
        raise FoundryError('give an SSH host (foundry3d link gpu-box) or a URL with --code, or ask for --status')
    if args.code:
        result = remote.link_url(args.target, args.code, port=args.port)
    elif '://' in args.target:
        raise FoundryError(f'linking {args.target} needs the pairing code printed by `foundry3d serve --pair` there: foundry3d link {args.target} --code XXXX-XXXX')
    else:
        result = remote.link_ssh(args.target, args.port, args.gpu, args.sync, args.restart, log=None if args.json else (lambda text: say(f'  {text}')))
    if args.json:
        emit({'ok': True, **result})
    else:
        print_link(result)
    return 0


def command_unlink(args) -> int:
    from . import remote
    path = remote.unlink()
    if args.json:
        emit({'ok': True, 'config': str(path)})
    else:
        print(f'unlinked   foundry3d runs on this machine again ({path})')
    return 0


def command_serve(args, config) -> int:
    from . import remote
    local = args.local or args.pair or bool(args.comfy_url) or bool(os.environ.get(REMOTE_CHILD))
    if not local and config.remote_host:
        return remote.serve_via_ssh(config, args.host, args.port)
    if not local and config.remote_url:
        return remote.serve_via_proxy(config, args.host, args.port)
    if not config.comfy_url:
        from .setup_models import local_gpus
        if not local_gpus():
            say('tip: no local GPU found; pick a GPU machine from Settings in the studio, or run `foundry3d link <ssh-host>`')
    from .web.server import serve
    return serve(config, args.host, args.port, pair=args.pair)


def forwards_over_ssh(args, config) -> bool:
    return bool(config.remote_host) and not config.remote_cmd and not os.environ.get(REMOTE_CHILD) and not args.local and not args.comfy_url and args.command in FORWARDED


def command_materials(args) -> int:
    if args.json:
        emit({'materials': materials.list_materials(), 'plinths': materials.PLINTHS})
        return 0
    for entry in materials.MATERIALS.values():
        print(f'{entry.name:<12}{entry.summary}')
    print()
    for name, summary in materials.PLINTHS.items():
        print(f'{name:<12}{summary}')
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    wants_json = getattr(args, 'json', False)
    try:
        if args.command == 'inspect':
            return command_inspect(args)
        if args.command == 'materials':
            return command_materials(args)
        if args.command == 'link':
            return command_link(args)
        if args.command == 'unlink':
            return command_unlink(args)
        config = config_from(args)
        if config.remote_cmd and not os.environ.get(REMOTE_CHILD) and args.command in FORWARDED:
            return run_remote(config, argv)
        if forwards_over_ssh(args, config):
            from . import remote
            if args.command == 'generate':
                return remote.generate_over_ssh(config, argv, quiet=args.json)
            if args.command == 'refine':
                return refine_over_ssh(args, config, argv)
            return remote.run_over_ssh(config, argv)
        if args.command == 'generate':
            return command_generate(args, config)
        if args.command == 'refine':
            return command_refine(args, config)
        if args.command == 'setup':
            return command_setup(args, config)
        if args.command == 'doctor':
            return command_doctor(args, config)
        if args.command == 'serve':
            return command_serve(args, config)
        if args.command == 'mcp':
            from .mcp_server import serve_stdio
            return serve_stdio(config)
    except (FoundryError, ValueError) as problem:
        if wants_json:
            emit({'ok': False, 'error': type(problem).__name__, 'message': str(problem), 'quality_gate': isinstance(problem, QualityError)})
        else:
            say(paint(f'foundry3d: {problem}', 'fail', sys.stderr))
        return 2 if isinstance(problem, QualityError) else 1
    except KeyboardInterrupt:
        say('stopped')
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
