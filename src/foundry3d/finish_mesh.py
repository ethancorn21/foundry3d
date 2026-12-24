from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .comfy import gpu_environment
from .config import Config
from .errors import ConfigError, FinishError, QualityError
from .inspect_glb import inspect_glb, link_occlusion
from .materials import PLINTHS, TEXTURE_SIZES, parse_colour, resolve_material

SCENE_SCRIPT = Path(__file__).parent / 'blender' / 'finish_scene.py'
VIEW_NAMES = ('front', 'quarter', 'side', 'back', 'top', 'detail', 'base_contact')
MINIMUM_BLENDER = (4, 2)
SHEET_COLUMNS = 4
SHEET_INK, SHEET_PAPER = (232, 234, 238), (22, 24, 28)
SHEET_VERDICTS = {'pass': ('PASS', (110, 200, 140)), 'warn': ('WARN', (230, 195, 92)), 'fail': ('FAIL', (235, 110, 100))}
TEXTURE_TAILS = ('_basecolor.jpg', '_orm.png', '_normal.png')
PROTECTIONS = ('thin', 'top', 'none')
BASES = ('auto', 'keep', 'strip')
VIEW_MODES = ('all', 'thumb', 'none')
LEGACY_VIEWS = {'all': True, 'none': False}
THUMB_VIEW = 'quarter'
RECIPE = 1


def views_mode(views) -> str:
    if isinstance(views, bool) or views is None:
        return 'all' if views else 'none'
    mode = str(views).strip().lower()
    if mode not in VIEW_MODES:
        raise ValueError(f"views '{views}' is not one of {', '.join(VIEW_MODES)} (or true / false)")
    return mode


@dataclass(frozen=True)
class FinishSettings:
    tris: int = 15000
    material: str = 'native'
    roughness_scale: float = 1.0
    metallic_scale: float = 1.0
    ao_strength: float = 0.5
    plinth: str = 'none'
    plinth_height: float = 0.05
    plinth_color: str | None = None
    base: str = 'auto'
    level: bool = True
    align: bool = False
    yaw: float = 0.0
    size: float = 1.0
    protect: str = 'thin'
    protect_strength: float = 0.5
    focus: float = 0.84
    zoom: float = 2.2
    texture: int = 2048
    views: bool | str = True
    strict: bool = False

    @property
    def views_mode(self) -> str:
        return views_mode(self.views)

    def validated(self) -> 'FinishSettings':
        resolve_material(self.material)
        views_mode(self.views)
        if self.plinth not in PLINTHS:
            raise ValueError(f"unknown plinth '{self.plinth}'; choose one of {', '.join(PLINTHS)}")
        if self.texture not in TEXTURE_SIZES:
            raise ValueError(f'texture size {self.texture} is not one of {TEXTURE_SIZES}')
        if self.protect not in PROTECTIONS:
            raise ValueError(f"unknown protection '{self.protect}'; choose one of {', '.join(PROTECTIONS)}")
        if self.base not in BASES:
            try:
                if not 0 < float(self.base) < 0.5:
                    raise ValueError
            except ValueError:
                raise ValueError(f"base '{self.base}' is not one of {', '.join(BASES)} or a cut height between 0 and 0.5") from None
        if not 200 <= self.tris <= 2000000:
            raise ValueError('the triangle budget must be between 200 and 2,000,000')
        if not 0 < self.plinth_height < 1:
            raise ValueError('plinth height is a share of the object size, between 0 and 1')
        if self.size <= 0:
            raise ValueError('size must be positive')
        parse_colour(self.plinth_color)
        return self

    def key(self) -> dict:
        return {'recipe': RECIPE, **asdict(self)}


@dataclass(frozen=True)
class FinishResult:
    glb: Path
    card: dict
    textures: dict
    views: dict
    sheet: Path | None
    inspection: dict
    seconds: float
    log: list


def blender_version(blender: Path) -> tuple[int, ...] | None:
    try:
        run = subprocess.run([str(blender), '--version'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r'Blender (\d+)\.(\d+)(?:\.(\d+))?', run.stdout)
    return tuple(int(part) for part in found.groups(default='0')) if found else None


def scene_spec(settings: FinishSettings, raw: Path, name: str, out: Path, source: str, views: Path | None) -> dict:
    material = resolve_material(settings.material)
    return {
        'raw': str(raw), 'name': name, 'out': str(out), 'source': source, 'views': str(views) if views else None, 'views_mode': settings.views_mode if views else 'none',
        'tris': settings.tris, 'material': material.name, 'plinth': settings.plinth, 'plinth_height': settings.plinth_height,
        'plinth_colour': parse_colour(settings.plinth_color), 'base': settings.base, 'level': settings.level, 'align': settings.align,
        'yaw': settings.yaw, 'size': settings.size, 'protect': settings.protect, 'protect_strength': settings.protect_strength if settings.protect != 'none' else 0.0,
        'focus': settings.focus, 'zoom': settings.zoom, 'texture': settings.texture, 'ao_strength': settings.ao_strength, 'strict': settings.strict,
        'look': {'tint': material.tint, 'tint_strength': material.tint_strength, 'roughness': material.roughness, 'roughness_mix': material.roughness_mix, 'metallic': material.metallic, 'transmission': material.transmission, 'ior': material.ior, 'roughness_scale': settings.roughness_scale, 'metallic_scale': settings.metallic_scale},
    }


def label_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def contact_sheet(views: dict, card: dict, target: Path, reference: Path | None = None) -> Path:
    tiles = [(name, Image.open(path).convert('RGB')) for name, path in views.items()]
    side = tiles[0][1].size[0]
    rows = -(-(len(tiles) + 1) // SHEET_COLUMNS)
    sheet = Image.new('RGB', (side * SHEET_COLUMNS, side * rows), SHEET_PAPER)
    draw = ImageDraw.Draw(sheet)
    font, small = label_font(max(14, side // 26)), label_font(max(12, side // 34))
    for k, (name, tile) in enumerate(tiles):
        left, top = (k % SHEET_COLUMNS) * side, (k // SHEET_COLUMNS) * side
        sheet.paste(tile.resize((side, side), Image.LANCZOS), (left, top))
        draw.rectangle((left, top, left + side // 2.6, top + side // 14), fill=SHEET_PAPER)
        draw.text((left + side // 50, top + side // 80), name.replace('_', ' '), fill=SHEET_INK, font=font)
    left, top = (len(tiles) % SHEET_COLUMNS) * side, (len(tiles) // SHEET_COLUMNS) * side
    pad, line = side // 16, side // 15
    if reference and Path(reference).is_file():
        thumb = Image.open(reference).convert('RGB')
        thumb.thumbnail((side // 3, side // 3))
        sheet.paste(thumb, (left + side - pad - thumb.size[0], top + pad))
    word, tint = SHEET_VERDICTS[verdict_of(card)]
    draw.text((left + pad, top + pad), word, fill=tint, font=label_font(max(20, side // 12)))
    rows_text = [
        card.get('name', ''),
        f"{card.get('triangles', 0):,} triangles of {card.get('triangleBudget', 0):,}",
        f"{card.get('solids')} closed solid(s)",
        f"{open_edges_of(card)} non-manifold edges",
        f"{card.get('insideOutSolids')} inside-out solids",
        'size ' + ' x '.join(f'{v:.3f}' for v in card.get('size', [])),
        f"z min {card.get('zMin', 0):.3f}",
        f"material {card.get('material')}  plinth {card.get('plinth')}",
        f"textures {card.get('textureSize')} px",
    ] + [f'! {text}' for text in (card.get('problems') or []) + (card.get('warnings') or [])]
    for k, text in enumerate(rows_text):
        draw.text((left + pad, top + pad + side // 7 + k * line), text, fill=SHEET_INK, font=small)
    sheet.save(target, quality=90)
    return target


def verdict_of(card: dict) -> str:
    return card.get('verdict') or ('pass' if card.get('passed') else 'fail')


def open_edges_of(card: dict) -> int:
    return max(card.get('openEdges') or 0, card.get('nonManifoldEdges') or 0, (card.get('inspection') or {}).get('nonManifoldEdges') or 0)


def judged(passed: bool, strict: bool) -> str:
    return 'pass' if passed else 'fail' if strict else 'warn'


def finish_outputs(out: Path, name: str) -> list[Path]:
    out = Path(out)
    return [out / f'{name}.glb', out / f'{name}.json', out / f'{name}_sheet.jpg', out / 'views', *(out / f'{name}{tail}' for tail in TEXTURE_TAILS)]


def finish_mesh(config: Config, raw: Path, name: str, out: Path, settings: FinishSettings = FinishSettings(), source: str = '', reference: Path | None = None, log=None) -> FinishResult:
    settings = settings.validated()
    log = log or (lambda text: None)
    if not config.blender or not Path(config.blender).is_file():
        raise ConfigError('Blender was not found. Install Blender 4.2 or newer and set FOUNDRY3D_BLENDER to its executable. `foundry3d doctor` shows what was detected.')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mode = settings.views_mode
    views_dir = out / 'views' if mode != 'none' else None
    card_path = out / f'{name}.json'
    card_path.unlink(missing_ok=True)
    started = time.time()
    with tempfile.TemporaryDirectory() as scratch:
        spec_path = Path(scratch) / 'spec.json'
        spec_path.write_text(json.dumps(scene_spec(settings, Path(raw).resolve(), name, out.resolve(), source, views_dir.resolve() if views_dir else None)))
        command = [str(config.blender), '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(SCENE_SCRIPT), '--', '--spec', str(spec_path)]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=gpu_environment(config))
        lines, said = [], []
        for line in proc.stdout:
            lines.append(line.rstrip())
            if line.startswith('[finish]'):
                said.append(line[len('[finish] '):].rstrip())
                log(said[-1])
        code = proc.wait()
    card = json.loads(card_path.read_text()) if card_path.is_file() else None
    if card is None:
        tail = '\n'.join(line for line in lines[-40:] if not line.startswith(('Fra:', 'Saved:')))
        raise FinishError(f'Blender finishing failed (exit {code}):\n{tail}')
    glb = out / f'{name}.glb'
    link_occlusion(glb)
    inspection = inspect_glb(glb)
    card['inspection'] = {key: inspection[key] for key in ('passed', 'problems', 'triangles', 'vertices', 'solids', 'nonManifoldEdges', 'insideOutSolids', 'misorientedEdges', 'degenerateTriangles', 'foldedFaces', 'zMin', 'size', 'vramEstimateMB', 'fileBytes', 'hasTangents')}
    card['problems'] = card['problems'] + [f'exported file: {text}' for text in inspection['problems']]
    card['passed'] = card['passed'] and inspection['passed']
    card['strict'] = settings.strict
    card['openEdges'] = open_edges_of(card)
    card['verdict'] = judged(card['passed'], settings.strict)
    shots = (THUMB_VIEW,) if mode == 'thumb' else VIEW_NAMES
    views = {view: views_dir / f'{name}_{view}.jpg' for view in shots if views_dir and (views_dir / f'{name}_{view}.jpg').is_file()}
    sheet_path = out / f'{name}_sheet.jpg'
    if mode == 'thumb':
        sheet_path.unlink(missing_ok=True)
    sheet = contact_sheet(views, card, sheet_path, reference) if views and mode == 'all' else None
    card_path.write_text(json.dumps(card, indent=1))
    result = FinishResult(glb, card, {kind: out / filename for kind, filename in card['textures'].items()}, views, sheet, inspection, time.time() - started, said)
    if card['verdict'] == 'fail':
        raise QualityError(f"{name} failed the quality gate: {'; '.join(card['problems'])}. Files were kept in {out} for inspection.")
    return result
