from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Material:
    name: str
    label: str
    summary: str
    tint: tuple[float, float, float] | None = None
    tint_strength: float = 0.0
    roughness: float | None = None
    roughness_mix: float = 0.0
    metallic: float | None = None
    transmission: float = 0.0
    ior: float = 1.45

    def as_dict(self) -> dict:
        return asdict(self)


MATERIALS = {
    m.name: m for m in (
        Material('native', 'Native PBR', 'Keeps the generated base colour, roughness and metallic maps exactly as the model painted them. Right for any subject.'),
        Material('bronze', 'Bronze', 'Recasts the whole object as patinated cast bronze: warm brown metal, native shading kept as tonal variation.', (0.44, 0.31, 0.19), 0.88, 0.45, 0.7, 0.9),
        Material('marble', 'Marble', 'Recasts the object as honed white marble: pale stone, no metal.', (0.9, 0.88, 0.84), 0.85, 0.38, 0.75, 0.0),
        Material('terracotta', 'Terracotta', 'Recasts the object as fired unglazed clay.', (0.72, 0.4, 0.27), 0.8, 0.82, 0.7, 0.0),
        Material('limestone', 'Limestone', 'Recasts the object as matte cream limestone.', (0.8, 0.74, 0.62), 0.8, 0.8, 0.75, 0.0),
        Material('aged-wood', 'Aged Wood', 'Recasts the object as dark seasoned oak; native shading reads as grain.', (0.42, 0.28, 0.17), 0.7, 0.68, 0.6, 0.0),
        Material('iron', 'Iron', 'Recasts the object as dark forged iron.', (0.3, 0.3, 0.31), 0.85, 0.55, 0.65, 0.95),
        Material('gold', 'Gold', 'Recasts the object as polished gold.', (0.95, 0.72, 0.32), 0.9, 0.24, 0.8, 1.0),
        Material('glass', 'Glass', 'Recasts the object as clear glass.', (0.93, 0.97, 0.99), 0.55, 0.06, 0.9, 0.0, transmission=0.92, ior=1.5),
    )
}
ALIASES = {'wood': 'aged-wood', 'native-pbr': 'native', 'stone': 'limestone'}
PLINTHS = {
    'none': 'No pedestal. The object is trimmed flat at its lowest contact points and stands on z = 0.',
    'beveled': 'Rectangular pedestal with a chamfered top edge, sized to the footprint.',
    'slab': 'Plain rectangular slab, sized to the footprint.',
    'cylinder': 'Round drum, sized to the footprint.',
}
TEXTURE_SIZES = (512, 1024, 2048, 4096)


def resolve_material(name: str) -> Material:
    key = ALIASES.get(name.strip().lower().replace('_', '-').replace(' ', '-'), name.strip().lower().replace('_', '-').replace(' ', '-'))
    if key not in MATERIALS:
        raise ValueError(f"unknown material '{name}'; choose one of {', '.join(MATERIALS)}")
    return MATERIALS[key]


def list_materials() -> list[dict]:
    return [m.as_dict() for m in MATERIALS.values()]


def parse_colour(text: str | None) -> tuple[float, float, float] | None:
    if not text or text == 'auto':
        return None
    digits = text.lstrip('#')
    if len(digits) == 3:
        digits = ''.join(c * 2 for c in digits)
    if len(digits) != 6:
        raise ValueError(f"colour '{text}' is not a hex colour like #8a7f72")
    return tuple(int(digits[k:k + 2], 16) / 255 for k in (0, 2, 4))
