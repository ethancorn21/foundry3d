from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .comfy import ComfyClient, saved_files
from .errors import ComfyError
from .graphs import MODELS, aspect_size, text_to_image_graph

STUDIO_TEMPLATE = (
    '{prompt}. Studio product photograph of this one complete object alone, centred, the whole object inside the frame with a clear margin on every side, '
    'seen from the front at eye level in a slight three-quarter view, standing upright on its natural base. '
    'Plain seamless pale grey backdrop, soft even diffuse lighting from all sides, no cast shadow, no floor, no pedestal, no stand, no hands, no text, no other objects.'
)
DEFAULT_NEGATIVE = 'floor, ground, table, cast shadow, pedestal, display stand, hands, people, text, watermark, frame, border, several objects, cropped, cut off, blurry'
RECIPE = 3


@dataclass(frozen=True)
class ImageResult:
    path: Path
    prompt: str
    cached: bool
    seconds: float


def studio_prompt(prompt: str, raw: bool = False) -> str:
    return prompt.strip() if raw else STUDIO_TEMPLATE.format(prompt=prompt.strip().rstrip('.'))


def image_key(prompt: str, negative: str, seed: int, width: int, height: int, guidance: float) -> str:
    return hashlib.sha1(json.dumps([RECIPE, MODELS['image'], prompt, negative, seed, width, height, guidance]).encode()).hexdigest()[:16]


def prompt_to_image(get_client, cache_dir: Path, prompt: str, negative: str = DEFAULT_NEGATIVE, seed: int = 42, aspect: str = '1:1', guidance: float = 1.0, raw_prompt: bool = False, force: bool = False, on_node=None) -> ImageResult:
    width, height = aspect_size(aspect)
    sent = studio_prompt(prompt, raw_prompt)
    key = image_key(sent, negative, seed, width, height, guidance)
    target = Path(cache_dir) / 'images' / f'{key}.png'
    if target.is_file() and not force:
        return ImageResult(target, sent, True, 0.0)
    started = time.time()
    client: ComfyClient = get_client()
    entry = client.run(text_to_image_graph(sent, negative, seed, width, height, f'foundry3d/{key}', guidance), on_node)
    saved = saved_files(entry, ('.png',))
    if not saved:
        raise ComfyError('the text-to-image graph finished without saving a picture')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(client.view(saved[0]))
    return ImageResult(target, sent, False, time.time() - started)
