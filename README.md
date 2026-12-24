# foundry3d

**Type a prompt, get a game-ready 3D asset. Entirely on your own GPU.**

foundry3d chains eight open-weights models and tools into one command: a text prompt (or a picture) goes in, and a decimated, closed, UV-unwrapped `.glb` with baked PBR textures comes out, along with a quality report and a seven-view contact sheet so you (or your AI agent) can check it before using it.

```
foundry3d generate "carved wooden medieval tankard with iron bands" --size 0.2
```

![Seven-view contact sheet of a generated wooden tankard](docs/showcase/wooden-tankard_sheet.jpg)

That sheet is the real output of the command above: 14,474 triangles, one closed solid, zero non-manifold edges, standing on `z = 0`, with 2K base colour, occlusion-roughness-metallic and normal maps. The small picture at the lower right is the reference image the pipeline painted for itself from the prompt.

It is not limited to one kind of object or one material. The default `native` material keeps whatever surface the model painted: wood, iron, clay, leather, glaze, paint.

![Seven-view contact sheet of a generated terracotta oil lamp](docs/showcase/roman-oil-lamp_sheet.jpg)

## What you get

Four ways to drive the same pipeline:

| Interface | For | Start it with |
|---|---|---|
| Web studio | people | `foundry3d serve` |
| CLI | people and scripts | `foundry3d generate "..."` |
| Python API | your own tools | `Foundry().generate(prompt=...)` |
| MCP server + agent skill | Claude Code, Codex, Cursor, Antigravity | `foundry3d mcp` |

![The web studio showing a generated asset in the 3D viewer](docs/showcase/web_studio.png)

## The pipeline

```mermaid
flowchart LR
    P([Text prompt]) --> A
    I([Your picture]) --> B
    subgraph ComfyUI
        A["1 Reference image<br/><b>Qwen-Image 2.1</b>"] --> B["2 Cutout<br/><b>BiRefNet</b>"]
        B --> C["3 Depth preview<br/><b>MoGe-2</b>"]
        C --> D["4 Vision features<br/><b>DINOv3</b>"]
        D --> E["5 Structure, shape, 1024³ to 2048³ upsample<br/><b>TRELLIS.2</b> O-Voxel"]
        E --> F["6 Surface decode<br/><b>TRELLIS.2 shape VAE</b>"]
        F --> G["7 2K PBR + normal bake<br/><b>TRELLIS.2 texture VAE</b>"]
    end
    G --> H["8 Decimate, unwrap, bake, QA, render<br/><b>Blender</b>"]
    H --> O([asset.glb + textures])
    H --> Q([QA report])
    H --> S([7-view contact sheet])
```

In plain words:

1. **Qwen-Image 2.1** paints a studio photograph of your prompt: one object, plain backdrop, even light. Skipped when you bring your own picture.
2. **BiRefNet** cuts the object out of its background.
3. **MoGe-2** estimates depth from the picture for the live point-cloud preview.
4. **DINOv3** turns the picture into the features the 3D model is conditioned on.
5. **TRELLIS.2** generates the object in four diffusion passes: coarse layout, shape, a sparse-voxel upsample (1024³ for Draft, 1536³ for Standard, High and Ultra, 2048³ on request with `--voxels 2048`), and colour. Each voxel size has its own tuned remesh cage.
6. **TRELLIS.2 shape VAE** decodes the voxels into a dense surface (about 700,000 triangles).
7. **TRELLIS.2 texture VAE** decodes colour, roughness and metallic, which are baked to a 2K atlas with a normal map. This is the "raw" high-poly mesh.
8. **Blender** makes it usable: levels it, trims the soles flat, decimates to your triangle budget, unwraps UVs, bakes colour, roughness, metallic, ambient occlusion and a tangent normal map from the raw surface onto the low mesh, runs the quality gate and renders the contact sheet.

Stage 8 is what separates a demo from an asset. A raw generated mesh has hundreds of thousands of triangles, open edges, loose fragments and a tilt. The finished one passes a hard gate:

| Check | Requirement |
|---|---|
| Closed | 0 non-manifold edges, every solid watertight |
| Orientation | 0 inside-out solids, consistent winding |
| Grounded | lowest point at exactly `z = 0.000`, origin under the object |
| Budget | triangle count at or under `--tris` |
| Exported file | re-read from the `.glb` in pure Python and checked again |

If the gate fails, the command exits non-zero and says why.

## Quickstart

### 1. Install

You need a CUDA GPU, [ComfyUI](https://github.com/comfyanonymous/ComfyUI) v0.43 or newer (the TRELLIS.2, MoGe and background-removal nodes are built in; no custom nodes needed) and [Blender](https://www.blender.org/download/) (tested on 5.2; 4.2 is the minimum the tool accepts and is untested).

```bash
git clone https://github.com/ethancorn21/foundry3d
cd foundry3d
pip install -e .            # or: uv tool install .

export FOUNDRY3D_COMFYUI_DIR=~/ComfyUI
export FOUNDRY3D_BLENDER=~/blender-5.2/blender

foundry3d setup             # downloads 9 checkpoints, 27.2 GB, into ComfyUI/models
foundry3d doctor            # checks GPU, ComfyUI nodes, checkpoints, Blender
```

`foundry3d doctor` tells you exactly what is missing and how to fix it:

```
✓ python packages numpy 2.5.4, PIL 13.0.0, scipy 1.18.1
✓ comfyui         ~/ComfyUI (ComfyUI 0.43.1), python ~/ComfyUI/venv/bin/python
✓ gpu             NVIDIA GeForce RTX 3090 Ti 24.0 GB
✓ comfyui nodes   all 42 node classes are in this checkout
✓ checkpoints     all 9 checkpoints in ~/ComfyUI/models (27.2 GB)
✓ blender         ~/blender-5.2/blender (Blender 5.2.2)
ready
```

### 2. Web studio

```bash
foundry3d serve             # http://127.0.0.1:7860
```

Type a prompt or drop a picture, pick a material and a plinth, set the triangle budget, press Generate. The eight stages tick off live. The finished asset opens in a Three.js viewer with orbit, turntable, wireframe, lighting presets, ground grid, a bounding-box and quality overlay, and a download button. The seven contact-sheet views and your asset history sit alongside. No build step and no CDN: the page is plain ES modules with Three.js vendored in the package.

**The asset materializes in the viewport while it is being made.** Each stage hands the viewer a real intermediate file the moment ComfyUI or Blender produces it, over a server-sent event stream, and the viewer builds the object out of them on the turntable. You can orbit the whole time.

![Six moments of one generation in the studio viewport: cutout, depth point cloud, voxel structure, clay sculpt, textured preview and the finished asset](docs/showcase/materialization.jpg)

| Badge in the viewport | What you are looking at | Where it comes from |
|---|---|---|
| `STAGE 1/8 · REFERENCE IMAGE` | the picture, scanned in on a floating card | Qwen-Image 2.1 output |
| `STAGE 2/8 · ALPHA CUTOUT` | the backdrop dissolves, the subject stays | BiRefNet matte, as an RGBA PNG |
| `STAGE 3/8 · 3D DEPTH POINT CLOUD` | the flat cutout extrudes into coloured points | MoGe-2 point map, up to 15,000 points in a ~200 KB `.glb` |
| `STAGE 5/8 · 32³ VOXEL STRUCTURE` | glowing cubes assemble from the ground up | occupied cells of the TRELLIS.2 coarse layout, a 20 to 35 KB JSON list |
| `STAGE 6/8 · CLAY SCULPT` | an untextured sculpt rises through the cubes | the decoded surface, decimated to 15,000 triangles |
| `STAGE 7/8 · PBR TEXTURES` | colour sweeps up the clay | texture voxels painted onto a 60,000-triangle preview |
| `STAGE 8/8 · FINAL GAME ASSET` | the finished, grounded, quality-gated `.glb` | Blender |

The clay sculpt arrives while the texture model is still sampling, about a minute before the raw mesh is done and nearly three minutes before the finished asset. All of the previews together add about 3 seconds to a generation of roughly 5 minutes. They are saved in the asset's `build/` folder, so **Replay build** in the viewport toolbar plays the sequence again for any asset made this way, in about 20 seconds. A stage with no preview (an older asset, or a ComfyUI server without the bundled voxel node) is skipped and the rest still play.

### 3. CLI

```bash
foundry3d generate "ornate Roman terracotta oil lamp with relief handle" --size 0.18
foundry3d generate --image photo.jpg --tris 6000 --material marble --plinth cylinder
foundry3d generate "bronze stag" --material bronze --plinth beveled --tris 8000 --json
foundry3d inspect any_model.glb
```

```
foundry3d: carved wooden medieval tankard with iron bands
  ✓ 1/8 Reference image (Qwen-Image 2.1) 67.2s
  ✓ 2/8 Cutout (BiRefNet) 6.9s
  ...
  ✓ 8/8 Game-ready finish (Blender) 110.3s
  PASS  14,506 triangles, 1 closed solid(s), 0 non-manifold edges, z min 0.000
asset      assets/wooden-tankard/wooden-tankard.glb
sheet      assets/wooden-tankard/wooden-tankard_sheet.jpg
```

That is the first, cold run. The sheet at the top of this page is a later re-finish of the same cached raw mesh, which is why its triangle count differs slightly.

The options that matter most:

| Option | Default | What it does |
|---|---|---|
| `--tris` | 15000 | triangle budget of the finished mesh |
| `--material` | `native` | `native` keeps the generated PBR surface; `bronze`, `marble`, `terracotta`, `limestone`, `aged-wood`, `iron`, `gold` recast the whole object |
| `--plinth` | `none` | `none` grounds the object itself; `beveled`, `slab`, `cylinder` add a pedestal |
| `--texture-res` | 2048 | 512, 1024, 2048 or 4096 |
| `--size` | 1.0 | longest dimension of the object in metres, before any plinth |
| `--seed` | 42 | another seed gives another take |
| `--base` | `auto` | `auto` trims the soles flat; `strip` removes a generated ground slab or pedestal; `keep` touches nothing |
| `--roughness-scale`, `--metallic-scale`, `--ao-strength` | 1, 1, 0.5 | fine control over the baked maps |
| `--part` | none | build this named detail (for example `"brass lock"`) on its own at full resolution and attach it flush to the body; placement assumes the picture shows the object from the front, so for anything else paint the part in the studio's Brush mode instead |
| `--json` | off | one JSON document on stdout, nothing else |

`foundry3d generate --help` lists the rest. Re-running with different finishing options reuses the cached reference picture and raw mesh, so a new material or triangle budget takes about a minute instead of five.

### 4. Python API

```python
from foundry3d import Foundry

with Foundry() as foundry:
    asset = foundry.generate(
        prompt="carved wooden medieval tankard with iron bands",
        tris=15000,
        material="native",
        plinth="none",
        size=0.2,
    )

asset.glb_path        # Path to the .glb
asset.preview_sheet   # Path to the 7-view contact sheet
asset.qa_report       # dict: triangles, solids, nonManifoldEdges, bounds, zMin, ...
asset.textures        # {'colour': ..., 'finish': ..., 'normal': ...}
asset.timings         # seconds per stage
asset.passed          # True
asset.verdict         # 'pass', or 'warn' for a best-effort mesh that is not watertight (strict=True raises instead)
```

`generate(image="photo.jpg", ...)` starts from a picture. `Foundry().inspect("model.glb")` checks any file. `on_event=callback` receives stage progress.

### 5. AI agents (MCP)

`foundry3d mcp` is a stdio [Model Context Protocol](https://modelcontextprotocol.io) server with five tools:

| Tool | Does |
|---|---|
| `generate_3d_asset(prompt, tris, material, plinth, out_dir, ...)` | prompt to asset |
| `image_to_3d_asset(image_path, tris, material, plinth, out_dir, ...)` | picture to asset |
| `inspect_3d_asset(glb_path)` | quality report for any `.glb`, no GPU needed |
| `list_material_presets()` | materials and plinths |
| `check_environment()` | the doctor report, with fixes |

Register it with Claude Code:

```bash
claude mcp add foundry3d -- foundry3d mcp
```

or in any client's MCP config:

```json
{"mcpServers": {"foundry3d": {"command": "foundry3d", "args": ["mcp"]}}}
```

Then copy [`skills/foundry3d/`](skills/foundry3d/SKILL.md) into your agent's skills folder (for Claude Code, `~/.claude/skills/`). The skill teaches the agent when to use the tools, how to choose options, and, most importantly, to **open the contact sheet and look at all seven views before accepting an asset**. The quality gate proves the mesh is sound. Only looking proves it is the right object.

Agents without MCP can use the CLI: `foundry3d generate "..." --json`.

## Materials and plinths

One raw lamp mesh finished two ways, `--material native` and `--material bronze --plinth beveled --tris 8000`, then a tankard made from a picture through `--image` with `--material marble --plinth cylinder --tris 6000`.

| Native | Bronze on a beveled plinth |
|---|---|
| ![Native terracotta lamp](docs/showcase/roman-oil-lamp_quarter.jpg) | ![Bronze lamp on a plinth](docs/showcase/roman-oil-lamp-bronze_quarter.jpg) |

![Marble tankard on a round plinth, generated from a picture](docs/showcase/tankard-from-image_sheet.jpg)

A preset is a recolouring, not a re-generation: it replaces the base colour with the preset's tone (keeping the native light-and-dark variation so relief still reads), blends roughness toward the preset's value and sets metallic. `native` changes nothing, which is why it is the default.

## Running on another machine

Everything is found through flags, environment variables or a `foundry3d.toml`; nothing is hardcoded.

| Setting | Flag | Environment variable |
|---|---|---|
| ComfyUI checkout to start | `--comfyui-dir` | `FOUNDRY3D_COMFYUI_DIR` |
| Python that runs ComfyUI | `--comfyui-python` | `FOUNDRY3D_COMFYUI_PYTHON` |
| A ComfyUI server already running | `--comfy-url` | `FOUNDRY3D_COMFY_URL` |
| Blender executable | `--blender` | `FOUNDRY3D_BLENDER` |
| ComfyUI models folder | `--models-dir` | `FOUNDRY3D_MODELS_DIR` |
| Cache (pictures, raw meshes) | `--cache-dir` | `FOUNDRY3D_CACHE_DIR` |
| Wrapper for a remote run | `--remote-cmd` | `FOUNDRY3D_REMOTE_CMD` |
| GPU index, or `auto` | `--gpu` | `FOUNDRY3D_GPU` |
| Seconds the studio keeps ComfyUI warm between jobs (`0` stops it after every job) | | `FOUNDRY3D_COMFY_IDLE` |

The web studio keeps the ComfyUI it started warm for `comfy_idle` seconds (default 600) so the next job skips model loading. It stops ComfyUI sooner when another program on the same GPU needs the memory (less than 4 GB free and a process that is not ComfyUI's), and always when the studio exits. One-shot `foundry3d generate` runs stop ComfyUI as soon as the mesh is made. `--views thumb` renders one small quarter view instead of seven and skips the contact sheet; `--views none` (or `--no-views`) renders nothing.

Order of precedence: flag, then environment, then `./foundry3d.toml` or `~/.foundry3d/foundry3d.toml`, then auto-detection (`~/ComfyUI`, `blender` on your `PATH`, and a few common locations). Defaults for caches and assets live under `~/.foundry3d/`.

```toml
[foundry3d]
comfyui_dir = "/srv/ComfyUI"
blender = "/opt/blender-5.2/blender"
```

### Link a GPU machine

One command links your laptop to a GPU machine. After that `foundry3d serve` opens the studio at `http://127.0.0.1:7860` on the laptop while everything runs on the GPU machine. `generate`, `setup` and `doctor` run there too. You set no environment variables and open no tunnels by hand.

Over SSH, when `ssh gpu-box` already logs in with a key:

```bash
foundry3d link gpu-box          # probe GPUs, ComfyUI, Blender, foundry3d; start the studio there
foundry3d serve                 # tunnel to it: http://127.0.0.1:7860
foundry3d generate "a brass lantern"   # runs on gpu-box, the asset is copied back
```

`link` picks the card with the most free memory, preferring 24 GB cards (`--gpu 2` picks one yourself). It starts the remote studio as a `systemd --user` unit, or with `nohup` when there is no user systemd, and leaves a studio that is already running alone (`--restart` restarts it). `--sync` copies this checkout's `src/` to an editable checkout on the far side first.

By pairing code, over the LAN or a tailnet, with no SSH:

```bash
foundry3d serve --pair                                   # on the GPU machine: prints a code valid for 10 minutes
foundry3d link http://10.0.0.5:7860 --code ABCD-EFGH     # on the laptop
foundry3d serve                                          # local proxy: http://127.0.0.1:7860
```

A paired studio refuses every request without the token that pairing hands out. The token is kept in `~/.foundry3d/foundry3d.toml` with mode 0600. `foundry3d link --status` shows the current link. `foundry3d unlink` forgets it, and `--local` runs one command on this machine anyway.

You can also do all of this from the browser without the CLI. Start `foundry3d serve` and click the gear at the top right of the studio:

- **This machine** lists the local GPUs. Pick one or leave it on Auto, which uses the card with the most free memory.
- **Remote** takes one address. `gpu-box` or `user@192.168.1.50` links that SSH host just as `foundry3d link gpu-box` does: the studio there is started if needed and a private tunnel is opened. `http://192.168.1.50:7860` with the pairing code from `foundry3d serve --pair` pairs with that studio. A bare ComfyUI address such as `http://gpu-box:8188` is detected and used as `comfy_url`.

The switch happens live, without a restart. It is saved to the same `~/.foundry3d/foundry3d.toml` that `link` and `unlink` write, so the CLI and the browser always agree. A dot on the gear means the chosen GPU is not ready yet.

Two lower-level ways to use a GPU that is not in the machine you are sitting at:

- **`--comfy-url http://gpu-box:8188`** sends stages 1 to 7 to a ComfyUI server over HTTP (pictures are uploaded, the mesh is downloaded) and runs stage 8 in your local Blender. Blender bakes on the CPU if you have no GPU locally; that is slower but works.
- **`--remote-cmd "ssh gpu-box"`** re-runs the whole `foundry3d` command through a wrapper of your choice (`ssh host`, `srun --gres=gpu:1`, `docker exec box`). foundry3d must be installed on the far side, and the files land there.

## Hardware and timings

Measured on one RTX 3090 Ti (24 GB), ComfyUI 0.43.1, Blender 5.2.2, from a cold start:

| | Oil lamp | Tankard |
|---|---|---|
| Reference picture (includes ComfyUI start and model load) | 32 s | 67 s |
| Cutout to raw textured mesh (stages 2 to 7) | 187 s | 200 s |
| Blender finish at 15,000 triangles, 2K textures | 62 s | 110 s |
| **Total** | **281 s** | **377 s** |
| Re-finish from cache (new material, plinth or budget) | 43 to 60 s | 103 s |

Starting from a picture (`--image`, no reference stage) took 285 s for the marble tankard above. The tankard finishes slower because its thin walls need the slower shell-based decimation.

- **GPU**: tested on 24 GB. `foundry3d doctor` warns below that; `--voxels 1024` lowers the memory the shape stage needs, but smaller cards are untested.
- **Disk**: 27.2 GB of checkpoints, plus ComfyUI and Blender.
- **Software**: Python 3.10+, ComfyUI 0.43+, Blender 5.2 (the only version tested; 4.2 is the minimum accepted).

## What it cannot do

- **The far side is invented.** The model sees one picture. Backs and undersides are plausible guesses, and sometimes wrong. That is what the `back`, `top` and `base_contact` views are for.
- **One object at a time.** Several objects in a prompt fuse into one mesh.
- **The quality gate checks soundness, not likeness.** A perfectly closed mesh of the wrong thing passes. Look at the sheet.
- **Negative prompts need `--guidance` above 1.** The default reference model is the 8-step turbo build, which runs at guidance 1 where a negative prompt has no effect.
- **Very thin parts** (wires, hair, fabric edges under about 0.2% of the object's size) may thicken or disappear.
- **Presets recolour; they do not re-sculpt.** `--material marble` on a wooden tankard gives a marble-coloured tankard with wood-plank relief.

## Models and licences

foundry3d's own code is MIT. It downloads these weights from Hugging Face; each keeps its own licence, and **not all of them are MIT or Apache**. Read the terms before commercial use.

| File | From | Size | Licence |
|---|---|---|---|
| `qwen_image_2.1_turbo_int8_convrot` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) | 7.26 GB | Qwen Research License |
| `qwen3vl_8b_int8_convrot` (text encoder) | Comfy-Org/Qwen-Image-2.1 | 9.35 GB | Qwen Research License |
| `qwen_image_2.1_vae_bf16` | Comfy-Org/Qwen-Image-2.1 | 0.68 GB | Qwen Research License |
| `birefnet` | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) | 0.44 GB | MIT |
| `moge_2_vitl_normal_fp16` | [Comfy-Org/MoGe](https://huggingface.co/Comfy-Org/MoGe) | 0.66 GB | MIT |
| `dino_v3_vit_l` | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) | 1.21 GB | DINOv3 License |
| `trellis_2_bf16` | Comfy-Org/TRELLIS.2 | 10.34 GB | MIT |
| `trellis_2_shape_vae_bf16` | Comfy-Org/TRELLIS.2 | 1.10 GB | MIT |
| `trellis_2_texture_vae_bf16` | Comfy-Org/TRELLIS.2 | 0.95 GB | MIT |

Licences are as stated on each model card at the time of writing. If the Qwen licence does not suit you, bring your own reference picture with `--image`: stages 2 to 8 use only the other six files. `foundry3d setup --dry-run` prints this list with what is already on disk.

Three.js (MIT) is vendored for the web studio; its licence is in `src/foundry3d/web/static/vendor/`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The 118 tests need no GPU, ComfyUI or Blender. They cover configuration precedence, the ComfyUI graphs (validated against node schemas recorded from ComfyUI 0.43.1), the whole pipeline over HTTP against a stand-in ComfyUI server, the preview emitters and the live event stream that carries them, the CLI's `--json` output, the `.glb` inspector on good and deliberately broken meshes, MCP tool discovery and calls over real stdio, and every web studio endpoint.

`scripts/verify_studio.mjs` opens the studio in headless Firefox through Playwright, loads an asset in the viewer, fails on any console or page error and saves a screenshot:

```bash
foundry3d serve --port 7860 &
xvfb-run -a node scripts/verify_studio.mjs http://127.0.0.1:7860/ web_studio.png
```

`scripts/verify_materialize.mjs` does the same for the build sequence. It replays the saved build of the asset on screen, or with `--prompt` runs a real generation, and saves one screenshot per stage:

```bash
xvfb-run -a node scripts/verify_materialize.mjs http://127.0.0.1:7860/ shots
xvfb-run -a node scripts/verify_materialize.mjs http://127.0.0.1:7860/ shots --prompt "brass diving helmet"
```

## Layout

```
src/foundry3d/
  config.py            settings from flags, environment, foundry3d.toml, detection
  setup_models.py      `setup` (checkpoint download) and `doctor`
  comfy.py             ComfyUI HTTP client, progress socket, managed server
  graphs.py            the three ComfyUI graphs and the checkpoint list
  prompt_to_image.py   stage 1
  image_to_3d.py       stages 2 to 7
  previews.py          the per-stage preview files the studio materializes
  comfy_nodes/         one small ComfyUI node that saves the voxel layout
  finish_mesh.py       stage 8 driver, contact sheet
  blender/finish_scene.py   stage 8, runs inside Blender
  inspect_glb.py       pure-Python .glb quality report
  materials.py         material presets and plinths
  pipeline.py          Foundry, AssetResult
  cli.py               the `foundry3d` command
  mcp_server.py        MCP server
  web/                 web studio server and page
skills/foundry3d/      agent skill
tests/
docs/showcase/         the renders on this page
```

## Licence

MIT. See [LICENSE](LICENSE).
