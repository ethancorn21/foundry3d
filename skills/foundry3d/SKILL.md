---
name: foundry3d
description: Generate game-ready 3D assets (.glb with PBR textures) from a text prompt or a picture using the local foundry3d pipeline, then check them. Use when the user asks for a 3D model, mesh, prop, statue, game asset or .glb of an object, wants a picture turned into 3D, or wants an existing .glb checked for manifold, triangle count, bounds or texture problems.
---

# foundry3d

foundry3d turns a prompt or a picture of **one object** into a decimated, closed, UV-unwrapped mesh with baked base colour, occlusion-roughness-metallic and tangent normal maps, standing on `z = 0`. It runs on the user's own GPU. A generation takes about 5 minutes on a 24 GB card; a cached re-finish (new material, plinth or triangle budget for the same prompt and seed) takes 1 to 2 minutes.

## How to call it

Use the MCP tools when the `foundry3d` server is connected. Otherwise use the CLI with `--json`.

| Task | MCP tool | CLI |
|---|---|---|
| Prompt to asset | `generate_3d_asset(prompt, tris, material, plinth, out_dir, ...)` | `foundry3d generate "<prompt>" --json` |
| Picture to asset | `image_to_3d_asset(image_path, ...)` | `foundry3d generate --image <path> --json` |
| Check any .glb | `inspect_3d_asset(glb_path)` | `foundry3d inspect <file.glb> --json` |
| Materials and plinths | `list_material_presets()` | `foundry3d materials --json` |
| Is the machine ready | `check_environment()` | `foundry3d doctor --json` |

With `--json` the CLI prints exactly one JSON document on stdout. Exit code 0 is success, 1 is an error. A mesh that could not be fully closed is still finished and returned with `"verdict": "warn"` and `"passed": false` (its open-edge count is in `qa_report.openEdges`); tell the user it is not watertight. Pass `--strict` (MCP: `strict: true`) to get exit code 2 and no asset instead. On failure the document is `{"ok": false, "error": ..., "message": ...}`.

Set the tool or shell timeout to at least 15 minutes for a generation.

## Choosing options

- `material`: leave it at `native` unless the user asks for a specific material. `native` keeps the colour, roughness and metallic maps the model painted, so it is right for wood, leather, ceramic, painted objects, food, foliage, machines and anything else. The presets (`bronze`, `marble`, `terracotta`, `limestone`, `aged-wood`, `iron`, `gold`) recast the whole object in that one material.
- `plinth`: leave it at `none` unless the user wants a pedestal (statues, trophies, museum pieces). Options are `beveled`, `slab`, `cylinder`.
- `tris`: triangle budget. Rough guide: 2,000 to 5,000 for background props, 10,000 to 20,000 for props seen up close, 40,000 and up for hero assets. Default 15,000.
- `size`: longest dimension in metres. Set it to the real-world size (a tankard is about 0.2, a statue about 1.8).
- `texture_res`: 1024, 2048 (default) or 4096.
- `seed`: change it to get a different take on the same prompt.
- `base`: `auto` (default) trims the soles flat. Use `strip` when the reference picture shows the object on a slab or mound of ground that should not be part of the asset.
- `protect`: `thin` (default) spares thin features such as handles and blades during decimation; `top` spares the upper part and gives it more texture space, which suits figures with faces.

## Writing the prompt

Name one object and its material, age and style: "carved wooden medieval tankard with iron bands", "ornate Roman terracotta oil lamp with relief handle". Do not describe a scene, a background, lighting or a camera: foundry3d adds its own studio framing. Several objects in one prompt come out fused into one mesh.

For a tall object pass `aspect` `3:4` or `2:3`; for a wide one `4:3` or `3:2`.

## Always look before you accept

The result contains `preview_sheet`: one image with seven renders of the finished mesh (`front`, `quarter`, `side`, `back`, `top`, `detail`, `base_contact`) and the quality numbers. **Read that image and check it yourself before telling the user the asset is done.** `qa_report.passed` proves the mesh is closed, correctly wound, grounded and within budget. It cannot see whether the object looks right.

Check, in this order:

1. `front` and `quarter`: is it the object that was asked for, complete, with nothing cut off?
2. `back` and `side`: the model invents the unseen side. Is it plausible, or smeared, hollowed out or mirrored oddly?
3. `top`: are openings, rims and lids formed properly?
4. `detail`: are the textures sharp, and is the fine relief still readable at this triangle budget?
5. `base_contact`: does the object sit flat on the ground, with no floating part, no leftover ground blob and no missing foot?

If a view fails, do not hand the asset over. Try again with the smallest change that addresses what you saw:

| What you saw | Change |
|---|---|
| Wrong object, or a bad back side | another `seed`, or a more specific prompt |
| Detail lost, faceted silhouette | higher `tris` |
| Thin part broken or missing | higher `tris`, keep `protect` `thin` |
| A slab or mound of ground under it | `base` `strip` |
| Part of the real base was cut away | `base` `keep` |
| Leaning | it is levelled automatically; pass `yaw` to turn it, or try another seed |
| Too shiny or too dull | `roughness_scale`, `metallic_scale` |

Changing only finishing options (`material`, `plinth`, `tris`, `texture_res`, `base`, `size`, scales) reuses the cached raw mesh, so it is cheap to iterate.

## Reading the result

```json
{
  "ok": true,
  "name": "wooden-tankard",
  "glb_path": ".../wooden-tankard/wooden-tankard.glb",
  "preview_sheet": ".../wooden-tankard/wooden-tankard_sheet.jpg",
  "reference_image": ".../wooden-tankard/reference.png",
  "textures": {"colour": "..._basecolor.jpg", "finish": "..._orm.png", "normal": "..._normal.png"},
  "views": {"front": "...", "quarter": "...", "side": "...", "back": "...", "top": "...", "detail": "...", "base_contact": "..."},
  "qa_report": {"passed": true, "triangles": 14474, "solids": 1, "nonManifoldEdges": 0, "insideOutSolids": 0, "foldedFaces": 0, "size": [0.175, 0.139, 0.2], "zMin": 0.0, "warnings": []},
  "timings": {"reference": 0.0, "cutout": 0.0, "camera": 0.0, "vision": 0.0, "shape": 0.0, "decode": 0.0, "texture": 0.0, "finish": 103.2, "total": 103.2}
}
```

The `.glb` is Y-up as glTF requires; `qa_report` sizes and bounds are reported Z-up (x right, y back, z up), with the origin at the centre of the footprint on the ground. The `_orm.png` texture packs occlusion in red, roughness in green and metallic in blue.

## When something fails

Call `check_environment` (or `foundry3d doctor`). Each failed check comes with a `fix`. The usual causes are a missing checkpoint (`foundry3d setup` downloads them), ComfyUI or Blender not found (set `FOUNDRY3D_COMFYUI_DIR`, `FOUNDRY3D_BLENDER`), or a GPU with too little free memory (pass `voxels` 1024 on the CLI, or point `--comfy-url` at a larger machine).

Do not edit the `.glb` by hand to get past the quality gate, and do not report an asset as finished if you have not looked at its preview sheet.
