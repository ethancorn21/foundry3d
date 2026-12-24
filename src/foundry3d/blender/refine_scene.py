import argparse
import json
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finish_scene as finish
import refine_math as rm
import texels

SURVEY_SIDE = 512
CAPTURE_SAMPLES = 4
BAKE_SAMPLES = 1
SHARP_FILTER, POINT_FILTER = 1.5, 0.01
SOLID = 0.99
DEPTH_TOL = 0.03
PACK_PAD = 1.25
COVERED = 0.05
COLOUR_QUALITY = 95
FLAT = (0.5, 0.5, 1.0)
LEAST_POINTS = 16
DETAIL_SHARE = 1 / 24
TRUST_SHARE = 1 / 128


def say(text):
    print(f'[refine] {text}', flush=True)


def opened(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = finish.bring_in(path, 0.0, apart=True)
    least, most, _ = finish.bounds(obj.data)
    return obj, finish.native_maps(obj), np.asarray(least, dtype=np.float64), np.asarray(most, dtype=np.float64)


def packing(least, most):
    span = float(np.max(most - least)) * PACK_PAD + 1e-6
    return (least + most) / 2 - span / 2, span


def packed(tree, vector, low, span):
    scaled = tree.nodes.new('ShaderNodeVectorMath')
    scaled.operation = 'MULTIPLY_ADD'
    scaled.inputs[1].default_value = (1.0 / span,) * 3
    scaled.inputs[2].default_value = tuple(float(-value / span) for value in low)
    tree.links.new(vector, scaled.inputs[0])
    return scaled.outputs[0]


def place_emitter(low, span):
    return finish.emitter('refine_place', lambda tree: packed(tree, tree.nodes.new('ShaderNodeNewGeometry').outputs['Position'], low, span))


def normal_emitter():
    return finish.emitter('refine_normal', lambda tree: packed(tree, tree.nodes.new('ShaderNodeNewGeometry').outputs['Normal'], np.full(3, -1.0), 2.0))


def tangent_emitter(obj):
    def build(tree):
        tangent = tree.nodes.new('ShaderNodeTangent')
        tangent.direction_type = 'UV_MAP'
        tangent.uv_map = obj.data.uv_layers.active.name
        return packed(tree, tangent.outputs['Tangent'], np.full(3, -1.0), 2.0)
    return finish.emitter('refine_tangent', build)


def unpacked(values, low, span):
    return np.asarray(values[..., :3], dtype=np.float32) * np.float32(span) + np.asarray(low, dtype=np.float32)


def studio_film():
    scene = bpy.context.scene
    device = finish.gpu_bake(scene)
    scene.cycles.samples = CAPTURE_SAMPLES
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 0
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    world = bpy.data.worlds.new('refine_void')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0
    scene.world = world
    lens = bpy.data.objects.new('refine_lens', bpy.data.cameras.new('refine_lens'))
    lens.data.type = 'ORTHO'
    scene.collection.objects.link(lens)
    scene.camera = lens
    return lens, device


def aimed(lens, camera, reach):
    right, up, forward = (Vector(camera[key]) for key in ('right', 'up', 'forward'))
    turn = Matrix((right, up, -forward)).transposed().to_4x4()
    turn.translation = Vector(camera['origin'])
    lens.matrix_world = turn
    lens.data.ortho_scale = camera['ortho_scale']
    lens.data.clip_start = 1e-4
    lens.data.clip_end = 8.0 * reach + 1.0


def shot(lens, camera, reach, material, path, side, exact):
    scene = bpy.context.scene
    aimed(lens, camera, reach)
    scene.render.resolution_x = scene.render.resolution_y = side
    bpy.context.view_layer.material_override = material
    settings = scene.render.image_settings
    if exact:
        scene.view_settings.view_transform = 'Raw'
        scene.cycles.filter_width = POINT_FILTER
        settings.file_format, settings.color_depth, settings.color_mode, settings.exr_codec = 'OPEN_EXR', '32', 'RGBA', 'ZIP'
    else:
        scene.view_settings.view_transform = 'Standard'
        scene.cycles.filter_width = SHARP_FILTER
        settings.file_format, settings.color_depth, settings.color_mode, settings.compression = 'PNG', '8', 'RGBA', 15
    scene.render.filepath = path
    finish.rendered()
    return loaded(path)


def loaded(path):
    image = bpy.data.images.load(path, check_existing=False)
    pixels = finish.grid(image)[::-1].copy()
    bpy.data.images.remove(image)
    return pixels


def capture(spec):
    obj, maps, least, most = opened(spec['glb'])
    low, span = packing(least, most)
    reach, longest = float(np.linalg.norm(most - least)), float(np.max(most - least))
    lens, device = studio_film()
    albedo = finish.emitter('refine_albedo', lambda tree: finish.picture(tree, maps['colour']))
    place, facing = place_emitter(low, span), normal_emitter()
    folder = spec['scratch']
    started = time.time()
    candidates, surveys = [], {}
    for view, (turn, rise) in rm.SURVEYS.items():
        camera = rm.survey_camera(least, most, turn, rise)
        colour = shot(lens, camera, reach, albedo, os.path.join(folder, f'survey_{view}.png'), SURVEY_SIDE, False)
        spots = shot(lens, camera, reach, place, os.path.join(folder, f'survey_{view}_position.exr'), SURVEY_SIDE, True)
        bends = shot(lens, camera, reach, facing, os.path.join(folder, f'survey_{view}_normal.exr'), SURVEY_SIDE, True)
        solid = spots[..., 3] > SOLID
        energy = rm.sobel_energy(colour[..., :3], colour[..., 3] > 0.5)
        boxes = rm.crop_candidates(energy, colour[..., 3] > 0.5, spec['crop_frac'], count=spec['zones'])
        surveys[view] = {'camera': camera, 'boxes': [list(box) for box in boxes]}
        for box in boxes:
            rows, columns = rm.crop_pixels(box, SURVEY_SIDE)
            inside = solid[rows, columns]
            if inside.sum() < LEAST_POINTS:
                continue
            points = unpacked(spots[rows, columns][inside], low, span)
            normals = rm.unit(bends[rows, columns][inside][:, :3] * 2.0 - 1.0)
            candidates.append({'view': view, 'box': list(box[:4]), 'score': box[4], 'centre': np.median(points, axis=0).tolist(), 'points': points, 'normals': normals, 'survey': camera})
    chosen = rm.pick_zones(candidates, longest, spec['zones'])
    say(f'surveyed {len(rm.SURVEYS)} views in {time.time() - started:.1f}s: {len(candidates)} candidate zones, {len(chosen)} chosen; device {device if bpy.context.scene.cycles.device == "GPU" else "CPU"}')
    zones = []
    side = spec['resolution']
    for index, zone in enumerate(chosen):
        camera = rm.zone_camera(zone['points'], zone['normals'], zone['survey'], reach)
        stem = f'zone_{index}'
        shot(lens, camera, reach, albedo, os.path.join(folder, f'{stem}_albedo.png'), side, False)
        spots = shot(lens, camera, reach, place, os.path.join(folder, f'{stem}_position.exr'), side, True)
        solid = spots[..., 3] > SOLID
        depth = rm.ortho_depth(unpacked(spots, low, span).reshape(-1, 3), camera).reshape(side, side)
        np.save(os.path.join(folder, f'{stem}_depth.npy'), np.where(solid, depth, rm.FAR).astype(np.float32))
        zones.append({
            'index': index, 'view': zone['view'], 'score': round(zone['score'], 5), 'box': [round(value, 5) for value in zone['box']], 'centre': zone['centre'],
            'camera': camera, 'coverage': round(float(solid.mean()), 4), 'albedo': f'{stem}_albedo.png', 'depth': f'{stem}_depth.npy',
            'scaleShare': round(camera['ortho_scale'] / max(longest, 1e-9), 4),
        })
        say(f'{stem}: {zone["view"]} view, {camera["ortho_scale"]:.4f} wide ({100 * camera["ortho_scale"] / max(longest, 1e-9):.0f}% of the object), {side}px, {100 * solid.mean():.0f}% surface')
    bpy.context.view_layer.material_override = None
    with open(os.path.join(folder, 'zones.json'), 'w') as handle:
        json.dump({'zones': zones, 'surveys': surveys, 'resolution': side, 'size': (most - least).tolist(), 'texture': maps['colour'].size[0], 'blender': bpy.app.version_string}, handle, indent=1)


def kept_materials(obj):
    indices = np.empty(len(obj.data.polygons), dtype=np.int32)
    obj.data.polygons.foreach_get('material_index', indices)
    return list(obj.data.materials), indices


def restored(obj, saved):
    materials, indices = saved
    obj.data.materials.clear()
    for material in materials:
        obj.data.materials.append(material)
    obj.data.polygons.foreach_set('material_index', indices)


def baked_grid(obj, material, side):
    image = bpy.data.images.new('refine_bake', side, side, alpha=False, float_buffer=True)
    image.colorspace_settings.name = 'Non-Color'
    node = material.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    material.node_tree.nodes.active = node
    finish.dressed(obj, material)
    finish.activate(obj)
    finish.baked('EMIT')
    values = finish.grid(image)[::-1, :, :3].copy()
    bpy.data.images.remove(image)
    return values


def surface_maps(obj, side, low, span):
    scene = bpy.context.scene
    device = finish.gpu_bake(scene)
    scene.cycles.samples = BAKE_SAMPLES
    bake = scene.render.bake
    bake.use_selected_to_active, bake.margin, bake.use_clear, bake.target = False, 0, True, 'IMAGE_TEXTURES'
    saved = kept_materials(obj)
    facing = baked_grid(obj, normal_emitter(), side)
    covered = facing.max(axis=2) > COVERED
    pos = unpacked(baked_grid(obj, place_emitter(low, span), side), low, span)
    tangent = baked_grid(obj, tangent_emitter(obj), side) * 2.0 - 1.0
    restored(obj, saved)
    wnorm, wtan, wbitan = rm.bitangents(pos, covered, facing * 2.0 - 1.0, tangent)
    return covered, pos[covered], wnorm[covered], wtan[covered], wbitan[covered], device


def sized(image, side):
    if image.size[0] != side or image.size[1] != side:
        image.scale(side, side)
    return finish.grid(image)[::-1, :, :3].copy()


def written(sheet, name, tail, space, form, folder):
    side = sheet.shape[0]
    image = bpy.data.images.new(name + tail, side, side, alpha=False)
    image.colorspace_settings.name = space
    pixels = np.ones((side, side, 4), dtype=np.float32)
    pixels[..., :3] = np.clip(sheet[::-1], 0.0, 1.0)
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.filepath_raw = os.path.join(folder, name + tail)
    image.file_format = form
    image.save(quality=COLOUR_QUALITY)
    return image


def repointed(obj, old, new):
    for material in obj.data.materials:
        if material and material.node_tree:
            for node in material.node_tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image == old:
                    node.image = new


def zone_pictures(folder, zone, normals):
    albedo = loaded(os.path.join(folder, zone['albedo']))
    sharp = loaded(os.path.join(folder, zone['sharp']))[..., :3]
    depth = np.load(os.path.join(folder, zone['depth']))
    relief = loaded(os.path.join(folder, zone['normal']))[..., :3] if normals and zone.get('normal') and os.path.isfile(os.path.join(folder, zone['normal'])) else None
    return albedo, sharp, depth, relief


def project(spec):
    started = time.time()
    obj, maps, least, most = opened(spec['glb'])
    low, span = packing(least, most)
    current = maps['colour'].size[0]
    side = max(int(spec.get('texture') or current), current)
    covered, spots, wnorm, wtan, wbitan, device = surface_maps(obj, side, low, span)
    say(f'baked position, normal and tangent of {int(covered.sum())} texels at {side}px in {time.time() - started:.1f}s; device {device if bpy.context.scene.cycles.device == "GPU" else "CPU"}')
    colour_sheet = sized(maps['colour'], side)
    normals = 'normal' in maps and spec['normal_strength'] > 0
    normal_sheet = sized(maps['normal'], side) if 'normal' in maps else None
    colour = colour_sheet[covered]
    relief = normal_sheet[covered] * 2.0 - 1.0 if normal_sheet is not None else None
    total = np.zeros_like(colour)
    weight = np.zeros(len(colour), dtype=np.float32)
    bent_total = np.zeros_like(colour)
    bent_weight = np.zeros(len(colour), dtype=np.float32)
    report = []
    for zone in spec['zones']:
        camera = zone['camera']
        albedo, sharp, depth, detail = zone_pictures(spec['scratch'], zone, normals)
        solid = albedo[..., 3] > 0.5
        toned = rm.match_tone(sharp, albedo[..., :3], solid, spec['tone'])
        trust = rm.trust_map(toned, albedo[..., :3], solid, max(2, round(albedo.shape[0] * TRUST_SHARE)))
        u, v, _ = rm.image_coords(spots, camera)
        near = np.nonzero((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (-(wnorm @ np.asarray(camera['forward'], dtype=np.float32)) > rm.FACING_RANGE[0]))[0]
        seen = rm.project_ortho(spots[near], wnorm[near], camera, depth, np.dstack((toned, albedo[..., 3])), DEPTH_TOL * camera['ortho_scale'], trust=trust)
        kept = seen.weight > 0
        hit = near[kept]
        total[hit] += seen.weight[kept, None] * seen.rgb[kept]
        weight[hit] += seen.weight[kept]
        if detail is not None and relief is not None and len(hit):
            mean = rm.box_blur(detail, solid, max(2, round(detail.shape[0] * DETAIL_SHARE)))
            picked_u, picked_v = seen.u[kept], seen.v[kept]
            bent = rm.detail_normal_to_tangent(rm.bilinear_sample(detail, picked_u, picked_v), rm.bilinear_sample(mean, picked_u, picked_v), camera, wnorm[hit], wtan[hit], wbitan[hit])
            bent_total[hit] += seen.weight[kept, None] * bent
            bent_weight[hit] += seen.weight[kept]
        distrusted = round(float(1.0 - trust[solid].mean()), 4) if solid.any() else 0.0
        report.append({'index': zone['index'], 'texels': int(len(hit)), 'weight': round(float(seen.weight.sum()), 2), 'normal': detail is not None and relief is not None, 'rejected': distrusted})
        say(f"zone_{zone['index']}: {len(hit)} texels re-projected{' with normal detail' if detail is not None and relief is not None else ''}; {100 * distrusted:.0f}% of the close-up rejected as invented or drifted")
    refined = int((weight > 0).sum())
    name, folder = spec['name'], spec['out']
    files = {}
    if refined:
        colour_sheet[covered] = rm.blend_colour(colour, total, weight)
        filled = texels.pulled(colour_sheet, covered, np.median(colour_sheet[covered], axis=0))
        image = written(filled, name, finish.TAILS['colour'], 'sRGB', 'JPEG', folder)
        repointed(obj, maps['colour'], image)
        files['colour'] = name + finish.TAILS['colour']
        if relief is not None and normals:
            bumped = bent_weight > 0
            texels_now = normal_sheet[covered]
            texels_now[bumped] = rm.blend_detail(relief[bumped], bent_total[bumped], bent_weight[bumped], spec['normal_strength']) * 0.5 + 0.5
            normal_sheet[covered] = texels_now
            filled = texels.pulled(normal_sheet, covered, FLAT)
            image = written(filled, name, finish.TAILS['normal'], 'Non-Color', 'PNG', folder)
            repointed(obj, maps['normal'], image)
            files['normal'] = name + finish.TAILS['normal']
    extras, least, most = finish.with_parts(least, most)
    finish.activate(obj, extras)
    bpy.ops.export_scene.gltf(filepath=os.path.join(folder, f'{name}.glb'), export_format='GLB', use_selection=True, export_yup=True, export_normals=True, export_tangents=True, export_texcoords=True, export_materials='EXPORT', export_image_format='AUTO', export_jpeg_quality=COLOUR_QUALITY)
    views = []
    mode = spec.get('views_mode') or 'none'
    if spec.get('views') and mode in finish.VIEW_MODES:
        os.makedirs(spec['views'], exist_ok=True)
        view_side, samples, shots = finish.VIEW_MODES[mode]
        views = finish.portraits(finish.studio(view_side, samples), obj, [], least, most, spec['views'], name, shots)
    summary = {'textureSize': side, 'covered': int(covered.sum()), 'refined': refined, 'textures': files, 'zones': report, 'views': views, 'device': device, 'seconds': round(time.time() - started, 2), 'blender': bpy.app.version_string}
    with open(spec['report'], 'w') as handle:
        json.dump(summary, handle, indent=1)
    say(f'{name}: {refined} of {int(covered.sum())} texels refined across {len(report)} zone(s) at {side}px')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('capture', 'project'), required=True)
    parser.add_argument('--spec', required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    with open(args.spec) as handle:
        spec = json.load(handle)
    (capture if args.mode == 'capture' else project)(spec)


if __name__ == '__main__':
    main()
