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
import refine_scene as rs
import texels
import touchup_math as tm

BAKE_SAMPLES = 1
DRIFT_PX = 1.5
NEAR_CLIP = 1e-4
COLOUR_QUALITY = 95


def say(text):
    print(f'[touchup] {text}', flush=True)


def device_name(device):
    return device if bpy.context.scene.cycles.device == 'GPU' else 'CPU'


def aimed(lens, camera, distance, reach):
    right, up, forward = (Vector(camera[key]) for key in ('right', 'up', 'forward'))
    turn = Matrix((right, up, -forward)).transposed().to_4x4()
    turn.translation = Vector(camera['origin'])
    lens.matrix_world = turn
    optics = tm.lens_settings(camera)
    lens.data.type = 'PERSP'
    lens.data.sensor_fit = 'HORIZONTAL'
    lens.data.sensor_width = optics['sensor_width']
    lens.data.lens = optics['lens']
    lens.data.shift_x, lens.data.shift_y = optics['shift_x'], optics['shift_y']
    lens.data.clip_start = NEAR_CLIP
    lens.data.clip_end = distance + 8.0 * reach + 1.0


def shot(material, path, side, exact):
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = side
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    bpy.context.view_layer.material_override = material
    settings = scene.render.image_settings
    if exact:
        scene.view_settings.view_transform = 'Raw'
        scene.cycles.filter_width = rs.POINT_FILTER
        settings.file_format, settings.color_depth, settings.color_mode, settings.exr_codec = 'OPEN_EXR', '32', 'RGBA', 'ZIP'
    else:
        scene.view_settings.view_transform = 'Standard'
        scene.cycles.filter_width = rs.SHARP_FILTER
        settings.file_format, settings.color_depth, settings.color_mode, settings.compression = 'PNG', '8', 'RGBA', 15
    scene.render.filepath = path
    finish.rendered()
    return rs.loaded(path)


def capture(spec):
    started = time.time()
    obj, maps, least, most = rs.opened(spec['glb'])
    low, span = rs.packing(least, most)
    reach = float(np.linalg.norm(most - least))
    mask = np.load(spec['mask'])
    asked = spec['camera']
    crop = tm.mask_crop_box(mask, aspect=asked['aspect'])
    side = int(spec['resolution'])
    camera = tm.touchup_camera(asked, crop, side)
    lens, device = rs.studio_film()
    distance = float(np.linalg.norm(np.asarray(camera['origin']) - (least + most) / 2))
    aimed(lens, camera, distance, reach)
    folder = spec['scratch']
    albedo = finish.emitter('touchup_albedo', lambda tree: finish.picture(tree, maps['colour']))
    shot(albedo, os.path.join(folder, 'crop_albedo.png'), side, False)
    spots = shot(rs.place_emitter(low, span), os.path.join(folder, 'crop_position.exr'), side, True)
    bpy.context.view_layer.material_override = None
    solid = spots[..., 3] > rs.SOLID
    positions = rs.unpacked(spots, low, span)
    drift = tm.reprojection_error(positions, solid, camera)
    if solid.any() and drift > DRIFT_PX:
        raise SystemExit(f'the close-up camera does not line up with its own render ({drift:.2f}px off)')
    depth = np.where(solid, tm.forward_depth(positions.reshape(-1, 3), camera).reshape(side, side), tm.FAR).astype(np.float32)
    np.save(os.path.join(folder, 'crop_depth.npy'), depth)
    weight = tm.resample_mask_to_crop(mask, crop, side, int(spec.get('feather', 18)))
    np.save(os.path.join(folder, 'crop_mask.npy'), weight)
    report = {
        'camera': camera, 'crop': list(crop), 'resolution': side, 'coverage': round(float(solid.mean()), 4), 'brushed': round(float((weight * solid).mean()), 5),
        'drift': round(drift, 4), 'size': (most - least).tolist(), 'texture': maps['colour'].size[0], 'device': device_name(device), 'blender': bpy.app.version_string,
    }
    with open(spec['report'], 'w') as handle:
        json.dump(report, handle, indent=1)
    say(f'framed a {side}px close-up covering {100 * (crop[2] - crop[0]):.0f}% of the view width; {100 * solid.mean():.0f}% surface, {drift:.2f}px alignment, {time.time() - started:.1f}s on {device_name(device)}')


def surface(obj, side, low, span):
    scene = bpy.context.scene
    device = finish.gpu_bake(scene)
    scene.cycles.samples = BAKE_SAMPLES
    bake = scene.render.bake
    bake.use_selected_to_active, bake.margin, bake.use_clear, bake.target = False, 0, True, 'IMAGE_TEXTURES'
    saved = rs.kept_materials(obj)
    facing = rs.baked_grid(obj, rs.normal_emitter(), side)
    covered = facing.max(axis=2) > rs.COVERED
    pos = rs.unpacked(rs.baked_grid(obj, rs.place_emitter(low, span), side), low, span)
    rs.restored(obj, saved)
    return covered, pos[covered], rm.unit(facing[covered] * 2.0 - 1.0), device


def project(spec):
    started = time.time()
    obj, maps, least, most = rs.opened(spec['glb'])
    low, span = rs.packing(least, most)
    current = maps['colour'].size[0]
    side = max(int(spec.get('texture') or current), current)
    covered, spots, wnorm, device = surface(obj, side, low, span)
    say(f'baked position and normal of {int(covered.sum())} texels at {side}px in {time.time() - started:.1f}s on {device_name(device)}')
    folder = spec['scratch']
    with open(os.path.join(folder, 'capture.json')) as handle:
        camera = json.load(handle)['camera']
    albedo = rs.loaded(os.path.join(folder, 'crop_albedo.png'))
    sharp = rs.loaded(spec['sharp'])[..., :3]
    depth = np.load(os.path.join(folder, 'crop_depth.npy'))
    weight = np.load(os.path.join(folder, 'crop_mask.npy'))
    colour_sheet = rs.sized(maps['colour'], side)
    seen = tm.project_perspective(spots, wnorm, camera, depth, np.dstack((sharp, albedo[..., 3])), weight)
    colour, touched = tm.blended(colour_sheet[covered], seen)
    name, out = spec['name'], spec['out']
    files = {}
    if touched:
        colour_sheet[covered] = colour
        filled = texels.pulled(colour_sheet, covered, np.median(colour_sheet[covered], axis=0))
        image = rs.written(filled, name, finish.TAILS['colour'], 'sRGB', 'JPEG', out)
        rs.repointed(obj, maps['colour'], image)
        files['colour'] = name + finish.TAILS['colour']
    extras, least, most = finish.with_parts(least, most)
    finish.activate(obj, extras)
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, f'{name}.glb'), export_format='GLB', use_selection=True, export_yup=True, export_normals=True, export_tangents=True, export_texcoords=True, export_materials='EXPORT', export_image_format='AUTO', export_jpeg_quality=COLOUR_QUALITY)
    views = []
    mode = spec.get('views_mode') or 'none'
    if spec.get('views') and mode in finish.VIEW_MODES:
        os.makedirs(spec['views'], exist_ok=True)
        view_side, samples, shots = finish.VIEW_MODES[mode]
        views = finish.portraits(finish.studio(view_side, samples), obj, [], least, most, spec['views'], name, shots)
    summary = {'textureSize': side, 'covered': int(covered.sum()), 'touched': touched, 'textures': files, 'views': views, 'device': device_name(device), 'seconds': round(time.time() - started, 2), 'blender': bpy.app.version_string}
    with open(spec['report'], 'w') as handle:
        json.dump(summary, handle, indent=1)
    say(f'{name}: {touched} of {int(covered.sum())} texels touched up at {side}px')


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
