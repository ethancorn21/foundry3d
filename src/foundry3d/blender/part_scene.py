import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finish_scene as finish
import part_math as pm
import touchup_math as tm
import touchup_scene as ts

CAPTURE_SAMPLES = 32
CAPTURE_SIDE = 1024
CROP_SIDE = 1024
CROP_PAD = 0.22
CROP_SHARE = 0.18
COLOUR_QUALITY = 95
REACH_PAD = 4.0


def say(text):
    print(f'[part] {text}', flush=True)


def imported(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [obj for obj in bpy.data.objects if obj not in before and obj.type == 'MESH']
    if not meshes:
        raise SystemExit(f'{os.path.basename(path)} holds no mesh')
    return meshes


def flattened(meshes):
    for obj in meshes:
        finish.flattened_transform(obj, Matrix.Identity(4))
    return meshes


def joined(meshes, name):
    finish.activate(meshes[0], meshes[1:])
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = obj.data.name = name
    return obj


def points_of(obj):
    points = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get('co', points)
    return points.reshape(-1, 3)


def extent(meshes):
    corners = np.concatenate([points_of(obj) for obj in meshes])
    return corners.min(axis=0), corners.max(axis=0)


def surface_tree(meshes):
    points, faces, offset = [], [], 0
    for obj in meshes:
        points.extend(vertex.co.copy() for vertex in obj.data.vertices)
        faces.extend([offset + index for index in polygon.vertices] for polygon in obj.data.polygons)
        offset += len(obj.data.vertices)
    return BVHTree.FromPolygons(points, faces)


def cast(tree, origins, directions, reach):
    hits, normals, kept = [], [], []
    for row, (origin, direction) in enumerate(zip(origins, directions)):
        place, normal, _, _ = tree.ray_cast(Vector(origin), Vector(direction), reach)
        if place is not None:
            hits.append(tuple(place))
            normals.append(tuple(normal))
            kept.append(row)
    return np.asarray(hits, dtype=np.float64).reshape(-1, 3), np.asarray(normals, dtype=np.float64).reshape(-1, 3), np.asarray(kept, dtype=np.int64)


def lit_stage(least, most, side, samples):
    scene = bpy.context.scene
    device = finish.gpu_bake(scene)
    camera = finish.studio(side, samples)
    centre, reach = Vector((least + most) / 2), float(np.linalg.norm(most - least)) / 2
    finish.softboxes(centre, reach)
    scene.render.film_transparent = True
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = 'PNG', 'RGBA'
    return camera, device


def snapped(lens, camera, path, side, distance, reach):
    scene = bpy.context.scene
    ts.aimed(lens, camera, distance, reach)
    scene.render.resolution_x = scene.render.resolution_y = side
    scene.render.filepath = path
    finish.rendered()


def capture(spec):
    started = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meshes = flattened(imported(spec['glb']))
    least, most = extent(meshes)
    reach = float(np.linalg.norm(most - least))
    mask = np.load(spec['mask'])
    asked = spec['camera']
    rows, columns = pm.brushed_pixels(mask)
    origins, directions = pm.view_rays(asked, rows, columns, mask.shape)
    distance = float(np.linalg.norm(origins[0] - (least + most) / 2)) if len(origins) else reach
    hits, normals, kept = cast(surface_tree(meshes), origins, directions, distance + REACH_PAD * reach)
    try:
        anchor = pm.surface_anchor(hits, normals, directions[kept], pm.view_basis(asked)[1])
    except ValueError as problem:
        raise SystemExit(str(problem))
    folder = spec['scratch']
    lens, device = lit_stage(least, most, CROP_SIDE, CAPTURE_SAMPLES)
    snapped(lens, tm.touchup_camera(asked, (0.0, 0.0, 1.0, 1.0), CAPTURE_SIDE), os.path.join(folder, 'capture.png'), CAPTURE_SIDE, distance, reach)
    crop = tm.mask_crop_box(mask, pad=CROP_PAD, min_share=CROP_SHARE, aspect=asked['aspect'])
    snapped(lens, tm.touchup_camera(asked, crop, CROP_SIDE), os.path.join(folder, 'crop.png'), CROP_SIDE, distance, reach)
    report = {**anchor, 'crop_box': [float(value) for value in crop], 'model_size': float(np.max(most - least)), 'least': least.tolist(), 'most': most.tolist(),
              'side': 'view', 'device': device, 'seconds': round(time.time() - started, 2), 'blender': bpy.app.version_string}
    with open(spec['report'], 'w') as handle:
        json.dump(report, handle, indent=1)
    say(f"anchored on {anchor['hits']} surface hits, {anchor['span_u']:.3f} x {anchor['span_v']:.3f} across, {time.time() - started:.1f}s")


def locate(spec):
    started = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meshes = flattened(imported(spec['glb']))
    least, most = extent(meshes)
    reach = float(np.linalg.norm(most - least)) * 3 + 2.0
    tree = surface_tree(meshes)
    sides = {}
    for side in ('front', 'back'):
        origins, directions, right, _ = pm.front_rays(spec['box'], least, most, back=side == 'back')
        hits, normals, kept = cast(tree, origins, directions, reach)
        try:
            sides[side] = pm.surface_anchor(hits, normals, directions[kept], right)
        except ValueError:
            sides[side] = None
    if not any(sides.values()):
        raise SystemExit('the part sits where the model has no surface to hold it')
    anchor, side = pm.chosen_side(sides['front'], sides['back'])
    report = {**anchor, 'side': side, 'flatness': {key: value and value['flatness'] for key, value in sides.items()}, 'box': spec['box'],
              'model_size': float(np.max(most - least)), 'least': least.tolist(), 'most': most.tolist(), 'seconds': round(time.time() - started, 2)}
    with open(spec['report'], 'w') as handle:
        json.dump(report, handle, indent=1)
    say(f"mount found on the {side} ({anchor['hits']} hits, flatness {anchor['flatness']:.3f})")


def attach(spec):
    started = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with open(spec['anchor']) as handle:
        anchor = json.load(handle)
    body = flattened(imported(spec['glb']))
    least, most = extent(body)
    floor = float(least[2])
    part = joined(flattened(imported(spec['part_glb'])), spec['part_name'])
    model_size = float(anchor.get('model_size') or np.max(most - least))
    matrix, fit = pm.mount_matrix(points_of(part), anchor, model_size)
    part.data.transform(Matrix(matrix.tolist()))
    lift = pm.floor_lift(points_of(part), floor)
    if lift > 0:
        part.data.transform(Matrix.Translation((0.0, 0.0, lift)))
    part.data.update()
    every = body + [part]
    finish.activate(part, body)
    bpy.ops.export_scene.gltf(filepath=spec['out'], export_format='GLB', use_selection=True, export_yup=True, export_normals=True, export_tangents=True, export_texcoords=True, export_materials='EXPORT', export_image_format='AUTO', export_jpeg_quality=COLOUR_QUALITY)
    low, high = extent(every)
    views = []
    mode = spec.get('views_mode') or 'none'
    if spec.get('views') and mode in finish.VIEW_MODES:
        os.makedirs(spec['views'], exist_ok=True)
        finish.gpu_bake(bpy.context.scene)
        side, samples, shots = finish.VIEW_MODES[mode]
        views = finish.portraits(finish.studio(side, samples), body[0], [], low, high, spec['views'], spec['name'], shots)
    report = {**fit, 'lift': lift, 'matrix': matrix.tolist(), 'bodies': len(body), 'triangles': sum(len(poly.vertices) - 2 for obj in every for poly in obj.data.polygons),
              'bounds': {'min': low.tolist(), 'max': high.tolist()}, 'views': views, 'seconds': round(time.time() - started, 2), 'blender': bpy.app.version_string}
    with open(spec['report'], 'w') as handle:
        json.dump(report, handle, indent=1)
    size = ' x '.join(f'{value:.3f}' for value in fit['size'])
    say(f"{spec['part_name']} seated {'turned around ' if fit['flipped'] else ''}at {size}, {fit['embed']:.4f} into the surface{f', lifted {lift:.4f} off the floor' if lift else ''}, {time.time() - started:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('capture', 'locate', 'attach'), required=True)
    parser.add_argument('--spec', required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    with open(args.spec) as handle:
        spec = json.load(handle)
    {'capture': capture, 'locate': locate, 'attach': attach}[args.mode](spec)


if __name__ == '__main__':
    main()
