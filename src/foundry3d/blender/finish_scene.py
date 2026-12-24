import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from bpy_extras.bmesh_utils import bmesh_linked_uv_islands
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import convex_hull_2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import charts
import levelling
import manifold
import texels

CAGE_VOXEL, SHELL_FINEST = 0.0016, 0.0035
SHELL_DENSITY, SHELL_OVER = 2.5, 4.0
WELD = 1e-5
SLIVER, SLIVER_PASSES = 1e-6, 6
SOUND_SHARE, SOUND_FLAWS = 0.3, 0.001
FOLD, FOLD_PASSES = -0.2, 6
VIEWS = (('front', 0, 8, 1.0, 0.5), ('quarter', 40, 22, 1.0, 0.5), ('side', 90, 8, 1.0, 0.5), ('back', 180, 8, 1.0, 0.5), ('top', 20, 76, 1.0, 0.5), ('detail', 30, 14, 2.0, 0.7), ('base_contact', 25, 3, 2.0, 0.08))
VIEW_SIDE, VIEW_LENS, VIEW_SAMPLES, VIEW_FIT = 640, 85.0, 48, 0.88
SKY_STRENGTH = 1.15
BACKDROP = (0.62, 0.66, 0.72)
SKY_BANDS = ((0.0, (0.14, 0.15, 0.17)), (0.55, (0.38, 0.40, 0.44)), (0.72, (1.6, 1.58, 1.52)), (0.86, (0.35, 0.38, 0.44)), (0.95, (1.4, 1.45, 1.55)))
SOFTBOX_REACH = 0.72
SOFTBOXES = (('key', (2.5, -3.06, 2.78), 160.0, 2.22, (1.0, 0.96, 0.90)), ('rim', (-2.78, 2.5, 2.22), 95.0, 2.5, (0.85, 0.92, 1.0)), ('fill', (-2.22, -2.22, 1.11), 45.0, 3.06, (0.94, 0.96, 1.0)))
SOFTBOX_TAG = 'softbox_'
PART_TAG = 'attached_part_'
THUMB_SIDE, THUMB_SAMPLES = 384, 16
VIEW_MODES = {'all': (VIEW_SIDE, VIEW_SAMPLES, VIEWS), 'thumb': (THUMB_SIDE, THUMB_SAMPLES, tuple(view for view in VIEWS if view[0] == 'quarter'))}
FLAT_CARD, FLAT_CARD_SPREAD = 0.015, 0.6
CREASE = math.radians(58)
STEEPEST_RELIEF = 0.6
SPARE_WEIGHT, SPARE_OVERSHOOT, SPARE_LEAST = 0.5, 1.03, 0.25
THIN = 0.03
RELAX = 10
AXES = [Vector(v) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
ATTEMPTS = ((0.0, 1.0), (0.0, 0.97), (0.0, 0.94), (0.0, 0.9), (1.0, 1.0), (1.15, 0.985), (1.3, 0.97), (1.45, 0.955), (1.6, 0.94))
LOW_ZONE, LEVEL_BIN, UPWARD = 0.2, 0.002, 0.8
BASE_AREA, BASE_RUN, BASE_GAP = 0.012, 0.03, 2
OUTLINE_STEP, OUTLINE_SOLES, OUTLINE_RIM, OUTLINE_WAIST, SECTORS = 0.004, 3, 10, 15, 48
BASE_FILL, BASE_KEPT, BASE_WAIST = 0.55, 0.8, 0.62
GUTTER = 24
EMIT_SAMPLES, HIT = 4, 0.5
COLOUR_QUALITY = 90
UV_CRUSH = 0.05
UV_GAP = 0.002
SECOND_CREASE = math.radians(30)
ALONE_APART, ALONE_ROW, ALONE_MOST = 3.0, 64, 64
RAW_CAGE, RAW_RESCUE = (0.003, 0.012), (0.018, 0.055)
SHELL_CAGE, SHELL_CAGE_LEAST, CAGE_SPAN = 2.0, 0.006, 2.8
SHELL_RESCUE, SHELL_RESCUE_LEAST = 4.5, 0.022
RESCUE_FLOOR = 0.0005
CUT_ABOVE, BARE_CUT = 0.004, 0.004
SINK, PLINTH_MARGIN, PLINTH_BEVEL, PLINTH_SIDES, PLINTH_SHADE = 0.003, 0.022, 0.2, 48, 0.8
SETTLE = 0.001
CONTACT = 0.002
SPARSE = 8
SHADE_RANGE = (0.35, 1.6)
LUMA = (0.2126, 0.7152, 0.0722)
DEFAULT_ROUGHNESS = 0.6
NO_ZONE = 1e9
TAILS = {'colour': '_basecolor.jpg', 'finish': '_orm.png', 'normal': '_normal.png'}


def say(text):
    print(f'[finish] {text}', flush=True)


def islands(bm):
    seen = set()
    for start in bm.faces:
        if start in seen:
            continue
        stack, group = [start], []
        seen.add(start)
        while stack:
            face = stack.pop()
            group.append(face)
            for edge in face.edges:
                for other in edge.link_faces:
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
        yield group


def signed_volume(group):
    origin = group[0].verts[0].co
    total = 0.0
    for face in group:
        spokes = [v.co - origin for v in face.verts]
        for k in range(1, len(spokes) - 1):
            total += spokes[0].dot(spokes[k].cross(spokes[k + 1])) / 6.0
    return total


def folded(bm):
    bm.normal_update()
    bent = []
    for face in bm.faces:
        around = [g for e in face.edges for g in e.link_faces if g is not face]
        if len(around) == 3 and face.normal.dot(around[0].normal + around[1].normal + around[2].normal) < 3 * FOLD:
            bent.append(face)
    return bent


def audit(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    groups = list(islands(bm))
    report = {
        'triangles': sum(len(f.verts) - 2 for f in bm.faces),
        'vertices': len(bm.verts),
        'solids': len(groups),
        'nonManifoldEdges': sum(len(e.link_faces) != 2 for e in bm.edges),
        'insideOutSolids': sum(signed_volume(g) < -1e-12 for g in groups),
        'volume': round(sum(signed_volume(g) for g in groups), 6),
        'foldedFaces': len(folded(bm)),
    }
    bm.free()
    return report


def activate(obj, others=()):
    bpy.ops.object.select_all(action='DESELECT')
    for other in others:
        other.select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def attached(objects=None):
    return [obj for obj in (bpy.context.scene.objects if objects is None else objects) if obj.type == 'MESH' and obj.name.startswith(PART_TAG)]


def flattened_transform(obj, turn):
    placed = obj.matrix_world.copy()
    obj.parent = None
    obj.data.transform(turn @ placed)
    obj.matrix_world = Matrix.Identity(4)


def bring_in(path, yaw, apart=False):
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    kept = attached(meshes) if apart else []
    parts = [o for o in meshes if o not in kept]
    if not parts:
        raise SystemExit('the raw file holds no mesh')
    turn = Matrix.Rotation(math.radians(yaw), 4, 'Z')
    for extra in kept:
        flattened_transform(extra, turn)
        extra.hide_render = True
    activate(parts[0], parts[1:])
    if len(parts) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.data.transform(turn @ obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    return obj


def with_parts(least, most):
    extras = attached()
    corners = [np.asarray(least, dtype=np.float64), np.asarray(most, dtype=np.float64)]
    for extra in extras:
        extra.hide_render = False
        low, high, _ = bounds(extra.data)
        corners += [low, high]
    return extras, np.min(corners, axis=0), np.max(corners, axis=0)


def native_maps(obj):
    found = {}
    for material in obj.data.materials:
        if not material or not material.node_tree:
            continue
        for node in material.node_tree.nodes:
            if node.type != 'TEX_IMAGE' or not node.image:
                continue
            for link in (l for out in node.outputs for l in out.links):
                kind = 'colour' if link.to_socket.name == 'Base Color' else 'normal' if link.to_node.type == 'NORMAL_MAP' else 'finish' if link.to_node.type in ('SEPARATE_COLOR', 'SEPRGB') else None
                if kind:
                    found[kind] = node.image
    if 'colour' not in found:
        raise SystemExit('the raw mesh carries no base colour map')
    return found


def measured(group):
    corners = np.array([v.co for f in group for v in f.verts], dtype=np.float64)
    return {'faces': len(group), 'volume': signed_volume(group), 'rim': sum(e.is_boundary for f in group for e in f.edges), 'low': corners.min(axis=0), 'high': corners.max(axis=0)}


def drop_strays(bm):
    groups = list(islands(bm))
    drop, flip = manifold.strays([measured(group) for group in groups])
    turned = [f for k in flip for f in groups[k]]
    if turned:
        bmesh.ops.reverse_faces(bm, faces=turned)
    bmesh.ops.delete(bm, geom=[f for k in drop for f in groups[k]], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    return len(groups)


def extent(bm):
    points = np.array([v.co for v in bm.verts], dtype=np.float64)
    return points.min(axis=0), points.max(axis=0)


def stand(bm):
    low, high = extent(bm)
    scale = 1.0 / max(high[2] - low[2], 1e-9)
    shift = Vector(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]))
    for v in bm.verts:
        v.co = (v.co - shift) * scale


def squared(bm):
    spots = np.array([(v.co.x, v.co.y) for v in bm.verts])
    values, axes = np.linalg.eigh(np.cov((spots - spots.mean(axis=0)).T))
    long_axis = axes[:, values.argmax()]
    turn = math.atan2(long_axis[1], long_axis[0])
    turn = turn - math.pi * round(turn / math.pi)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0.0, 0.0, 0.0), matrix=Matrix.Rotation(-turn, 3, 'Z'))
    return math.degrees(turn)


def surface(bm):
    mesh = bpy.data.meshes.new('levelling')
    bm.to_mesh(mesh)
    points = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get('co', points)
    middles, sizes = np.empty(len(mesh.polygons) * 3), np.empty(len(mesh.polygons))
    mesh.polygons.foreach_get('center', middles)
    mesh.polygons.foreach_get('area', sizes)
    bpy.data.meshes.remove(mesh)
    middles = middles.reshape(-1, 3)
    centre = (middles * sizes[:, None]).sum(axis=0) / sizes.sum() if sizes.sum() > 0 else points.reshape(-1, 3).mean(axis=0)
    return points.reshape(-1, 3), centre


def hull_facets(points, centre):
    mesh = bpy.data.meshes.new('levelling_hull')
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set('co', points.ravel())
    temp = bmesh.new()
    temp.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    made = bmesh.ops.convex_hull(temp, input=list(temp.verts), use_existing_faces=False)
    faces = [g for g in made['geom'] if isinstance(g, bmesh.types.BMFace)]
    normals, sizes = np.zeros((len(faces), 3)), np.zeros(len(faces))
    for k, f in enumerate(faces):
        f.normal_update()
        normal = np.array(f.normal, dtype=np.float64)
        normals[k] = normal if normal @ (np.array(f.calc_center_median()) - centre) >= 0 else -normal
        sizes[k] = f.calc_area()
    temp.free()
    return normals, sizes


def levelled(bm):
    points, centre = surface(bm)
    normals, sizes = hull_facets(points, centre)
    turn, tilt = levelling.resting(points, normals, sizes, centre)
    if tilt != [0.0, 0.0]:
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0.0, 0.0, 0.0), matrix=Matrix(turn.tolist()))
    return tilt


def base_top(bm):
    levels = np.zeros(int(LOW_ZONE / LEVEL_BIN) + 1)
    for f in bm.faces:
        height = f.calc_center_median().z
        if 0 <= height < LOW_ZONE and f.normal.z > UPWARD:
            levels[int(height / LEVEL_BIN)] += f.calc_area()
    wide = levels + np.roll(levels, 1) + np.roll(levels, -1)
    wide[0], wide[-1] = levels[0] + levels[1], levels[-1] + levels[-2]
    if wide.max() < BASE_AREA:
        return 0.0
    floor = max(BASE_AREA, 0.25 * wide.max())
    last = int(np.argmax(wide >= floor))
    reach = last
    while reach + 1 < len(wide) and reach - last <= BASE_GAP:
        reach += 1
        if wide[reach] >= BASE_RUN * wide.max():
            last = reach
    return (last + 1) * LEVEL_BIN


def base_profile(bm):
    points = np.array([v.co for v in bm.verts if v.co.z < LOW_ZONE], dtype=np.float64)
    level = np.clip((points[:, 2] / OUTLINE_STEP).astype(int), 0, None)
    soles = points[level < OUTLINE_SOLES, :2]
    if len(soles) < 3:
        return 0.0
    rim = soles[convex_hull_2d(soles.tolist())]
    ground = 0.5 * abs(float(np.sum(rim[:, 0] * np.roll(rim[:, 1], -1) - np.roll(rim[:, 0], -1) * rim[:, 1])))
    away = points[:, :2] - (soles.min(axis=0) + soles.max(axis=0)) / 2
    sector = ((np.arctan2(away[:, 1], away[:, 0]) + math.pi) / (2 * math.pi) * SECTORS).astype(int) % SECTORS
    reach = np.zeros((level.max() + 1, SECTORS))
    np.maximum.at(reach, (level, sector), np.hypot(away[:, 0], away[:, 1]))
    outline = (reach ** 2).sum(axis=1) * math.pi / SECTORS
    full = float(outline[:OUTLINE_RIM].max())
    narrow = np.nonzero(outline < BASE_KEPT * full)[0]
    if full < BASE_FILL * ground or not len(narrow):
        return 0.0
    top = int(narrow[0])
    if outline[top:top + OUTLINE_WAIST].min() > BASE_WAIST * full:
        return 0.0
    return top * OUTLINE_STEP


def cut_off(bm, height):
    cut = bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-7, plane_co=(0.0, 0.0, height), plane_no=(0.0, 0.0, 1.0), clear_inner=True)
    rim = [e for e in cut['geom_cut'] if isinstance(e, bmesh.types.BMEdge)]
    bmesh.ops.triangle_fill(bm, use_beauty=True, edges=rim, normal=(0.0, 0.0, -1.0))
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    feet = [v.co for v in bm.verts if v.co.z < height + 1e-5]
    return (min(p.x for p in feet), max(p.x for p in feet), min(p.y for p in feet), max(p.y for p in feet))


def mend(mesh, spec):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    solids = drop_strays(bm)
    tilt = levelled(bm) if spec['level'] else [0.0, 0.0]
    if spec['align']:
        say(f'turned {-squared(bm):.1f} degrees to square the long axis')
    stand(bm)
    bm.normal_update()
    base = spec['base']
    found = (base_top(bm) or base_profile(bm)) if base == 'strip' else float(base) if base not in ('auto', 'keep') else 0.0
    reach = cut_off(bm, found + CUT_ABOVE if found > 0 else BARE_CUT)
    drop_strays(bm)
    low, high = extent(bm)
    scale = 1.0 / max(high - low)
    lift = spec['plinth_height'] - SINK if spec['plinth'] != 'none' else 0.0
    middle = ((reach[0] + reach[1]) / 2, (reach[2] + reach[3]) / 2) if spec['plinth'] != 'none' else ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2)
    centre = Vector((middle[0], middle[1], low[2]))
    for v in bm.verts:
        v.co = (v.co - centre) * scale + Vector((0.0, 0.0, lift))
    low, high = extent(bm)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
    footprint = ((reach[1] - reach[0]) * scale, (reach[3] - reach[2]) * scale)
    return {'solids': solids, 'tilt': tilt, 'baseCut': round(found, 4), 'size': [float(s) for s in high - low], 'footprint': footprint}


def plinth_rings(kind, footprint, tall):
    wide, deep = footprint[0] + 2 * PLINTH_MARGIN, footprint[1] + 2 * PLINTH_MARGIN
    if kind == 'cylinder':
        radius = math.hypot(footprint[0], footprint[1]) / 2 + PLINTH_MARGIN
        ring = lambda inset, height: [((radius - inset) * math.cos(2 * math.pi * k / PLINTH_SIDES), (radius - inset) * math.sin(2 * math.pi * k / PLINTH_SIDES), height) for k in range(PLINTH_SIDES)]
        return [ring(0.0, 0.0), ring(0.0, tall)], (2 * radius, 2 * radius, tall)
    ring = lambda inset, height: [(x, y, height) for x, y in ((-(wide / 2 - inset), -(deep / 2 - inset)), (wide / 2 - inset, -(deep / 2 - inset)), (wide / 2 - inset, deep / 2 - inset), (-(wide / 2 - inset), deep / 2 - inset))]
    if kind == 'beveled':
        bevel = tall * PLINTH_BEVEL
        return [ring(0.0, 0.0), ring(0.0, tall - bevel), ring(bevel, tall)], (wide, deep, tall)
    return [ring(0.0, 0.0), ring(0.0, tall)], (wide, deep, tall)


def plinth_mesh(name, kind, footprint, tall):
    spots, size = plinth_rings(kind, footprint, tall)
    bm = bmesh.new()
    rings = [[bm.verts.new(spot) for spot in ring] for ring in spots]
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    for lower, upper in zip(rings, rings[1:]):
        for k in range(len(lower)):
            bm.faces.new((lower[k], lower[(k + 1) % len(lower)], upper[(k + 1) % len(lower)], upper[k]))
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, size


def shell(obj, voxel):
    activate(obj)
    remesh = obj.modifiers.new('shell', 'REMESH')
    remesh.mode, remesh.voxel_size, remesh.adaptivity = 'VOXEL', voxel, 0.0
    bpy.ops.object.modifier_apply(modifier=remesh.name)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    reach = extent(bm)
    drop_strays(bm)
    kept = manifold.kept_reach(reach, extent(bm))
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    return kept


def shell_keeps(source, voxel):
    probe = source.copy()
    probe.data = source.data.copy()
    bpy.context.scene.collection.objects.link(probe)
    kept = shell(probe, voxel)
    spent = probe.data
    bpy.data.objects.remove(probe, do_unlink=True)
    bpy.data.meshes.remove(spent)
    return kept


def triangle_count(mesh):
    return sum(len(p.vertices) - 2 for p in mesh.polygons)


def thin_weights(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    weights = {}
    for v in bm.verts:
        inward = -v.normal
        hit = tree.ray_cast(v.co + inward * 1e-4, inward, THIN)
        if hit[0] is not None:
            weights[v.index] = SPARE_WEIGHT * (1.0 - hit[3] / THIN)
    bm.free()
    return weights


def spared_weights(mesh, protect, focus):
    if protect == 'top':
        return {v.index: SPARE_WEIGHT for v in mesh.vertices if v.co.z > focus}
    if protect == 'thin':
        return thin_weights(mesh)
    return {}


def collapse(obj, tris, protect, focus, keep):
    count = triangle_count(obj.data)
    if count <= tris:
        return
    activate(obj)
    weights = spared_weights(obj.data, protect, focus) if keep > 0 else {}
    if not weights:
        keep = 0.0
    whole = obj.data.copy()
    while True:
        thin = obj.modifiers.new('thin', 'DECIMATE')
        thin.ratio = tris / count
        if keep > 0:
            spared = obj.vertex_groups.new(name='spared')
            for index, weight in weights.items():
                spared.add([index], weight, 'REPLACE')
            thin.vertex_group = spared.name
            thin.invert_vertex_group = True
            thin.vertex_group_factor = keep
        bpy.ops.object.modifier_apply(modifier=thin.name)
        obj.vertex_groups.clear()
        if keep <= 0 or triangle_count(obj.data) <= tris * SPARE_OVERSHOOT:
            break
        say(f'protecting {protect} features by {keep} left {triangle_count(obj.data)} triangles for a target of {tris}; trying half')
        keep = keep / 2 if keep > SPARE_LEAST else 0.0
        spent = obj.data
        obj.data = whole.copy()
        bpy.data.meshes.remove(spent)
    bpy.data.meshes.remove(whole)


def bad_edges(bm):
    return sum(len(e.link_faces) != 2 for e in bm.edges)


def guarded(bm, step):
    spare, before = bm.copy(), bad_edges(bm)
    step(bm)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    if bad_edges(bm) > before:
        bm.free()
        return spare, False
    spare.free()
    return bm, True


def collapsible(wanted):
    taken, chosen = set(), []
    for edge in sorted(wanted, key=lambda e: e.calc_length()):
        if len(edge.link_faces) != 2:
            continue
        a, b = edge.verts
        beside_a, beside_b = {e.other_vert(a) for e in a.link_edges}, {e.other_vert(b) for e in b.link_edges}
        opposite = {v for f in edge.link_faces for v in f.verts} - {a, b}
        reach = beside_a | beside_b
        if beside_a & beside_b != opposite or reach & taken:
            continue
        taken |= reach
        chosen.append(edge)
    return chosen


def shortest_edges(faces):
    return {min(f.edges, key=lambda e: e.calc_length()) for f in faces}


def relieved(bm, pick, passes):
    for _ in range(passes):
        edges = collapsible(pick(bm))
        if not edges:
            break
        bm, held = guarded(bm, lambda mesh: bmesh.ops.collapse(mesh, edges=edges))
        if not held:
            break
    return bm


def sealed(mesh, bm):
    bm.verts.index_update()
    points, faces, report = manifold.seal([v.co[:] for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    mesh.clear_geometry()
    mesh.from_pydata(points, [], faces)
    mesh.update()
    return report


def tidy(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm, _ = guarded(bm, lambda mesh: bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=WELD))
    bm, _ = guarded(bm, lambda mesh: bmesh.ops.dissolve_degenerate(mesh, edges=mesh.edges, dist=WELD))
    report = sealed(mesh, bm)
    if report['flawsBefore']:
        say(f"repair mended {report['flawsBefore'] - report['flaws']} of {report['flawsBefore']} open or miswound edges in {report['passes']} pass(es)")
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm = relieved(bm, lambda mesh: shortest_edges(f for f in mesh.faces if f.calc_area() < SLIVER), SLIVER_PASSES)
    bm = relieved(bm, lambda mesh: shortest_edges(folded(mesh)), FOLD_PASSES)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def thinned(source, tris, voxel, protect, focus, keep):
    obj = source.copy()
    obj.data = source.data.copy()
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.clear()
    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    if voxel:
        shell(obj, voxel)
        collapse(obj, tris, 'none', focus, 0.0)
    else:
        collapse(obj, tris, protect, focus, keep)
    tidy(obj.data)
    return obj


def shell_voxel(mesh, tris):
    area = sum(p.area for p in mesh.polygons)
    return max(CAGE_VOXEL, math.sqrt(SHELL_DENSITY * area / (SHELL_OVER * tris)))


def whole_wrap(source, tris):
    coarsest = shell_voxel(source.data, tris)
    wrap = manifold.finest_whole(min(SHELL_FINEST, coarsest), coarsest, lambda voxel: shell_keeps(source, voxel))
    if wrap > SHELL_FINEST:
        say(f'a {SHELL_FINEST:.4f} shell shed parts that float free of the body, so wrapping at {wrap:.4f} keeps them joined')
    return wrap


def closed_low(source, tris, sound, whole, protect, focus, keep, strict):
    best = None
    watertight = 0
    rough = False
    wrap = None
    for coarser, share in ATTEMPTS:
        if rough and not coarser:
            continue
        if watertight >= manifold.WATERTIGHT_TRIES or coarser and best and manifold.closed(best[2], tris, sound, whole) and not manifold.crumpled(best[2], sound):
            break
        if coarser and wrap is None:
            wrap = whole_wrap(source, tris)
        voxel = wrap * coarser if coarser else 0.0
        obj = thinned(source, round(tris * share), voxel, protect, focus, keep)
        report = audit(obj.data)
        rank = manifold.defects(report, tris, sound, whole)
        if not any(rank) or manifold.settled(report, tris, sound, whole):
            if rank[2]:
                say(f'kept a closed low mesh with {report["foldedFaces"]} folded faces, within the tolerance for {tris} triangles')
            if best:
                bpy.data.objects.remove(best[0], do_unlink=True)
            return obj, voxel
        rough = rough or not voxel and manifold.crumpled(report, sound)
        watertight += manifold.closed(report, tris, sound, whole) and not manifold.crumpled(report, sound)
        where = f'a {voxel:.4f} shell' if voxel else 'the raw surface'
        then = 'the raw surface crumpled under decimation, so wrapping a shell instead of retrying it' if rough and not voxel else 'trying the next wrap'
        say(f'low mesh of {report["triangles"]} triangles from {where} left {report["nonManifoldEdges"]} open edges, {report["insideOutSolids"]} inside-out solids, {report["foldedFaces"]} folded faces, volume {report["volume"]}; {then}')
        if best and (rank >= best[3] or voxel and rank[:2] != (0, 0)):
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        if best:
            bpy.data.objects.remove(best[0], do_unlink=True)
        best = (obj, voxel, report, rank)
    obj, voxel, report, rank = best
    if manifold.closed(report, tris, sound, whole):
        say(f'kept the closed mesh with the fewest folded faces ({report["foldedFaces"]})')
        return obj, voxel
    if strict:
        raise SystemExit(f'no closed mesh after decimation and repair ({report["nonManifoldEdges"]} open edges at best); raise --tris or try another seed')
    say(f'best effort: no attempt closed completely; kept the cleanest mesh with {report["nonManifoldEdges"]} open edges, {report["insideOutSolids"]} inside-out solids and {report["foldedFaces"]} folded faces')
    return obj, voxel


def settle(obj):
    mesh = obj.data
    before = mesh.copy()
    lowest = min(v.co.z for v in mesh.vertices)
    for v in mesh.vertices:
        v.co.z = 0.0 if v.co.z - lowest < SETTLE else v.co.z - lowest
    was, report = audit(before), audit(mesh)
    if any(report[flaw] > was[flaw] for flaw in ('nonManifoldEdges', 'insideOutSolids', 'foldedFaces')):
        obj.data = before
        bpy.data.meshes.remove(mesh)
        for v in obj.data.vertices:
            v.co.z -= lowest
    else:
        bpy.data.meshes.remove(before)
    obj.data.update()


def charted(bm):
    label = {f: max(range(6), key=lambda k: f.normal.dot(AXES[k])) for f in bm.faces}
    around = {f: [g for e in f.edges for g in e.link_faces if g is not f] for f in bm.faces}
    for _ in range(RELAX):
        for f in bm.faces:
            votes = [label[g] for g in around[f]]
            if not votes:
                continue
            lead = max(set(votes), key=votes.count)
            if votes.count(lead) * 2 > len(votes):
                label[f] = lead
    return label


def layout(bm, focus):
    bm.faces.index_update()
    bm.verts.index_update()
    label = charted(bm)
    labels = [label[f] for f in bm.faces]
    areas = [f.calc_area() for f in bm.faces]
    rims = [0.0] * len(bm.faces)
    links, rings = [], []
    above = [f.calc_center_median().z > focus for f in bm.faces]
    for e in bm.edges:
        owners = e.link_faces
        if len(owners) == 2:
            a, b = owners[0].index, owners[1].index
            links.append((a, b, e.calc_length(), e.calc_face_angle(0.0) >= CREASE, above[a] != above[b]))
            rings.append((e.verts[0].index, e.verts[1].index, a, b))
        elif len(owners) == 1:
            rims[owners[0].index] += e.calc_length()
            rings.append((e.verts[0].index, e.verts[1].index, owners[0].index, -1))
    coarse = charts.merged(labels, links, areas, rims)
    fine = charts.merged(labels, links, areas, rims, thin=0.0)
    return coarse, fine, rings


def marked(bm, chart, rings):
    slit = charts.cuts(rings, chart)
    walked = 0
    for e in bm.edges:
        owners = e.link_faces
        if len(owners) in (1, 2):
            e.seam = walked in slit or len(owners) == 2 and chart[owners[0].index] != chart[owners[1].index]
            walked += 1
        else:
            e.seam = True
    return len(set(chart)), len(slit)


def flattened(obj, bm, chart, rings):
    count, slit = marked(bm, chart, rings)
    bm.to_mesh(obj.data)
    activate(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.0)
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode='OBJECT')
    return count, slit


def overlapping(obj):
    tools = bpy.context.scene.tool_settings
    synced = tools.use_uv_select_sync
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=False, shape_method='AABB', margin_method='FRACTION', margin=0.002)
    tools.use_uv_select_sync = True
    bpy.ops.uv.select_all(action='DESELECT')
    bpy.ops.uv.select_overlap(extend=False)
    tools.use_uv_select_sync = synced
    bpy.ops.object.mode_set(mode='OBJECT')
    chosen = np.zeros(len(obj.data.polygons), dtype=bool)
    obj.data.polygons.foreach_get('select', chosen)
    return chosen


def crushed(mesh, mirrored=False):
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get('loop_start', starts)
    area = np.empty(len(mesh.polygons), dtype=np.float64)
    mesh.polygons.foreach_get('area', area)
    charts = np.empty(len(mesh.loops) * 2, dtype=np.float64)
    mesh.uv_layers[0].data.foreach_get('uv', charts)
    a, b, c = (charts.reshape(-1, 2)[starts + k] for k in range(3))
    share = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / np.maximum(area, 1e-12)
    usual = float(np.median(share))
    if not usual:
        return np.zeros(len(share), dtype=bool)
    return (np.abs(share) if mirrored else share / usual * abs(usual)) < UV_CRUSH * abs(usual)


def alone(mesh, chosen):
    layer = mesh.uv_layers[0].data
    for k in np.nonzero(chosen)[0]:
        face = mesh.polygons[int(k)]
        a, b, c = (mesh.vertices[v].co for v in face.vertices)
        along = (b - a).normalized()
        reach = (c - a).dot(along)
        rise = ((c - a) - along * reach).length
        for loop, spot in zip(face.loop_indices, ((0.0, 0.0), ((b - a).length, 0.0), (reach, rise))):
            layer[loop].uv = (spot[0] + ALONE_APART * (1 + k % ALONE_ROW), spot[1] + ALONE_APART * (1 + k // ALONE_ROW))


def evened():
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode='OBJECT')


def reprojected(obj, chosen, angle):
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    for face, again in zip(bm.faces, chosen):
        face.select_set(bool(again))
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.uv.smart_project(angle_limit=angle, island_margin=UV_GAP, area_weight=0.0)
    bpy.ops.object.mode_set(mode='OBJECT')
    evened()


def laid_out(obj, focus, zoom):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    coarse, fine, rings = layout(bm, focus)
    count, slit = flattened(obj, bm, coarse, rings)
    bad = charts.troubled(coarse, crushed(obj.data) | overlapping(obj))
    if bad:
        count, slit = flattened(obj, bm, charts.blended(coarse, fine, bad), rings)
    bm.free()
    say(f'{count} UV charts ({len(bad)} merged charts that unfolded badly were split back), {slit} edges slit open so tubes and rings unfold flat')
    folded = crushed(obj.data) | overlapping(obj)
    if folded.any():
        reprojected(obj, folded, CREASE)
        still = crushed(obj.data, True)
        alone_count = int(still.sum())
        if still.any() and alone_count <= ALONE_MOST:
            alone(obj.data, still)
            evened()
        elif still.any():
            reprojected(obj, still, SECOND_CREASE)
            alone_count = 0
        say(f'{int(folded.sum())} faces the unwrap crushed, folded or overlapped were laid out again flat, {int(still.sum())} of them needed a second pass ({alone_count} one by one)')
    if zoom != 1.0:
        layer = obj.data.uv_layers[0].data
        for face in obj.data.polygons:
            if face.center.z > focus:
                for k in face.loop_indices:
                    layer[k].uv = layer[k].uv * zoom


def uv_islands(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    count = len(bmesh_linked_uv_islands(bm, bm.loops.layers.uv.active))
    bm.free()
    return count


def packed(obj, texture):
    islands = uv_islands(obj.data)
    margin = charts.pack_margin(islands, texture)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, rotate_method='CARDINAL', shape_method='CONCAVE', margin_method='FRACTION', margin=margin)
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.data.uv_layers[0].name = 'UVMap'
    say(f'packed {islands} UV islands with {margin * texture:.0f} px of padding')
    return {'uvIslands': islands, 'uvPadding': round(margin * texture, 1)}


def unwrap(obj, texture, focus, zoom):
    laid_out(obj, focus, zoom)
    return packed(obj, texture)


def lit(tree, result):
    glow = tree.nodes.new('ShaderNodeEmission')
    tree.links.new(result, glow.inputs['Color'])
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(glow.outputs['Emission'], out.inputs['Surface'])


def picture(tree, image):
    node = tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    return node.outputs['Color']


def shaded(name):
    material = bpy.data.materials.new(f'{name}_shade')
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    shade = tree.nodes.new('ShaderNodeAmbientOcclusion')
    shade.samples, shade.inputs['Distance'].default_value = 24, 0.07
    pack = tree.nodes.new('ShaderNodeCombineColor')
    tree.links.new(shade.outputs['AO'], pack.inputs['Red'])
    pack.inputs['Green'].default_value, pack.inputs['Blue'].default_value = 0.5, 0.5
    lit(tree, pack.outputs['Color'])
    return material


def carved(name, maps, flat):
    material = bpy.data.materials.new(f'{name}_carved')
    material.use_nodes = True
    tree = material.node_tree
    if not flat and 'normal' in maps:
        bump = tree.nodes.new('ShaderNodeNormalMap')
        tree.links.new(picture(tree, maps['normal']), bump.inputs['Color'])
        tree.links.new(bump.outputs['Normal'], tree.nodes['Principled BSDF'].inputs['Normal'])
    return material


def grid(image):
    wide, tall = image.size
    pixels = np.empty(wide * tall * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(tall, wide, 4)


def patch_misses(image, covered, relief):
    pixels = grid(image)
    colour = pixels[:, :, :3]
    black, steep = texels.relief_flaws(colour, STEEPEST_RELIEF if relief else 0.0)
    kept = ~(black | steep)
    if relief:
        pixels[:, :, :3] = texels.normals_filled(colour, kept)
    elif kept.any():
        pixels[:, :, :3] = texels.pulled(colour, kept, np.median(colour[kept], axis=0))
    pixels[:, :, 3] = 1.0
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    return int((black & covered).sum()), int((steep & covered).sum())


def cage(voxel, rescue=False):
    if not voxel:
        return RAW_RESCUE if rescue else RAW_CAGE
    out = max(SHELL_RESCUE_LEAST, voxel * SHELL_RESCUE) if rescue else max(SHELL_CAGE_LEAST, voxel * SHELL_CAGE)
    return out, out * CAGE_SPAN


def aimed(reach):
    settings = bpy.context.scene.render.bake
    settings.cage_extrusion, settings.max_ray_distance = reach


def located(low, texture):
    material = bpy.data.materials.new('located')
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    place = tree.nodes.new('ShaderNodeNewGeometry')
    packed = tree.nodes.new('ShaderNodeVectorMath')
    packed.operation = 'MULTIPLY_ADD'
    packed.inputs[1].default_value, packed.inputs[2].default_value = (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)
    tree.links.new(place.outputs['Position'], packed.inputs[0])
    lit(tree, packed.outputs[0])
    image = bpy.data.images.new('located', texture, texture, alpha=False, float_buffer=True)
    image.colorspace_settings.name = 'Non-Color'
    node = tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    tree.nodes.active = node
    low.data.materials.clear()
    low.data.materials.append(material)
    bake_settings = bpy.context.scene.render.bake
    bake_settings.use_selected_to_active, bake_settings.margin = False, 0
    activate(low)
    baked('EMIT')
    bake_settings.use_selected_to_active, bake_settings.margin = True, GUTTER
    packed_spots = grid(image)[:, :, :3]
    covered = packed_spots.max(axis=2) > 0.01
    spots = (packed_spots[covered].astype(np.float64) - 0.5) * 4.0
    bpy.data.images.remove(image)
    return covered, spots


def cpu_only(scene):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for device in prefs.devices:
        device.use = device.type == 'CPU'
    prefs.compute_device_type = 'NONE'
    scene.cycles.device = 'CPU'


def on_any_device(work, what):
    scene = bpy.context.scene
    try:
        work()
    except RuntimeError as problem:
        if scene.cycles.device != 'GPU':
            raise
        say(f'the GPU {what} failed ({str(problem).strip()[:160]}); working on the CPU instead')
        cpu_only(scene)
        work()


def baked(kind):
    on_any_device(lambda: bpy.ops.object.bake(type=kind), f'{kind.lower()} bake')


def rendered():
    on_any_device(lambda: bpy.ops.render.render(write_still=True), 'render')


def emitter(name, build):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    lit(tree, build(tree))
    return material


def unseen(tree):
    place = tree.nodes.new('ShaderNodeNewGeometry')
    front = tree.nodes.new('ShaderNodeMath')
    front.operation = 'SUBTRACT'
    front.inputs[0].default_value = 1.0
    tree.links.new(place.outputs['Backfacing'], front.inputs[1])
    return front.outputs[0]


def dressed(obj, material):
    obj.data.materials.clear()
    obj.data.materials.append(material)
    obj.data.polygons.foreach_set('material_index', [0] * len(obj.data.polygons))


def surface_bake(figure, low, material, texture, space):
    image = bpy.data.images.new(f'{material.name}_bake', texture, texture, alpha=False)
    image.colorspace_settings.name = space
    catch = bpy.data.materials.new(f'{material.name}_catch')
    catch.use_nodes = True
    node = catch.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    catch.node_tree.nodes.active = node
    dressed(figure, material)
    dressed(low, catch)
    activate(low, [figure])
    baked('EMIT')
    pixels = grid(image)[:, :, :3].copy()
    bpy.data.images.remove(image)
    return pixels


def native_pass(figure, low, maps, texture):
    hit = surface_bake(figure, low, emitter('hit', unseen), texture, 'Non-Color')[:, :, 0] > HIT
    colour = surface_bake(figure, low, emitter('colour', lambda tree: picture(tree, maps['colour'])), texture, 'sRGB')
    finish = surface_bake(figure, low, emitter('finish', lambda tree: picture(tree, maps['finish'])), texture, 'Non-Color') if 'finish' in maps else None
    return hit, colour, finish


def native_bake(figure, low, maps, texture, covered, voxel):
    settings = bpy.context.scene.render.bake
    samples = bpy.context.scene.cycles.samples
    settings.use_selected_to_active, settings.margin, settings.use_clear = True, 0, True
    bpy.context.scene.cycles.samples = EMIT_SAMPLES
    hit, colour, finish = native_pass(figure, low, maps, texture)
    missed = covered & ~hit
    rescue = {'missed': int(missed.sum()), 'rescued': 0}
    if texels.worth_rescue(missed, covered, RESCUE_FLOOR):
        aimed(cage(voxel, rescue=True))
        again_hit, again_colour, again_finish = native_pass(figure, low, maps, texture)
        aimed(cage(voxel))
        take = missed & again_hit
        hit, colour, finish = hit | take, texels.composited(colour, again_colour, take), texels.composited(finish, again_finish, take)
        rescue['rescued'] = int(take.sum())
    bpy.context.scene.cycles.samples = samples
    settings.margin = GUTTER
    return hit, colour, finish, rescue


def blank(image):
    pixels = np.zeros(image.size[0] * image.size[1] * 4, dtype=np.float32)
    pixels[3::4] = 1.0
    image.pixels.foreach_set(pixels)
    image.update()


def relief_pass(image):
    blank(image)
    baked('NORMAL')
    return grid(image)[:, :, :3].copy()


def unusable(pixels):
    black, steep = texels.relief_flaws(pixels, STEEPEST_RELIEF)
    return black | steep


def relief_bake(image, covered, voxel):
    settings = bpy.context.scene.render.bake
    settings.margin, settings.use_clear = 0, False
    first = relief_pass(image)
    flawed = covered & unusable(first)
    rescue = {'missed': int(flawed.sum()), 'rescued': 0}
    if texels.worth_rescue(flawed, covered, RESCUE_FLOOR):
        aimed(cage(voxel, rescue=True))
        second = relief_pass(image)
        aimed(cage(voxel))
        take = flawed & ~unusable(second)
        first = texels.composited(first, second, take)
        rescue['rescued'] = int(take.sum())
    lay(image, first, (0, 1, 2))
    settings.margin, settings.use_clear = GUTTER, True
    return rescue


def lay(image, values, channels):
    pixels = grid(image)
    pixels[:, :, channels] = values
    pixels[:, :, 3] = 1.0
    image.pixels.foreach_set(pixels.ravel())
    image.update()


def styled(colour, finish, painted, look):
    native = {'roughness': float(np.median(finish[painted, 0])) if painted.any() else DEFAULT_ROUGHNESS, 'metallic': float(np.median(finish[painted, 1])) if painted.any() else 0.0}
    if look['tint'] and look['tint_strength'] > 0:
        luma = colour @ np.array(LUMA, dtype=np.float32)
        usual = float(np.median(luma[painted])) if painted.any() else 0.5
        shade = np.clip(luma / max(usual, 1e-3), *SHADE_RANGE)[:, None]
        tinted = np.clip(np.array(look['tint'], dtype=np.float32)[None, :] * shade, 0.0, 1.0)
        colour = colour * (1.0 - look['tint_strength']) + tinted * look['tint_strength']
    rough = finish[:, 0]
    if look['roughness'] is not None:
        rough = rough * (1.0 - look['roughness_mix']) + look['roughness'] * look['roughness_mix']
    metal = finish[:, 1] if look['metallic'] is None else np.full(len(finish), look['metallic'], dtype=np.float32)
    rough = np.clip(rough * look['roughness_scale'], 0.04, 1.0)
    metal = np.clip(metal * look['metallic_scale'], 0.0, 1.0)
    return colour.astype(np.float32), np.stack((rough, metal), axis=1).astype(np.float32), native


def gpu_bake(scene):
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for kind in ('OPTIX', 'CUDA', 'METAL', 'HIP', 'ONEAPI'):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:
            continue
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = 'GPU'
            return kind
    return 'CPU'


def clear_through(shader, look):
    weight = float(look.get('transmission') or 0.0)
    if weight <= 0:
        return
    socket = shader.inputs.get('Transmission Weight') or shader.inputs.get('Transmission')
    if socket is not None:
        socket.default_value = weight
    shader.inputs['IOR'].default_value = float(look.get('ior') or 1.5)


def bake(figure, slab, low, maps, spec, folder, name, voxel):
    scene = bpy.context.scene
    texture, look = spec['texture'], spec['look']
    device = gpu_bake(scene)
    scene.cycles.samples = 24
    scene.render.bake.use_selected_to_active = True
    aimed(cage(voxel))
    scene.render.bake.margin = GUTTER
    covered, spots = located(low, texture)
    seat = spots[:, 2] <= slab.dimensions.z + 1e-4 if slab else np.zeros(len(spots), dtype=bool)
    body_texels = covered.copy()
    body_texels[covered] = ~seat
    hit, colour_bake, finish_bake, colour_rescue = native_bake(figure, low, maps, texture, body_texels, voxel)
    colour = colour_bake[covered]
    unpainted = texels.unpainted(hit[covered])
    rescue = {'colour': {**colour_rescue, 'stillMissed': int((unpainted & ~seat).sum())}}
    finish = finish_bake[covered][:, 1:] if finish_bake is not None else np.tile(np.array((DEFAULT_ROUGHNESS, 0.0), dtype=np.float32), (len(spots), 1))
    colour, finish, native = styled(colour, finish, ~unpainted & ~seat, look)
    body = ~unpainted & ~seat
    usual_colour = np.median(colour[body], axis=0) if body.any() else np.array((0.5, 0.5, 0.5))
    usual_finish = np.median(finish[body], axis=0) if body.any() else np.array((DEFAULT_ROUGHNESS, 0.0))
    seat_colour = np.array(spec['plinth_colour']) if spec['plinth_colour'] else usual_colour * PLINTH_SHADE
    colour[seat], finish[seat] = seat_colour, usual_finish
    painted = texels.painted_texels(covered, hit, seat)
    sheet = np.zeros((texture, texture, 3), dtype=np.float32)
    sheet[covered] = colour
    colour_sheet = texels.pulled(sheet, painted, usual_colour)
    sheet = np.zeros((texture, texture, 2), dtype=np.float32)
    sheet[covered] = finish
    finish_sheet = texels.pulled(sheet, painted, usual_finish)
    del sheet, colour_bake, finish_bake
    surface_texels = max(int(covered.sum()), 1)
    rates = texels.atlas_rates(covered, painted)
    wide = cage(voxel, rescue=True)[0]
    say(f'{name}: colour and finish of {int(covered.sum())} texels ({rates["uvCoverage"]:.1%} of the atlas) baked from the raw surface through a {scene.render.bake.cage_extrusion:.3f} cage; {colour_rescue["missed"]} missed there, {colour_rescue["rescued"]} of them recovered through a {wide:.3f} rescue cage; {rescue["colour"]["stillMissed"]} still missed, filled from their neighbours; bake device {device if scene.cycles.device == "GPU" else "CPU"}')
    surface = bpy.data.materials.new(name)
    surface.use_nodes = True
    tree = surface.node_tree
    shader = tree.nodes['Principled BSDF']
    low.data.materials.clear()
    low.data.materials.append(surface)
    sources = [figure] + ([slab] if slab else [])
    nodes, files = {}, {}
    for kind, channel, space, form in (('EMIT', 'colour', 'sRGB', 'JPEG'), ('EMIT', 'finish', 'Non-Color', 'PNG'), ('NORMAL', 'normal', 'Non-Color', 'PNG')):
        tail = TAILS[channel]
        image = bpy.data.images.new(name + tail, texture, texture, alpha=False)
        image.colorspace_settings.name = space
        node = tree.nodes.new('ShaderNodeTexImage')
        node.image = image
        tree.nodes.active = node
        if channel == 'colour':
            lay(image, colour_sheet, (0, 1, 2))
        else:
            for obj in sources:
                obj.data.materials.clear()
                obj.data.materials.append(carved(name, maps, obj is slab) if kind == 'NORMAL' else shaded(name))
            activate(low, sources)
            if kind == 'NORMAL':
                rescue['normal'] = relief_bake(image, covered, voxel)
                say(f"{name}{tail}: {rescue['normal']['missed']} surface texels missed or struck too steeply through the {scene.render.bake.cage_extrusion:.3f} cage, {rescue['normal']['rescued']} of them recovered through a {wide:.3f} rescue cage")
            else:
                baked(kind)
            black, steep = patch_misses(image, covered, kind == 'NORMAL')
            if kind == 'NORMAL':
                rates['normalMissRate'] = texels.miss_rate(black + steep, covered)
            say(f'{name}{tail}: {texture}px, {black} of {surface_texels} surface texels the bake rays missed and {steep} struck too steeply, blended in from their neighbours')
        if channel == 'finish':
            pixels = grid(image)
            pixels[:, :, 0] = 1.0 - spec['ao_strength'] * (1.0 - np.clip(pixels[:, :, 0], 0.0, 1.0))
            pixels[:, :, 1:3] = finish_sheet
            pixels[:, :, 3] = 1.0
            image.pixels.foreach_set(pixels.ravel())
            image.update()
        image.filepath_raw = os.path.join(folder, name + tail)
        image.file_format = form
        image.save(quality=COLOUR_QUALITY)
        nodes[channel], files[channel] = node, name + tail
    tree.links.new(nodes['colour'].outputs['Color'], shader.inputs['Base Color'])
    split = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(nodes['finish'].outputs['Color'], split.inputs['Color'])
    tree.links.new(split.outputs['Green'], shader.inputs['Roughness'])
    tree.links.new(split.outputs['Blue'], shader.inputs['Metallic'])
    bump = tree.nodes.new('ShaderNodeNormalMap')
    tree.links.new(nodes['normal'].outputs['Color'], bump.inputs['Color'])
    tree.links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    clear_through(shader, look)
    rates['bakeRescue'] = rescue
    return files, native, rates


def studio(side, samples):
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.render.resolution_x, scene.render.resolution_y = side, side
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 90
    scene.world = softbox_dome()
    camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def softbox_dome():
    world = bpy.data.worlds.new('studio')
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    place = tree.nodes.new('ShaderNodeTexCoord')
    split = tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(place.outputs['Generated'], split.inputs['Vector'])
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    stops = ramp.color_ramp.elements
    for index, (at, colour) in enumerate(SKY_BANDS):
        stop = stops[index] if index < len(stops) else stops.new(at)
        stop.position, stop.color = at, (*colour, 1.0)
    tree.links.new(split.outputs['Z'], ramp.inputs['Fac'])
    glow = tree.nodes.new('ShaderNodeBackground')
    glow.inputs['Strength'].default_value = SKY_STRENGTH
    tree.links.new(ramp.outputs['Color'], glow.inputs['Color'])
    backdrop = tree.nodes.new('ShaderNodeBackground')
    backdrop.inputs['Color'].default_value = (*BACKDROP, 1.0)
    seen = tree.nodes.new('ShaderNodeLightPath')
    either = tree.nodes.new('ShaderNodeMixShader')
    tree.links.new(seen.outputs['Is Camera Ray'], either.inputs['Fac'])
    tree.links.new(glow.outputs['Background'], either.inputs[1])
    tree.links.new(backdrop.outputs['Background'], either.inputs[2])
    out = tree.nodes.new('ShaderNodeOutputWorld')
    tree.links.new(either.outputs['Shader'], out.inputs['Surface'])
    return world


def softboxes(centre, reach):
    scene = bpy.context.scene
    for obj in [obj for obj in scene.objects if obj.type == 'LIGHT']:
        bpy.data.objects.remove(obj, do_unlink=True)
    scale = max(reach, 1e-4) / SOFTBOX_REACH
    for name, offset, energy, size, colour in SOFTBOXES:
        light = bpy.data.lights.new(SOFTBOX_TAG + name, 'AREA')
        light.energy, light.size, light.color = energy * scale ** 2, size * scale, colour
        lamp = bpy.data.objects.new(SOFTBOX_TAG + name, light)
        lamp.location = centre + Vector(offset) * scale
        lamp.rotation_euler = (centre - lamp.location).to_track_quat('-Z', 'Y').to_euler()
        scene.collection.objects.link(lamp)


def floor(reach):
    mesh = bpy.data.meshes.new('floor')
    side = 40 * reach
    mesh.from_pydata([(-side, -side, 0.0), (side, -side, 0.0), (side, side, 0.0), (-side, side, 0.0)], [], [(0, 1, 2, 3)])
    material = bpy.data.materials.new('floor')
    material.use_nodes = True
    shader = material.node_tree.nodes['Principled BSDF']
    shader.inputs['Base Color'].default_value, shader.inputs['Roughness'].default_value = (0.42, 0.43, 0.45, 1.0), 0.95
    mesh.materials.append(material)
    obj = bpy.data.objects.new('floor', mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def portraits(camera, low, hidden, least, most, folder, name, shots=VIEWS):
    scene = bpy.context.scene
    for obj in hidden:
        obj.hide_render = True
    low.hide_render = False
    least, most = Vector(least), Vector(most)
    centre, reach = (least + most) / 2, (most - least).length / 2
    floor(reach)
    softboxes(centre, reach)
    distance = reach / math.sin(math.atan(18.0 / VIEW_LENS)) * VIEW_FIT
    camera.data.clip_start, camera.data.clip_end = distance * 0.05, distance * 40
    made = []
    for view, turn, rise, zoom, aim in shots:
        yaw, pitch = math.radians(turn), math.radians(rise)
        camera.data.lens = VIEW_LENS * zoom
        camera.location = centre + distance * Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
        target = Vector((centre.x, centre.y, least.z + aim * (most.z - least.z)))
        camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(folder, f'{name}_{view}.jpg')
        rendered()
        made.append(f'{name}_{view}.jpg')
    return made


def creased(obj):
    obj.data.polygons.foreach_set('use_smooth', [True] * len(obj.data.polygons))
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for edge in bm.edges:
        edge.smooth = len(edge.link_faces) == 2 and edge.calc_face_angle() < CREASE
    bm.to_mesh(obj.data)
    bm.free()


def joined(figure, slab, name):
    if slab:
        activate(figure, [slab])
        bpy.ops.object.join()
        figure = bpy.context.view_layer.objects.active
    figure.name = name
    creased(figure)
    return figure


def bounds(mesh):
    points = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get('co', points)
    points = points.reshape(-1, 3)
    return points.min(axis=0), points.max(axis=0), int((points[:, 2] < points[:, 2].min() + CONTACT * np.ptp(points[:, 2])).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    with open(parser.parse_args(sys.argv[sys.argv.index('--') + 1:]).spec) as handle:
        spec = json.load(handle)
    name, out = spec['name'], spec['out']
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    high = bring_in(spec['raw'], spec['yaw'])
    maps = native_maps(high)
    raw = audit(high.data)
    shape = mend(high.data, spec)
    mended = audit(high.data)
    warnings = []
    size = shape['size']
    if min(size) < FLAT_CARD and sorted(size)[1] > FLAT_CARD_SPREAD:
        raise SystemExit(f'the shape is a flat card ({[round(s, 3) for s in size]}); the subject was probably not separated from its backdrop')
    say(f'levelled by {shape["tilt"]} degrees, base {"cut at " + format(shape["baseCut"], ".3f") if shape["baseCut"] > 0 else "kept, soles trimmed flat"}, plinth {spec["plinth"]}')
    slab = low_slab = None
    seat = [0.0, 0.0, 0.0]
    budget = spec['tris']
    if spec['plinth'] != 'none':
        slab, seat = plinth_mesh(f'{name}_plinth', spec['plinth'], shape['footprint'], spec['plinth_height'])
        low_slab, _ = plinth_mesh(f'{name}_seat', spec['plinth'], shape['footprint'], spec['plinth_height'])
        budget -= triangle_count(low_slab.data)
    focus = spec['focus'] * size[2] if spec['protect'] == 'top' else NO_ZONE
    sound = SOUND_SHARE * mended['volume'] if mended['volume'] > 0 and mended['nonManifoldEdges'] <= SOUND_FLAWS * mended['triangles'] else 1e-7
    figure, voxel = closed_low(high, budget, sound, mended['solids'], spec['protect'], focus, spec['protect_strength'], bool(spec.get('strict')))
    if not low_slab:
        settle(figure)
    low = joined(figure, low_slab, name)
    atlas = unwrap(low, spec['texture'], focus, spec['zoom'] if spec['protect'] == 'top' else 1.0)
    files, native, rates = bake(high, slab, low, maps, spec, out, name, voxel)
    scale = spec['size']
    for obj in (low, high) + ((slab,) if slab else ()):
        obj.data.transform(Matrix.Scale(scale, 4))
        obj.data.update()
    report = audit(low.data)
    least, most, contact = bounds(low.data)
    problems = []
    if report['nonManifoldEdges']:
        problems.append(f"{report['nonManifoldEdges']} non-manifold edges")
    if report['insideOutSolids']:
        problems.append(f"{report['insideOutSolids']} inside-out solids")
    if abs(least[2]) > 1e-6:
        problems.append(f'lowest point at z = {least[2]:.6f}, not 0')
    if report['triangles'] > spec['tris']:
        problems.append(f"{report['triangles']} triangles exceed the budget of {spec['tris']}")
    if report['foldedFaces']:
        warnings.append(f"{report['foldedFaces']} folded faces")
    if report['solids'] > (2 if slab else 1):
        warnings.append(f"{report['solids']} separate closed solids")
    activate(low)
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, f'{name}.glb'), export_format='GLB', use_selection=True, export_yup=True, export_normals=True, export_tangents=True, export_texcoords=True, export_materials='EXPORT', export_image_format='AUTO', export_jpeg_quality=COLOUR_QUALITY)
    views = []
    mode = spec.get('views_mode') or ('all' if spec.get('views') else 'none')
    if spec.get('views') and mode in VIEW_MODES:
        os.makedirs(spec['views'], exist_ok=True)
        side, samples, shots = VIEW_MODES[mode]
        views = portraits(studio(side, samples), low, [high] + ([slab] if slab else []), least, most, spec['views'], name, shots)
    card = {
        'name': name, 'source': spec['source'], 'passed': not problems, 'problems': problems, 'warnings': warnings,
        'triangles': report['triangles'], 'triangleBudget': spec['tris'], 'vertices': report['vertices'], 'solids': report['solids'],
        'nonManifoldEdges': report['nonManifoldEdges'], 'insideOutSolids': report['insideOutSolids'], 'volume': report['volume'], 'foldedFaces': report['foldedFaces'],
        'bounds': {'min': [round(float(v), 6) for v in least], 'max': [round(float(v), 6) for v in most]},
        'size': [round(float(v), 6) for v in most - least], 'zMin': round(float(least[2]), 6), 'contactVertices': contact,
        'material': spec['material'], 'plinth': spec['plinth'], 'plinthSize': [round(s * scale, 5) for s in seat], 'textureSize': spec['texture'], 'textures': files,
        'tilt': shape['tilt'], 'baseCut': shape['baseCut'], 'lowFrom': f'shell {voxel:.4f}' if voxel else 'raw', 'crease': round(math.degrees(CREASE), 1),
        'uvCoverage': rates['uvCoverage'], 'normalMissRate': rates['normalMissRate'], 'colourMissRate': rates['colourMissRate'], **atlas, 'bakeRescue': rates['bakeRescue'], 'steepestRelief': STEEPEST_RELIEF,
        'native': {k: round(v, 3) for k, v in native.items()}, 'raw': {**raw, 'keptSolids': shape['solids']}, 'mended': mended,
        'views': views, 'blender': bpy.app.version_string, 'settings': {k: spec[k] for k in ('tris', 'material', 'plinth', 'plinth_height', 'base', 'level', 'align', 'yaw', 'size', 'protect', 'protect_strength', 'texture', 'ao_strength', 'look')},
    }
    with open(os.path.join(out, f'{name}.json'), 'w') as handle:
        json.dump(card, handle, indent=1)
    say(f"{name}: {report['triangles']} triangles, {report['solids']} solid(s), {report['nonManifoldEdges']} open edges, {report['insideOutSolids']} inside out, size {card['size']}, z_min {card['zMin']}, low mesh from {card['lowFrom']}, UV coverage {card['uvCoverage']:.1%}, normal misses {card['normalMissRate']:.2%}, colour misses {card['colourMissRate']:.2%}")
    if problems:
        raise SystemExit('quality gate failed: ' + '; '.join(problems))


if __name__ == '__main__':
    main()
