import math
import random

import pytest

from foundry3d.blender import manifold
from foundry3d.blender.manifold import closed, defects, edge_owners, folded, open_edges, seal, solid_volume, strays

OCTAHEDRON_POINTS = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
OCTAHEDRON_FACES = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]


def sphere(levels=3, centre=(0.0, 0.0, 0.0), radius=1.0):
    points, faces = [tuple(p) for p in OCTAHEDRON_POINTS], list(OCTAHEDRON_FACES)
    for _ in range(levels):
        middle, finer = {}, []

        def between(a, b):
            key = (min(a, b), max(a, b))
            if key not in middle:
                spot = tuple((points[a][axis] + points[b][axis]) / 2 for axis in range(3))
                reach = math.sqrt(sum(c * c for c in spot))
                points.append(tuple(c / reach for c in spot))
                middle[key] = len(points) - 1
            return middle[key]
        for a, b, c in faces:
            ab, bc, ca = between(a, b), between(b, c), between(c, a)
            finer += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        faces = finer
    return [tuple(centre[axis] + radius * p[axis] for axis in range(3)) for p in points], faces


def joined(*meshes):
    points, faces = [], []
    for part_points, part_faces in meshes:
        shift = len(points)
        points += part_points
        faces += [tuple(v + shift for v in face) for face in part_faces]
    return points, faces


def volume(points, faces):
    return solid_volume(points, faces)


def watertight(points, faces):
    owners = edge_owners(faces)
    both_ways = all(sum(manifold.directed(faces[index], *edge) for index in around) == 1 for edge, around in owners.items())
    return all(len(around) == 2 for around in owners.values()) and both_ways


def test_a_closed_mesh_is_left_alone():
    points, faces = sphere()
    mended_points, mended_faces, report = seal(points, faces)
    assert report == {'flawsBefore': 0, 'flaws': 0, 'openEdges': 0, 'passes': 0, 'triangles': len(faces), 'foldedFaces': 0}
    assert len(mended_points) == len(points) and watertight(mended_points, mended_faces)
    assert volume(mended_points, mended_faces) == pytest.approx(volume(points, faces))


def test_holes_are_filled_and_the_result_faces_outward():
    points, faces = sphere()
    torn = [face for index, face in enumerate(faces) if index % 9]
    assert open_edges(torn) > 100
    mended_points, mended_faces, report = seal(points, torn)
    assert report['openEdges'] == 0 and report['flaws'] == 0 and report['flawsBefore'] == open_edges(torn)
    assert watertight(mended_points, mended_faces)
    assert volume(mended_points, mended_faces) == pytest.approx(volume(points, faces), rel=0.05)


def test_fins_wire_slivers_and_duplicates_are_removed():
    points, faces = sphere()
    points = points + [(2.0, 0.0, 0.0), (0.0, 0.0, 3.0), (0.0, 0.1, 3.0), (0.1, 0.0, 3.0)]
    tip = len(points) - 4
    fin = (faces[0][0], faces[0][1], tip)
    loose = (tip + 1, tip + 2, tip + 3)
    dirty = faces + [fin, loose, faces[5], (faces[7][0], faces[7][0], faces[7][1])]
    assert open_edges(dirty) > 0
    mended_points, mended_faces, report = seal(points, dirty)
    assert report['openEdges'] == 0 and watertight(mended_points, mended_faces)
    assert len(mended_points) == len(points) - 4
    assert volume(mended_points, mended_faces) == pytest.approx(volume(points[:tip], faces), rel=0.02)


def test_inside_out_and_mixed_winding_are_turned_outward():
    points, faces = sphere()
    scrambled = [face[::-1] if index % 3 else face for index, face in enumerate(faces)]
    mended_points, mended_faces, report = seal(points, scrambled)
    assert report['openEdges'] == 0 and watertight(mended_points, mended_faces)
    assert volume(mended_points, mended_faces) == pytest.approx(volume(points, faces))
    flipped_points, flipped_faces, _ = seal(points, [face[::-1] for face in faces])
    assert volume(flipped_points, flipped_faces) > 0


def test_miswound_faces_on_a_sound_surface_are_only_rewound():
    points, faces = sphere()
    miswound = [face[::-1] if index in (40, 41, 200) else face for index, face in enumerate(faces)]
    assert open_edges(miswound) == 0 and not watertight(points, miswound)
    mended_points, mended_faces, report = seal(points, miswound)
    assert report['passes'] == 0 and report['triangles'] == len(faces) and watertight(mended_points, mended_faces)
    assert volume(mended_points, mended_faces) == pytest.approx(volume(points, faces))


def klein_bottle(around=24, along=24):
    points, faces = [], []
    for j in range(along):
        for i in range(around):
            u, v = 2 * math.pi * i / around, 2 * math.pi * j / along
            reach = 2.0 + math.cos(v / 2) * math.sin(u) - math.sin(v / 2) * math.sin(2 * u)
            points.append((reach * math.cos(v), reach * math.sin(v), math.sin(v / 2) * math.sin(u) + math.cos(v / 2) * math.sin(2 * u)))

    def spot(i, j):
        return ((-i) % around if j == along else i % around) + (j % along) * around
    for j in range(along):
        for i in range(around):
            a, b, c, d = spot(i, j), spot(i + 1, j), spot(i + 1, j + 1), spot(i, j + 1)
            faces += [(a, b, c), (a, c, d)]
    return points, faces


def test_a_surface_with_no_consistent_winding_is_cut_and_recapped():
    points, faces = klein_bottle()
    assert open_edges(faces) == 0 and len(manifold.flaws(points, faces)[1]) > 0
    mended_points, mended_faces, report = seal(points, faces)
    assert report['flawsBefore'] > 0 and report['flaws'] == 0 and watertight(mended_points, mended_faces)


def test_folded_faces_are_relieved_without_opening_the_mesh():
    points, faces = sphere()
    pivot = faces[100][0]
    ring = [index for index, face in enumerate(faces) if pivot in face]
    far = next(v for v in faces[ring[0]] if v != pivot)
    points[pivot] = tuple(2.6 * points[far][axis] - 1.6 * points[pivot][axis] for axis in range(3))
    assert open_edges(faces) == 0 and len(folded(points, faces)) > 0
    mended_points, mended_faces, report = seal(points, faces)
    assert report['foldedFaces'] == 0 and report['flaws'] == 0 and watertight(mended_points, mended_faces)


def test_two_holes_that_pinch_at_one_vertex_are_both_closed():
    points, faces = sphere()
    pivot = 0
    fan = [index for index, face in enumerate(faces) if pivot in face]
    assert len(fan) == 4
    opposite = next(index for index in fan[1:] if len(set(faces[index]) & set(faces[fan[0]])) == 1)
    torn = [face for index, face in enumerate(faces) if index not in (fan[0], opposite)]
    pinched = [v for v in range(len(points)) if sum(len(around) == 1 and v in edge for edge, around in edge_owners(torn).items()) > 2]
    assert pinched == [pivot]
    mended_points, mended_faces, report = seal(points, torn)
    assert report['openEdges'] == 0 and watertight(mended_points, mended_faces)


def test_repair_never_returns_more_open_edges_than_it_was_given():
    rng = random.Random(7)
    points, faces = sphere()
    for _ in range(12):
        damaged = [face for face in faces if rng.random() > 0.08]
        damaged += [(rng.randrange(len(points)), rng.randrange(len(points)), rng.randrange(len(points))) for _ in range(6)]
        before = open_edges(manifold.distinct(damaged))
        mended_points, mended_faces, report = seal(points, damaged)
        assert report['openEdges'] <= before and report['openEdges'] == open_edges(mended_faces)
        assert report['openEdges'] == 0


def test_a_pair_of_shoes_stays_two_solids():
    left, right = sphere(centre=(-1.5, 0.0, 0.0)), sphere(centre=(1.5, 0.0, 0.0), radius=0.97)
    points, faces = joined(left, right)
    torn = [face for index, face in enumerate(faces) if index % 11]
    mended_points, mended_faces, report = seal(points, torn)
    oriented, groups = manifold.solids(mended_points, mended_faces)
    assert report['openEdges'] == 0 and len(groups) == 2
    shares = sorted(volume(mended_points, [oriented[index] for index in group]) for group in groups)
    assert shares[0] / sum(shares) > 0.45


def test_crumbs_are_dropped_but_not_the_only_solid():
    body, crumb = sphere(), sphere(levels=0, centre=(3.0, 0.0, 0.0), radius=0.05)
    points, faces = joined(body, crumb)
    _, mended_faces, report = seal(points, faces)
    assert report['triangles'] == len(body[1])
    _, alone, _ = seal(*crumb)
    assert len(alone) == 8


def island(faces, volume_, rim=0, low=(0.0, 0.0, 0.0), high=(1.0, 1.0, 1.0)):
    return {'faces': faces, 'volume': volume_, 'rim': rim, 'low': low, 'high': high}


def test_second_shoe_is_kept_whatever_its_state():
    first = island(5000, 1.0)
    beside = dict(low=(1.2, 0.0, 0.0), high=(2.2, 1.0, 1.0))
    assert strays([first, island(4800, 0.9, **beside)]) == (set(), set())
    assert strays([first, island(4800, 0.82, rim=140, **beside)]) == (set(), set())
    assert strays([first, island(4800, -0.9, **beside)]) == (set(), {1})
    assert strays([island(5000, -1.0), island(4800, -0.9, **beside)]) == (set(), {0, 1})
    assert strays([island(5000, -1.0), island(4800, 0.9, **beside)]) == (set(), {0})


def test_crumbs_cavities_and_backdrop_sheets_are_dropped():
    body = island(5000, 1.0)
    crumb = island(40, 0.001, low=(2.0, 0.0, 0.0), high=(2.1, 0.1, 0.1))
    cavity = island(3000, -0.6, low=(0.1, 0.1, 0.1), high=(0.9, 0.9, 0.9))
    sheet = island(900, 0.01, rim=400, low=(-3.0, -3.0, 0.0), high=(3.0, 3.0, 0.01))
    torn_part = island(900, 0.2, rim=400, low=(1.5, 0.0, 0.0), high=(2.0, 1.0, 1.0))
    drop, flip = strays([body, crumb, cavity, sheet, torn_part])
    assert drop == {1, 2, 3} and flip == set()


def test_candidates_are_ranked_fit_first_then_open_edges_then_folds():
    def report(open_=0, inside=0, folds=0, triangles=900, volume_=1.0, solids_=1):
        return {'nonManifoldEdges': open_, 'insideOutSolids': inside, 'foldedFaces': folds, 'triangles': triangles, 'volume': volume_, 'solids': solids_}
    clean, folded, torn = report(), report(folds=9), report(open_=4)
    shards, heavy = report(volume_=0.01), report(triangles=5000)
    ranked = sorted([torn, shards, folded, heavy, clean], key=lambda entry: defects(entry, 1000, 0.3))
    assert ranked[:3] == [clean, folded, torn] and set(map(id, ranked[3:])) == {id(shards), id(heavy)}
    assert closed(clean, 1000, 0.3) and closed(folded, 1000, 0.3)
    assert closed(report(solids_=2), 1000, 0.3) and closed(report(solids_=12), 1000, 0.3, whole=4) and not closed(report(solids_=40), 1000, 0.3)
    assert not closed(torn, 1000, 0.3) and not closed(shards, 1000, 0.3) and not closed(heavy, 1000, 0.3) and not closed(report(inside=1), 1000, 0.3)


def test_unfolding_never_trades_the_body_away_for_fewer_folds(monkeypatch):
    points, faces = sphere()
    pivot = faces[100][0]
    ring = [index for index, face in enumerate(faces) if pivot in face]
    far = next(v for v in faces[ring[0]] if v != pivot)
    points[pivot] = tuple(2.6 * points[far][axis] - 1.6 * points[pivot][axis] for axis in range(3))
    whole = manifold.enclosed(points, faces)
    amputated = manifold.flaws(points, manifold.capped(points, faces[:len(faces) // 4]))[0]
    assert manifold.enclosed(points, amputated) < 0.5 * whole
    monkeypatch.setattr(manifold, 'recapped', lambda points, faces, doomed, fewer: (list(amputated), set()))
    assert manifold.unfolded(points, faces) == list(faces)


def test_a_crumpled_low_mesh_is_told_apart_from_a_few_folds():
    def report(volume_=1.0, folds=0, triangles=50000):
        return {'volume': volume_, 'foldedFaces': folds, 'triangles': triangles}
    assert not manifold.crumpled(report(folds=200), 0.3)
    assert manifold.crumpled(report(folds=16000, triangles=64000), 0.3)
    assert manifold.crumpled(report(volume_=0.0007, folds=21, triangles=4784), 0.017)


def test_the_shell_wrap_is_the_finest_that_keeps_the_whole_object():
    assert math.isclose(manifold.kept_reach(((0, 0, 0), (0.8, 0.5, 1.0)), ((0, 0, 0), (0.7, 0.5, 1.0))), 0.875)
    tried = []

    def keeps(voxel):
        tried.append(round(voxel, 5))
        return 0.85 if voxel < 0.005 else 0.999
    assert round(manifold.finest_whole(0.0035, 0.006, keeps), 5) == 0.00547 and tried == [0.0035, 0.00438, 0.00547]
    assert manifold.finest_whole(0.0035, 0.006, lambda voxel: 0.5) == 0.006
    assert manifold.finest_whole(0.002, 0.002, keeps) == 0.002
