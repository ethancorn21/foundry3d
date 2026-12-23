import math

import numpy as np
from scipy.spatial import ConvexHull

from foundry3d.blender import levelling as lv


def slab(low, high, step=0.01):
    axes = [np.arange(low[k], high[k] + step / 2, step) for k in range(3)]
    spots = []
    for k in range(3):
        a, b = [axes[j] for j in range(3) if j != k]
        grid = np.stack(np.meshgrid(a, b, indexing='ij'), axis=-1).reshape(-1, 2)
        for side in (low[k], high[k]):
            spots.append(np.insert(grid, k, side, axis=1))
    return np.vstack(spots)


def ring(radius, width, low, high, sides=96, layers=3):
    spots = []
    for z in np.linspace(low, high, layers):
        for r in (radius - width, radius):
            turn = np.linspace(0.0, 2 * math.pi, sides, endpoint=False)
            spots.append(np.stack([r * np.cos(turn), r * np.sin(turn), np.full(sides, z)], axis=1))
    return np.vstack(spots)


def box():
    return slab((-0.2, -0.15, 0.0), (0.2, 0.15, 0.3))


def chest():
    body = slab((-0.3, -0.2, 0.0), (0.3, 0.2, 0.28), 0.01)
    lid = slab((-0.3, -0.2, 0.28), (0.3, 0.2, 0.36), 0.01)
    lock = slab((-0.04, -0.23, 0.2), (0.04, -0.2, 0.3), 0.004)
    return np.vstack([body, lid, lock])


def camera():
    body = slab((-0.2, -0.22, 0.02), (0.2, 0.22, 0.9), 0.02)
    lens = slab((-0.12, -0.4, 0.2), (0.12, -0.22, 0.7), 0.01)
    side_knob = slab((0.2, -0.05, 0.5), (0.3, 0.05, 0.6), 0.005)
    feet = [slab((x - 0.015, y - 0.015, 0.0), (x + 0.015, y + 0.015, 0.02), 0.005) for x in (-0.17, 0.17) for y in (-0.19, 0.19)]
    return np.vstack([body, lens, side_knob, *feet])


def panelled_camera():
    panel = slab((0.2, -0.2, 0.1), (0.21, 0.2, 0.85), 0.004)
    grille = slab((-0.21, -0.2, 0.3), (-0.2, 0.2, 0.85), 0.004)
    return np.vstack([camera(), panel, grille])


def tripod():
    bowl = ring(0.3, 0.05, 0.55, 0.75, sides=120, layers=5)
    legs, feet = [], []
    for k in range(3):
        turn = 2 * math.pi * k / 3
        x, y = 0.26 * math.cos(turn), 0.26 * math.sin(turn)
        legs.append(slab((x - 0.015, y - 0.015, 0.03), (x + 0.015, y + 0.015, 0.55), 0.01))
        feet.append(slab((x - 0.03, y - 0.03, 0.0), (x + 0.03, y + 0.03, 0.03), 0.006))
    points = np.vstack([bowl, *legs, *feet])
    soles = np.zeros(len(points), dtype=bool)
    soles[-sum(len(f) for f in feet):] = True
    return points, soles & (points[:, 2] == 0.0)


def lantern():
    base = ring(0.18, 0.03, 0.0, 0.03)
    cage = np.vstack([ring(0.14, 0.01, z, z + 0.01, sides=64, layers=2) for z in np.arange(0.06, 0.6, 0.06)])
    posts = np.vstack([slab((0.14 * math.cos(t) - 0.005, 0.14 * math.sin(t) - 0.005, 0.03), (0.14 * math.cos(t) + 0.005, 0.14 * math.sin(t) + 0.005, 0.6), 0.01) for t in np.linspace(0, 2 * math.pi, 6, endpoint=False)])
    handle = slab((-0.01, -0.06, 0.6), (0.01, 0.06, 0.7), 0.005)
    return np.vstack([base, cage, posts, handle])


def laptop():
    base = slab((-0.17, -0.12, 0.0), (0.17, 0.12, 0.02), 0.01)
    lid = slab((-0.17, 0.0, 0.0), (0.17, 0.01, 0.24), 0.01)
    lid = lv.turned(lid, 1, 21.0) + np.array([0.0, 0.12, 0.02])
    return np.vstack([base, lid])


def tipped(points, angles):
    return lv.levelled(points, angles)


def facets(points):
    hull = ConvexHull(points)
    corners = points[hull.simplices]
    sizes = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    return hull.equations[:, :3], sizes


def rested(points):
    normals, sizes = facets(points)
    return lv.resting(points, normals, sizes)


def flatness(points, angles, base):
    turned = lv.levelled(points, angles)
    heights = turned[:, 2]
    return float(np.ptp(heights[base]))


def residual(turn, angles):
    return lv.tilt_of(turn @ tipped(lv.DOWN[None, :], angles)[0])


def axis_of(turn):
    return np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])


def test_an_upright_box_stays_upright():
    assert lv.levelling(box()) == [0.0, 0.0]
    assert rested(box())[1] == [0.0, 0.0]


def test_an_upright_camera_on_small_feet_never_tips_onto_its_side():
    angles = lv.levelling(camera())
    assert max(abs(a) for a in angles) <= 0.5


def test_a_box_tilted_four_degrees_is_levelled_back_flat():
    points = box()
    bottom = points[:, 2] == 0.0
    tilted = tipped(points, [4.0, 0.0])
    angles = lv.levelling(tilted)
    assert abs(angles[0] + 4.0) <= 0.25 and abs(angles[1]) <= 0.25
    assert flatness(tilted, angles, bottom) < 0.002 < flatness(tilted, [0.0, 0.0], bottom)


def test_a_compound_tilt_on_both_axes_is_found():
    points = box()
    bottom = points[:, 2] == 0.0
    tilted = tipped(points, [3.0, -2.4])
    angles = lv.levelling(tilted)
    assert abs(angles[0] + 3.0) <= 0.3 and abs(angles[1] - 2.4) <= 0.3
    assert flatness(tilted, angles, bottom) < 0.003


def test_an_open_laptop_stays_on_its_base():
    assert lv.levelling(laptop()) == [0.0, 0.0]
    assert rested(laptop())[1] == [0.0, 0.0]


def test_a_tilt_past_the_largest_resting_tilt_is_left_alone_rather_than_tipped_onto_an_edge():
    assert lv.levelling(tipped(box(), [50.0, 0.0])) == [0.0, 0.0]
    assert rested(tipped(box(), [50.0, 0.0]))[1] == [0.0, 0.0]


def test_a_box_pitched_twenty_degrees_like_a_studio_three_quarter_shot_is_levelled():
    points = box()
    bottom = points[:, 2] == 0.0
    tilted = tipped(points, [20.0, 0.0])
    turn, angles = rested(tilted)
    assert abs(angles[0] + 20.0) <= 0.05 and abs(angles[1]) <= 0.05
    assert float(np.ptp((tilted @ turn.T)[bottom, 2])) < 1e-9
    grid = lv.levelling(tilted)
    assert abs(grid[0] + 20.0) <= 0.3 and flatness(tilted, grid, bottom) < 0.003


def test_a_chest_balanced_on_one_corner_snaps_dead_flat_onto_its_bottom():
    points = chest()
    bottom = points[:, 2] == 0.0
    tilted = tipped(points, [23.0, 15.0])
    rest = lv.Rest(tilted)
    assert rest.scores(lv.DOWN, lv.blur(lv.NUDGE_STEP, rest.size))[0] == 0.0
    turn, angles = rested(tilted)
    assert residual(turn, [23.0, 15.0]) < 0.5
    settled = tilted @ turn.T
    assert float(np.ptp(settled[bottom, 2])) < 1e-6
    assert abs(settled[:, 2].min() - settled[bottom, 2].min()) < 1e-6
    assert abs(axis_of(turn)[2]) < 1e-9
    assert math.hypot(*angles) > 20.0
    grid_turn, _ = lv.resting(tilted)
    assert residual(grid_turn, [23.0, 15.0]) < 0.5


def test_the_turn_is_the_shortest_arc_and_never_spins_the_front_away():
    points = chest()
    tilted = tipped(points, [23.0, 15.0])
    turn, _ = rested(tilted)
    assert np.allclose(turn @ turn.T, np.eye(3)) and abs(np.linalg.det(turn) - 1.0) < 1e-9
    front = turn @ tipped(np.array([[0.0, -1.0, 0.0]]), [23.0, 15.0])[0]
    assert abs(front[2]) < 1e-6
    assert math.degrees(math.acos(-front[1] / math.hypot(front[0], front[1]))) < 4.0


def test_a_panelled_camera_on_four_small_feet_stays_upright():
    points = panelled_camera()
    turn, angles = rested(points)
    assert lv.tilt_of(turn.T @ lv.DOWN) < 2.0
    assert max(abs(a) for a in lv.levelling(points)) < 2.0


def test_a_camera_leaning_slightly_settles_onto_all_four_feet_not_its_side():
    points = camera()
    feet = points[:, 2] == 0.0
    tilted = tipped(points, [-1.2, 0.8])
    turn, _ = rested(tilted)
    assert residual(turn, [-1.2, 0.8]) < 0.3
    assert float(np.ptp((tilted @ turn.T)[feet, 2])) < 0.002


def test_a_tripod_tilted_thirteen_degrees_lands_on_all_three_feet():
    points, soles = tripod()
    tilted = tipped(points, [13.0, -4.0])
    turn, angles = rested(tilted)
    settled = tilted @ turn.T
    assert residual(turn, [13.0, -4.0]) < 0.3
    assert float(np.ptp(settled[soles, 2])) < 0.002
    assert abs(settled[:, 2].min() - settled[soles, 2].min()) < 1e-9


def test_a_tilted_ring_base_like_a_lantern_or_armillary_levels_cleanly():
    points = lantern()
    sole = points[:, 2] == 0.0
    for angles in ([10.0, -6.0], [-12.0, 1.0]):
        tilted = tipped(points, angles)
        turn, _ = rested(tilted)
        assert residual(turn, angles) < 0.3
        assert float(np.ptp((tilted @ turn.T)[sole, 2])) < 0.002


def test_the_angles_and_the_normal_describe_the_same_turn():
    for angles in ([0.0, 0.0], [12.0, -3.0], [-23.0, 15.0], [30.0, 20.0]):
        normal = lv.normal_of(angles)
        assert np.allclose(lv.angles_of(normal), angles, atol=1e-9)
        assert np.allclose(lv.levelled(normal[None, :], angles)[0], lv.DOWN, atol=1e-12)
        assert np.allclose(lv.arc(normal) @ normal, lv.DOWN, atol=1e-12)


def test_hull_candidates_are_bucketed_and_steep_facets_are_dropped():
    normals = np.array([[0.0, 0.0, -1.0], [0.001, 0.0, -1.0], [math.sin(math.radians(20)), 0.0, -math.cos(math.radians(20))], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    found = lv.clustered(normals, np.array([1.0, 2.0, 3.0, 9.0, 9.0]))
    assert np.allclose(found[0], lv.DOWN) and len(found) == 3
    assert np.allclose(found[1], normals[2]) and np.allclose(found[2], normals[1] / np.linalg.norm(normals[1]))
    assert np.allclose(lv.clustered(np.zeros((0, 3))), lv.DOWN[None, :])


def test_the_footprint_hull_and_stability():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.7]])
    ring = lv.hull(square)
    assert len(ring) == 4 and abs(lv.area(ring) - 1.0) < 1e-9
    assert lv.inside(ring, np.array([0.5, 0.5]), 0.0) and not lv.inside(ring, np.array([1.5, 0.5]), 0.1)
    assert lv.area(lv.hull(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]))) == 0.0
    many = np.random.default_rng(3).random((20000, 2))
    assert abs(lv.area(lv.hull(many)) - 1.0) < 0.01


def test_a_base_reconstructed_twelve_degrees_off_is_still_levelled():
    points = box()
    bottom = points[:, 2] == 0.0
    tilted = tipped(points, [-12.0, 1.0])
    angles = lv.levelling(tilted)
    assert abs(angles[0] - 12.0) <= 0.3 and abs(angles[1] + 1.0) <= 0.3
    assert flatness(tilted, angles, bottom) < 0.003
