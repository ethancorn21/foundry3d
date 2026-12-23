import math

from foundry3d.blender import charts


def grid(rows, columns, wrap_columns=False, wrap_rows=False):
    def vertex(r, c):
        return (r % rows if wrap_rows else r) * (columns + (0 if wrap_columns else 1)) + (c % columns if wrap_columns else c)
    faces = []
    for r in range(rows if wrap_rows else rows - 1):
        for c in range(columns if wrap_columns else columns - 1):
            a, b, d, e = vertex(r, c), vertex(r, c + 1), vertex(r + 1, c), vertex(r + 1, c + 1)
            faces += [(a, b, e), (a, e, d)]
    return faces


def edges_of(faces):
    owners = {}
    for index, face in enumerate(faces):
        for k in range(3):
            a, b = face[k], face[(k + 1) % 3]
            owners.setdefault((min(a, b), max(a, b)), []).append(index)
    return [(a, b, around[0], around[1] if len(around) > 1 else -1) for (a, b), around in owners.items()]


def opened(faces, slit):
    edges = edges_of(faces)
    cut = {(edges[k][0], edges[k][1]) for k in slit}
    parent = list(range(len(faces) * 3))

    def found(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    corner = {}
    for index, face in enumerate(faces):
        for k, v in enumerate(face):
            corner[(index, v)] = index * 3 + k
    for a, b, fa, fb in edges:
        if fb >= 0 and (a, b) not in cut:
            for v in (a, b):
                parent[found(corner[(fa, v)])] = found(corner[(fb, v)])
    spots = len({found(k) for k in range(len(faces) * 3)})
    sides = sum(2 if fb >= 0 and (a, b) in cut else 1 for a, b, fa, fb in edges)
    return spots - sides + len(faces)


def test_a_flat_disk_needs_no_extra_cut():
    faces = grid(6, 6)
    assert charts.cuts(edges_of(faces), [0] * len(faces)) == set()


def test_a_tube_is_slit_open_along_its_length_into_a_disk():
    faces = grid(10, 8, wrap_columns=True)
    slit = charts.cuts(edges_of(faces), [0] * len(faces))
    assert 0 < len(slit) <= 12 and opened(faces, slit) == 1


def test_a_closed_chart_gets_one_slit_and_a_torus_two_loops():
    faces = grid(8, 8, wrap_columns=True, wrap_rows=True)
    slit = charts.cuts(edges_of(faces), [0] * len(faces))
    assert opened(faces, slit) == 1


def test_charts_on_either_side_are_cut_separately():
    faces = grid(10, 8, wrap_columns=True)
    chart = [0 if index < len(faces) // 2 else 1 for index in range(len(faces))]
    slit = charts.cuts(edges_of(faces), chart)
    edges = edges_of(faces)
    for c in (0, 1):
        mine = [faces[k] for k in range(len(faces)) if chart[k] == c]
        own = {(edges[k][0], edges[k][1]) for k in slit if chart[edges[k][2]] == c}
        local = edges_of(mine)
        assert opened(mine, {k for k, e in enumerate(local) if (e[0], e[1]) in own}) == 1


def strip_links(count, length=1.0):
    return [(k, k + 1, length, False, False) for k in range(count - 1)]


def test_tiny_and_thin_patches_merge_into_the_neighbour_they_share_most_with():
    labels = [0] * 50 + [1] * 3 + [2] * 50
    links = strip_links(103)
    chart = charts.merged(labels, links, [1.0] * 103, [0.0] * 103, thin=0.0)
    assert len({chart[k] for k in range(50, 53)}) == 1 and chart[51] in (chart[0], chart[60])
    assert chart[0] != chart[60]


def test_creases_split_patches_but_do_not_stop_small_ones_merging():
    labels = [0] * 120
    links = [(k, k + 1, 1.0, k == 59, False) for k in range(119)]
    assert len(set(charts.merged(labels, links, [1.0] * 120, [0.0] * 120, thin=0.0))) == 2
    links = [(k, k + 1, 1.0, k in (59, 61), False) for k in range(119)]
    assert len(set(charts.merged(labels, links, [1.0] * 120, [0.0] * 120, thin=0.0))) == 2


def test_the_focus_split_is_never_merged_across():
    labels = [0] * 10 + [0] * 10
    links = [(k, k + 1, 1.0, False, k == 9) for k in range(19)]
    chart = charts.merged(labels, links, [1.0] * 20, [0.0] * 20)
    assert chart[0] != chart[15]


def test_fine_wireframes_pack_with_two_pixels_of_padding():
    assert charts.pack_margin(500, 2048) == 3.0 / 2048
    assert charts.pack_margin(501, 2048) == 2.0 / 2048
    assert charts.pack_margin(40, 1024) == 3.0 / 1024


def test_compactness_tells_a_strip_from_a_square():
    assert charts.compactness(1.0, 4.0) > 0.7 and charts.compactness(10.0, 22.0) < 0.3
    assert math.isclose(charts.compactness(math.pi, 2 * math.pi), 1.0)
