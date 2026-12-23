import heapq
import math
from collections import deque

SMALLEST = 40
THIN = 0.2
LARGEST = 4000
TROUBLED = 0.03
PADDING, FINE_PADDING, MANY_ISLANDS = 3.0, 2.0, 500


def pack_margin(islands, texture):
    return (FINE_PADDING if islands > MANY_ISLANDS else PADDING) / texture


def roots(count):
    return list(range(count))


def found(parent, k):
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


def patched(labels, links):
    parent = roots(len(labels))
    for a, b, _, crease, apart in links:
        if not crease and not apart and labels[a] == labels[b]:
            ra, rb = found(parent, a), found(parent, b)
            if ra != rb:
                parent[rb] = ra
    return [found(parent, k) for k in range(len(labels))]


def compactness(area, rim):
    return 4.0 * math.pi * area / max(rim * rim, 1e-30)


def merged(labels, links, areas, rims, smallest=SMALLEST, thin=THIN, largest=LARGEST):
    patch = patched(labels, links)
    faces, area, rim = {}, {}, {}
    for k, p in enumerate(patch):
        faces[p] = faces.get(p, 0) + 1
        area[p] = area.get(p, 0.0) + areas[k]
        rim[p] = rim.get(p, 0.0) + rims[k]
    near = {p: {} for p in faces}
    for a, b, length, _, apart in links:
        pa, pb = patch[a], patch[b]
        if pa == pb:
            continue
        rim[pa] += length
        rim[pb] += length
        if not apart:
            near[pa][pb] = near[pa].get(pb, 0.0) + length
            near[pb][pa] = near[pb].get(pa, 0.0) + length
    parent = {p: p for p in faces}

    def wanting(p):
        return faces[p] < smallest or compactness(area[p], rim[p]) < thin

    queue = [(area[p], p) for p in faces if wanting(p)]
    heapq.heapify(queue)
    while queue:
        _, p = heapq.heappop(queue)
        if parent[p] != p or not wanting(p):
            continue
        options = [(length, q) for q, length in near[p].items() if faces[p] + faces[q] <= largest or faces[p] < smallest]
        if not options:
            continue
        length, q = max(options)
        keep, gone = (q, p) if len(near[q]) >= len(near[p]) else (p, q)
        parent[gone] = keep
        faces[keep] += faces[gone]
        area[keep] += area[gone]
        rim[keep] += rim[gone] - 2.0 * length
        for other, shared in near.pop(gone).items():
            del near[other][gone]
            if other != keep:
                near[keep][other] = near[keep].get(other, 0.0) + shared
                near[other][keep] = near[other].get(keep, 0.0) + shared
        if wanting(keep):
            heapq.heappush(queue, (area[keep], keep))

    def chart(p):
        while parent[p] != p:
            p = parent[p]
        return p
    return [chart(p) for p in patch]


def troubled(chart, crushed, share=TROUBLED):
    total, bad = {}, {}
    for c, crush in zip(chart, crushed):
        total[c] = total.get(c, 0) + 1
        bad[c] = bad.get(c, 0) + bool(crush)
    return {c for c in total if bad[c] > share * total[c]}


def blended(coarse, fine, bad):
    named = {}
    return [named.setdefault((c in bad, f if c in bad else c), len(named)) for c, f in zip(coarse, fine)]


def cuts(edges, chart):
    inside = [k for k, (_, _, fa, fb) in enumerate(edges) if fb >= 0 and chart[fa] == chart[fb]]
    border = [k for k, (_, _, fa, fb) in enumerate(edges) if fb < 0 or chart[fa] != chart[fb]]
    across = {}
    for k in inside:
        _, _, fa, fb = edges[k]
        across.setdefault(fa, []).append((fb, k))
        across.setdefault(fb, []).append((fa, k))
    tree, seen = set(), set()
    for start in range(len(chart)):
        if start in seen:
            continue
        seen.add(start)
        line = deque([start])
        while line:
            face = line.popleft()
            for other, k in across.get(face, ()):
                if other not in seen:
                    seen.add(other)
                    tree.add(k)
                    line.append(other)
    loose = [k for k in inside if k not in tree]
    degree, touching = {}, {}
    for k in loose:
        va, vb, fa, _ = edges[k]
        for v in (va, vb):
            degree[(chart[fa], v)] = degree.get((chart[fa], v), 0) + 1
            touching.setdefault((chart[fa], v), []).append(k)
    bounded = set()
    for k in border:
        va, vb, fa, fb = edges[k]
        for c in {chart[fa]} | ({chart[fb]} if fb >= 0 else set()):
            bounded.add(c)
            for v in (va, vb):
                degree[(c, v)] = degree.get((c, v), 0) + 1
    alive = set(loose)
    tips = deque(key for key, count in degree.items() if count == 1)
    while tips:
        key = tips.popleft()
        if degree.get(key) != 1:
            continue
        left = [k for k in touching.get(key, ()) if k in alive]
        if not left:
            continue
        k = left[0]
        alive.discard(k)
        va, vb, fa, _ = edges[k]
        for v in (va, vb):
            other = (chart[fa], v)
            degree[other] -= 1
            if degree[other] == 1:
                tips.append(other)
    opened = {chart[edges[k][2]] for k in alive}
    sealed = {}
    for k in inside:
        c = chart[edges[k][2]]
        if c not in bounded and c not in opened and c not in sealed:
            sealed[c] = k
    return alive | set(sealed.values())
