import math

SEAL_PASSES = 6
STRAY = 0.002
SHEET_RIM = 60
SOLID_SHARE = 0.05
FLAT = 1e-12
FOLD, FOLD_PASSES, FOLD_REACH = -0.2, 6, 3
SHATTERED = 8
FOLD_ALLOWANCE, FOLD_SHARE = 25, 0.0025
WATERTIGHT_TRIES = 2
UNFOLD_LOSS = 0.05
CRUMPLED = 0.02
WHOLE, LADDER = 0.98, 1.25


def edge_key(a, b):
    return (a, b) if a < b else (b, a)


def edge_owners(faces):
    owners = {}
    for index, face in enumerate(faces):
        for k in range(3):
            owners.setdefault(edge_key(face[k], face[(k + 1) % 3]), []).append(index)
    return owners


def open_edges(faces):
    return sum(len(around) != 2 for around in edge_owners(faces).values())


def distinct(faces):
    seen, kept = set(), []
    for face in faces:
        corners = frozenset(face)
        if len(corners) == 3 and corners not in seen:
            seen.add(corners)
            kept.append(tuple(int(v) for v in face))
    return kept


def pruned(faces, rings, bad):
    owners = edge_owners(faces)
    doomed = {index for edge in bad if len(owners[edge]) > 1 for index in owners[edge]}
    if rings:
        near = {v for edge in bad for v in edge}
        for _ in range(rings):
            touched = {index for index, face in enumerate(faces) if near.intersection(face)}
            doomed |= touched
            near |= {v for index in touched for v in faces[index]}
    return [face for index, face in enumerate(faces) if index not in doomed]


def next_rim(faces, owners, edge, pivot):
    face = owners[edge][0]
    for _ in range(len(faces)):
        far = next(v for v in faces[face] if v != pivot and v not in edge)
        edge = edge_key(pivot, far)
        around = owners[edge]
        if len(around) == 1:
            return edge, far
        if len(around) != 2:
            return None
        face = around[0] if around[1] == face else around[1]
    return None


def simple_loops(walk):
    path, place, found = [], {}, []
    for vertex in walk:
        if vertex in place:
            start = place[vertex]
            found.append(path[start:])
            for gone in path[start + 1:]:
                del place[gone]
            del path[start + 1:]
        else:
            place[vertex] = len(path)
            path.append(vertex)
    if len(path) > 1:
        found.append(path)
    return [loop for loop in found if len(loop) >= 3]


def rim_loops(faces):
    owners = edge_owners(faces)
    rim = [edge for edge, around in owners.items() if len(around) == 1]
    used, loops = set(), []
    for start in rim:
        if start in used:
            continue
        walk, edge, pivot = [], start, start[1]
        while edge not in used:
            used.add(edge)
            walk.append(pivot)
            step = next_rim(faces, owners, edge, pivot)
            if step is None:
                walk = []
                break
            edge, pivot = step
        if edge == start and walk:
            loops.extend(simple_loops(walk))
    return loops


def minus(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def loop_normal(points, loop):
    total = [0.0, 0.0, 0.0]
    for k, vertex in enumerate(loop):
        here, there = points[vertex], points[loop[(k + 1) % len(loop)]]
        total[0] += (here[1] - there[1]) * (here[2] + there[2])
        total[1] += (here[2] - there[2]) * (here[0] + there[0])
        total[2] += (here[0] - there[0]) * (here[1] + there[1])
    return tuple(total)


def ear_score(before, tip, after, normal):
    lean = cross(minus(tip, before), minus(after, tip))
    spread = dot(minus(tip, before), minus(tip, before)) + dot(minus(after, tip), minus(after, tip)) + dot(minus(after, before), minus(after, before))
    shape = math.sqrt(dot(lean, lean)) / max(spread, 1e-30)
    return shape if dot(lean, normal) > 0 else shape - 1.0


def clipped(points, loop, taken):
    ring, made = list(loop), []
    normal = loop_normal(points, ring)
    while len(ring) > 3:
        best = None
        for k in range(len(ring)):
            before, tip, after = ring[k - 1], ring[k], ring[(k + 1) % len(ring)]
            if edge_key(before, after) in taken:
                continue
            score = ear_score(points[before], points[tip], points[after], normal)
            if best is None or score > best[0]:
                best = (score, k)
        if best is None:
            return None
        k = best[1]
        before, after = ring[k - 1], ring[(k + 1) % len(ring)]
        made.append((before, ring[k], after))
        taken.add(edge_key(before, after))
        del ring[k]
    made.append(tuple(ring))
    return made


def fanned(points, loop):
    count = len(loop)
    points.append(tuple(sum(points[v][axis] for v in loop) / count for axis in range(3)))
    hub = len(points) - 1
    return [(loop[k], loop[(k + 1) % count], hub) for k in range(count)]


def facing(faces, owners, loop, patch):
    owner = faces[owners[edge_key(loop[0], loop[1])][0]]
    along = directed(owner, loop[0], loop[1])
    patched = next(face for face in patch if loop[0] in face and loop[1] in face)
    return [face[::-1] for face in patch] if directed(patched, loop[0], loop[1]) == along else patch


def capped(points, faces):
    faces = list(faces)
    loops = rim_loops(faces)
    if not loops:
        return faces
    present = {frozenset(face): index for index, face in enumerate(faces)}
    owners = edge_owners(faces)
    taken = set(owners)
    lone, made = set(), []
    for loop in loops:
        if len(loop) == 3 and frozenset(loop) in present:
            lone.add(present[frozenset(loop)])
            continue
        trial = set(taken)
        patch = clipped(points, loop, trial)
        if patch is None:
            patch = fanned(points, loop)
        else:
            taken = trial
        made.extend(facing(faces, owners, loop, patch))
    return [face for index, face in enumerate(faces) if index not in lone] + made


def directed(face, a, b):
    return any(face[k] == a and face[(k + 1) % 3] == b for k in range(3))


def solid_volume(points, group):
    total = 0.0
    for a, b, c in group:
        total += dot(points[a], cross(points[b], points[c])) / 6.0
    return total


def solids(points, faces):
    faces = [tuple(face) for face in faces]
    owners = edge_owners(faces)
    seen, groups = [False] * len(faces), []
    for start in range(len(faces)):
        if seen[start]:
            continue
        seen[start] = True
        stack, group = [start], []
        while stack:
            index = stack.pop()
            face = faces[index]
            group.append(index)
            for k in range(3):
                a, b = face[k], face[(k + 1) % 3]
                around = owners[edge_key(a, b)]
                if len(around) != 2:
                    continue
                other = around[0] if around[1] == index else around[1]
                if seen[other]:
                    continue
                seen[other] = True
                if directed(faces[other], a, b):
                    faces[other] = faces[other][::-1]
                stack.append(other)
        groups.append(group)
    return faces, groups


def compact(points, faces):
    order = {}
    for face in faces:
        for vertex in face:
            order.setdefault(vertex, len(order))
    return [points[vertex] for vertex in order], [tuple(order[vertex] for vertex in face) for face in faces]


def bad_edges(faces):
    return [edge for edge, around in edge_owners(faces).items() if len(around) != 2 or directed(faces[around[0]], *edge) == directed(faces[around[1]], *edge)]


def flaws(points, faces):
    faces = [tuple(face) for face in faces]
    given = bad_edges(faces)
    if not given:
        return faces, given
    spun = solids(points, faces)[0]
    turned = bad_edges(spun)
    return (spun, turned) if len(turned) < len(given) else (faces, given)


def oriented(points, faces, crumb=STRAY):
    groups = solids(points, faces)[1]
    faces = flaws(points, faces)[0]
    sized = []
    for group in groups:
        volume = solid_volume(points, [faces[index] for index in group])
        if volume < 0:
            for index in group:
                faces[index] = faces[index][::-1]
        sized.append((abs(volume), group))
    largest = max((volume for volume, _ in sized), default=0.0)
    kept = [group for volume, group in sized if len(sized) == 1 or volume >= crumb * largest and volume > FLAT]
    if not kept:
        kept = [group for _, group in sized]
    return [faces[index] for group in kept for index in sorted(group)]


def unit_normals(points, faces):
    normals = []
    for a, b, c in faces:
        lean = cross(minus(points[b], points[a]), minus(points[c], points[a]))
        reach = math.sqrt(dot(lean, lean)) or 1.0
        normals.append((lean[0] / reach, lean[1] / reach, lean[2] / reach))
    return normals


def beside(faces):
    owners = edge_owners(faces)
    around = [[] for _ in faces]
    for pair in owners.values():
        if len(pair) == 2:
            around[pair[0]].append(pair[1])
            around[pair[1]].append(pair[0])
    return around


def folded(points, faces, fold=FOLD):
    normals, around = unit_normals(points, faces), beside(faces)
    return [index for index, near in enumerate(around) if len(near) == 3 and sum(dot(normals[index], normals[other]) for other in near) < 3 * fold]


def patches(around, doomed):
    seen, found = set(), []
    for start in doomed:
        if start in seen:
            continue
        seen.add(start)
        stack, patch = [start], []
        while stack:
            index = stack.pop()
            patch.append(index)
            for other in around[index]:
                if other in doomed and other not in seen:
                    seen.add(other)
                    stack.append(other)
        found.append(patch)
    return found


def recapped(points, faces, doomed, fewer):
    count = len(points)
    trial, bad = flaws(points, capped(points, [face for index, face in enumerate(faces) if index not in doomed]))
    still = folded(points, trial)
    if not bad and len(still) < fewer:
        return trial, set()
    del points[count:]
    return None, {v for edge in bad for v in edge} | {v for index in still for v in trial[index]}


def enclosed(points, faces):
    turned, groups = solids(points, faces)
    return sum(abs(solid_volume(points, [turned[index] for index in group])) for group in groups)


def unfolded(points, faces, passes=FOLD_PASSES, reach=FOLD_REACH, loss=UNFOLD_LOSS):
    faces, rings = list(faces), 1
    whole = enclosed(points, faces)
    for _ in range(passes * reach):
        bent = folded(points, faces)
        if not bent or rings > reach:
            break
        around, doomed = beside(faces), set(bent)
        for _ in range(rings):
            doomed |= {other for index in doomed for other in around[index]}
        trial, blamed = recapped(points, faces, doomed, len(bent))
        if trial is None:
            spared = {index for patch in patches(around, doomed) if not blamed.isdisjoint(v for face in patch for v in faces[face]) for index in patch}
            trial = recapped(points, faces, doomed - spared, len(bent))[0] if doomed - spared else None
        if trial is None:
            rings += 1
        elif abs(enclosed(points, trial) - whole) > loss * whole:
            break
        else:
            faces = trial
    return faces


def seal(points, faces, passes=SEAL_PASSES):
    points = [tuple(float(c) for c in point) for point in points]
    faces, bad = flaws(points, distinct(faces))
    before = len(bad)
    best = (before, faces, len(points))
    used = 0
    for rings in range(passes):
        if not bad:
            break
        used = rings + 1
        faces, bad = flaws(points, capped(points, pruned(faces, rings, bad)))
        if len(bad) < best[0]:
            best = (len(bad), faces, len(points))
    left, faces, count = best
    points = points[:count]
    if not left:
        faces = unfolded(points, faces)
    faces = oriented(points, faces)
    points, faces = compact(points, faces)
    return points, faces, {'flawsBefore': before, 'flaws': len(flaws(points, faces)[1]), 'openEdges': open_edges(faces), 'passes': used, 'triangles': len(faces), 'foldedFaces': len(folded(points, faces))}


def strays(islands, stray=STRAY, sheet_rim=SHEET_RIM, solid_share=SOLID_SHARE):
    body = max(range(len(islands)), key=lambda k: islands[k]['faces'])
    turned = islands[body]['volume'] < 0
    largest = abs(islands[body]['volume'])
    least, most = islands[body]['low'], islands[body]['high']
    drop, flip = set(), {body} if turned else set()
    for k, island in enumerate(islands):
        if k == body:
            continue
        volume = -island['volume'] if turned else island['volume']
        inside = all(least[axis] <= island['low'][axis] and island['high'][axis] <= most[axis] for axis in range(3))
        reverse = turned
        if volume < 0 and not inside:
            volume, reverse = -volume, not turned
        if volume < stray * largest or island['rim'] > sheet_rim and volume < solid_share * largest:
            drop.add(k)
        elif reverse:
            flip.add(k)
    return drop, flip


def defects(report, budget, sound, whole=1):
    unfit = int(report['volume'] <= sound) + int(report['triangles'] > budget) + int(report['solids'] > whole + SHATTERED)
    return (unfit, report['nonManifoldEdges'] + report['insideOutSolids'], report['foldedFaces'])


def kept_reach(before, after):
    spans = [(after[1][axis] - after[0][axis]) / max(before[1][axis] - before[0][axis], 1e-12) for axis in range(3)]
    return min(spans)


def finest_whole(finest, coarsest, keeps, whole=WHOLE, ladder=LADDER):
    voxel = finest
    while voxel < coarsest:
        if keeps(voxel) >= whole:
            return voxel
        voxel *= ladder
    return coarsest


def crumpled(report, sound, share=CRUMPLED):
    return report['volume'] <= sound or report['foldedFaces'] > share * max(report['triangles'], 1)


def closed(report, budget, sound, whole=1):
    return defects(report, budget, sound, whole)[:2] == (0, 0)


def tolerable(report, budget):
    return report['foldedFaces'] <= max(FOLD_ALLOWANCE, int(budget * FOLD_SHARE))


def settled(report, budget, sound, whole=1):
    return closed(report, budget, sound, whole) and tolerable(report, budget)
