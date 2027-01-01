"""Route costs, per-layer lengths, conflicts and native path conversion."""

import numpy as np
import shapely as sh

LAYERS = ("m1", "m2", "m3", "m4")


def parts(row):
    """Lengths as x+y*sqrt(2) where x,y are integer micrometres."""
    lens = []
    bends = axis = diag = 0
    for layer in LAYERS:
        x = y = 0
        last = None
        pts = row[layer]
        for p, q in zip(pts, pts[1:]):
            dx, dy = q[0] - p[0], q[1] - p[1]
            direction = ((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))
            bends += int(last is not None and direction != last)
            last = direction
            if dx and dy:
                assert abs(dx) == abs(dy)
                y += abs(dx)
            else:
                x += abs(dx) + abs(dy)
        axis += x
        diag += y
        lens.append(x + y * 2**0.5)
    return axis + 25 * bends, diag, lens, bends


def conflicts(pool, net):
    """Pairs sharing a layer that fail any inter-net clearance test."""
    edges = set()
    cols = np.arange(len(net))

    def check(tree, objects, radius, owners, query_ids):
        a, b = tree.query(objects, predicate="dwithin", distance=radius - 1e-8)
        i, j = query_ids[a], owners[b]
        ok = net[i] != net[j]
        low, high = np.minimum(i[ok], j[ok]), np.maximum(i[ok], j[ok])
        edges.update(zip(low.tolist(), high.tolist()))

    for layer, key in enumerate(LAYERS):
        wires = np.array([sh.LineString(r[key]) for r in pool])
        adjacent = [k for k in (layer - 1, layer) if 0 <= k < 3]
        vias = sh.points([r[LAYERS[k]][-1] for k in adjacent for r in pool])
        owners = np.tile(cols, len(adjacent))
        w, v = sh.STRtree(wires), sh.STRtree(vias)
        check(w, wires, 8, cols, cols)
        check(v, vias, 12, owners, owners)
        check(v, wires, 10, owners, cols)
    return sorted(edges)


def cost(r):
    a, d, _, _ = parts(r)
    return a + d * 2**0.5


def arr(routes):
    v = np.zeros((len(routes), 13), np.int32)
    v[:, 12] = -1
    for i, r in enumerate(routes):
        v[i, :2] = r["m1"][0]
        for j, layer in enumerate(LAYERS):
            pts = r[layer]
            v[i, 2 * j + 2 : 2 * j + 4] = pts[-1]
            if len(pts) > 2:
                assert v[i, 12] == -1 and len(pts) == 3
                v[i, 12] = j
                v[i, 10:12] = pts[1]
    assert (v[:, :12] % 4 == 0).all()
    v[:, :12] //= 4
    return v


def octile(delta):
    return delta.max(-1) + (0.4142135623730951) * delta.min(-1)


def routekey(r):
    return tuple(tuple(tuple(p) for p in r[layer]) for layer in LAYERS)


def facts(case, cols):
    ix = np.array([i for i, r in cols], dtype=int)
    rows = [r for i, r in cols]
    items = [parts(r) for r in rows]
    L = np.asarray([x[2] for x in items])
    T = L.sum(1)
    V = T + 25 * np.array([x[3] for x in items])
    return ix, rows, L, T, V


def partial_eval(n, cols):
    return n - len(cols), sum(cost(r) for i, r in cols)


D = np.sqrt(32.0)


def _jobs(site, micro, cost):
    job = np.empty((len(site), 7), np.int32)
    job[:, 0:2] = site // 4
    job[:, 2:4] = micro // 4
    q = np.arange(1 + int(np.ceil(np.max(cost) / D)))
    delta = cost[:, None] - q[None, :] * D
    diag = np.argmin(abs(delta - np.rint(delta)), axis=1)
    axial = np.rint(cost - diag * D).astype(int)
    turns = axial % 4
    job[:, 4] = (axial - 25 * turns) // 4
    job[:, 5] = diag
    job[:, 6] = turns
    return job, cost - 25 * turns


def _pack(names, out):
    net = []
    for i, name in enumerate(names):
        z = (out[i, :12] * 4).reshape(6, 2).tolist()
        layers = {f"m{j + 1}": [z[j], z[j + 1]] for j in range(4)}
        if out[i, 12] >= 0:
            layers["m" + str(1 + out[i, 12])].insert(1, z[5])
        net.append(dict(netname=name, **layers))
    return net
