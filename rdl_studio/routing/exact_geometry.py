"""Independent integer audit for ASK 2027, with arbitrary polyline layers.
This independent validator receives parsed inputs and routes directly in polylines().
All geometry and ratio checks use integer arithmetic. Decimal output is
for reporting and comparison with rounded reference metadata only.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal as D
from fractions import Fraction

SQRT2 = D(2).sqrt()
LAYERS = ("m1", "m2", "m3", "m4")
CELL = 64


def require(ok, *msg):
    if not ok:
        raise ValueError(" ".join(map(str, msg)))


@dataclass(frozen=True)
class Length:
    """a + b*sqrt(2), with integer coefficients."""

    a: int = 0
    b: int = 0

    def __add__(self, other):
        return Length(self.a + other.a, self.b + other.b)

    def times(self, k):
        return Length(k * self.a, k * self.b)

    def __lt__(self, other):
        x, y = self.a - other.a, self.b - other.b
        if x >= 0 and y >= 0:
            return False
        if x <= 0 and y <= 0:
            return True
        return x * x < 2 * y * y if x > 0 else x * x > 2 * y * y

    def decimal(self):
        return D(self.a) + D(self.b) * SQRT2


def check_ratio(a, b, limit, key):
    # Revised Q&A 3477: absolute tolerance on ratios only.
    limit += Fraction(1, 10**9)
    require(not b.times(limit.numerator) < a.times(limit.denominator), "ratio", key, limit)


def fmt(d):
    return format(d, ".12f")


def point(value, w, h):
    require(type(value) is list and len(value) == 2, "malformed point", value)
    for v in value:
        require(
            type(v) in (int, D, float) and 0 <= v <= max(w, h) and v == int(v) and int(v) % 4 == 0,
            "non-grid coordinate",
            value,
        )
    x, y = map(int, value)
    require(x <= w and y <= h, "out-of-bounds point", value)
    return x, y


def distance(a, b):
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    require(dx or dy, "zero length", a)
    require(dx == 0 or dy == 0 or dx == dy, "not an octilinear edge", a, b)
    return Length(0, dx) if dx and dy else Length(dx + dy, 0)


def d2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def point_segment(p, a, b):
    """Exact squared distance as (numerator, positive denominator)."""
    x, y = b[0] - a[0], b[1] - a[1]
    u, v = p[0] - a[0], p[1] - a[1]
    n, t = x * x + y * y, x * u + y * v
    if t <= 0:
        return d2(p, a), 1
    if t >= n:
        return d2(p, b), 1
    return (x * v - y * u) ** 2, n


def orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def intersects(a, b, c, d):
    for i in (0, 1):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    return orient(a, b, c) * orient(a, b, d) <= 0 and orient(c, d, a) * orient(c, d, b) <= 0


def segment_segment(a, b, c, d):
    if intersects(a, b, c, d):
        return 0, 1
    # For disjoint planar segments, at least one endpoint realizes the minimum.
    x, y = point_segment(a, c, d)
    for u, v in (point_segment(b, c, d), point_segment(c, a, b), point_segment(d, a, b)):
        if u * y < x * v:
            x, y = u, v
    return x, y


def bins(a, b, pad=0):
    for i in range((min(a[0], b[0]) - pad) // CELL, (max(a[0], b[0]) + pad) // CELL + 1):
        for j in range((min(a[1], b[1]) - pad) // CELL, (max(a[1], b[1]) + pad) // CELL + 1):
            yield i, j


def nearby(index, a, b, r):
    for cell in bins(a, b, r):
        yield from index.get(cell, ())


def clearance(squared, r, what, who, hits):
    n, d = squared
    require(n >= r * r * d, what, who, "distance^2", f"{n}/{d}", "minimum", r)
    if n == r * r * d:
        hits[what] += 1


def layer_check(layer, wires, vias, bumps, hits):
    """The expanded bounding boxes contain every possible spacing violation."""
    points, holes, tracks = defaultdict(list), defaultdict(list), defaultdict(list)
    for p in bumps:
        points[(p[0] // CELL, p[1] // CELL)].append(p)
    if layer == 0:
        vb, wb, label = 28, 26, "C4"
    else:
        vb, wb, label = 20, 18, "micro"
    for net, p in vias:
        for other, q in nearby(holes, p, p, 12):
            clearance((d2(p, q), 1), 12, "via-via", (layer + 1, net, p, other, q), hits)
        holes[(p[0] // CELL, p[1] // CELL)].append((net, p))
        if points:
            for q in nearby(points, p, p, vb):
                clearance((d2(p, q), 1), vb, "via-" + label, (net, p, q), hits)
    for net, pts in wires.items():
        own = pts[0] if layer == 0 else pts[-1]
        for a, b in zip(pts, pts[1:]):
            # The obstacle index stores segments, not just the last point
            # pair for each net. Nonconsecutive crossings are included.
            for other, c, d in set(nearby(tracks, a, b, 8)):
                if other != net:
                    clearance(
                        segment_segment(a, b, c, d),
                        8,
                        "wire-wire",
                        (layer + 1, net, other, a, b, c, d),
                        hits,
                    )
            for cell in bins(a, b):
                tracks[cell].append((net, a, b))
            for other, q in nearby(holes, a, b, 10):
                if other != net:
                    clearance(
                        point_segment(q, a, b), 10, "wire-via", (layer + 1, net, other, q), hits
                    )
            if points:
                for p in nearby(points, a, b, wb):
                    if p != own:
                        clearance(point_segment(p, a, b), wb, "wire-" + label, (net, p), hits)


def trace(pts, net, key):
    """Every 4 um lattice node, including interior points, exactly once."""
    visited = {pts[0]}
    last = None
    turns = 0
    length = Length()
    for a, b in zip(pts, pts[1:]):
        length += distance(a, b)
        direction = tuple((v > u) - (v < u) for u, v in zip(a, b))
        turns += int(last is not None and direction != last)
        last = direction
        steps = max(abs(a[k] - b[k]) for k in (0, 1)) // 4
        for j in range(1, steps + 1):
            p = (a[0] + 4 * j * direction[0], a[1] + 4 * j * direction[1])
            require(p not in visited, "revisited grid node", net, key, p)
            visited.add(p)
    return length, turns


def density(sites, candidates):
    xs, ys = sorted({x for x, y in candidates}), sorted({y for x, y in candidates})
    require(xs and ys, "C4 후보가 없습니다.")
    for axis in (xs, ys):
        require(all((b - a) % 152 == 0 for a, b in zip(axis, axis[1:])),
                "C4 후보는 152 µm 배치 격자 위에 있어야 합니다.")
    # If an expert removes candidates, leave their positions empty. The
    # physical size of a 3x3 window must not shrink or expand with CSV rows.
    xs = list(range(xs[0] - 304, xs[-1] + 305, 152))
    ys = list(range(ys[0] - 304, ys[-1] + 305, 152))
    peak = 0
    for i in range(len(xs) - 2):
        for j in range(len(ys) - 2):
            n = sum((x, y) in sites for x in xs[i : i + 3] for y in ys[j : j + 3])
            require(n <= 6, "C4 density", xs[i], ys[j], n)
            peak = max(n, peak)
    return peak


def polylines(routes, w, h, term, micro, candidates, limits):
    require(isinstance(routes, list) and len(routes) == len(term), "net count")
    wires = [{} for _ in LAYERS]
    vias = [[] for _ in LAYERS]
    lens = [Length() for _ in LAYERS]
    used, groups, hits = set(), defaultdict(list), Counter()
    bends, segments = 0, 0
    for row in routes:
        require(isinstance(row, dict) and set(row) == {"netname", *LAYERS}, "route keys")
        net = row["netname"]
        require(
            type(net) is str and net in term and net not in wires[0], "unknown/duplicate net", net
        )
        prev, total = None, Length()
        for j, key in enumerate(LAYERS):
            path = row[key]
            require(
                type(path) is list and len(path) >= 2, "layer needs two or more points", net, key
            )
            pts = [point(p, w, h) for p in path]
            a, b = pts[0], pts[-1]
            if j == 0:
                require(a in candidates and a not in used, "bad C4 assignment", net, a)
                used.add(a)
            else:
                require(a == prev, "layer discontinuity", net, key)
                vias[j - 1].append((net, a))
                vias[j].append((net, a))
            wires[j][net] = pts
            length, turns = trace(pts, net, key)
            bends += turns
            segments += len(pts) - 1
            total += length
            lens[j] += length
            prev = b
        require(prev == term[net], "wrong micro terminal", net)
        groups[net.split("_")[0]].append(total)
    peak = density(used, candidates)
    for j, data in enumerate(wires):
        layer_check(j, data, vias[j], candidates if j == 0 else micro if j == 3 else (), hits)
    total = sum(lens, Length())
    for j, key in enumerate(LAYERS):
        if key.upper() in limits:
            check_ratio(lens[j], total, limits[key.upper()], key)
    skew = {}
    for group, items in sorted(groups.items()):
        lo, hi = min(items), max(items)
        if group in limits:
            check_ratio(hi, lo, 1 + limits[group], group)
        skew[group] = dict(
            n=len(items),
            skew=fmt(hi.decimal() / lo.decimal() - 1),
            cap=str(limits[group]) if group in limits else None,
        )
    return dict(
        nets=len(routes),
        segments=segments,
        vias=3 * len(routes),
        bends=bends,
        peak_density=peak,
        axis_um=total.a,
        diagonal_component_um=total.b,
        length=fmt(total.decimal()),
        objective_n=total.a + 25 * bends,
        objective_q=total.b // 4,
        objective=fmt(total.decimal() + 25 * bends),
        m1_fraction=fmt(lens[0].decimal() / total.decimal()),
        m1_limit=str(limits["M1"]),
        groups=skew,
        at_minimum=dict(sorted(hits.items())),
    )
