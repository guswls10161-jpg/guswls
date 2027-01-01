"""Independent checks for same-net clearance and re-entry into terminal disks."""

from functools import lru_cache

from .exact_geometry import d2, orient, point_segment, segment_segment

LIMIT = 10**9


def close(d, r):
    n, q = d
    return n * LIMIT**2 < (r * LIMIT - 1) ** 2 * q


def returns(pts, r):
    # A closed disk is convex. Before the first exit, a segment whose two
    # endpoints are strictly inside cannot touch the circle. The first crossing
    # segment cannot turn back. Check every whole segment after that crossing.
    p = pts[0]
    outside = False
    for a, b in zip(pts, pts[1:]):
        if outside and close(point_segment(p, a, b), r):
            return True
        if d2(p, b) >= r * r:
            outside = True
    return False


@lru_cache(400000)
def check(pts, r1, r2):
    errors = []
    if len(pts) < 2 or any(a == b for a, b in zip(pts, pts[1:])):
        errors.append("zero")
    if any(orient(a, b, c) == 0 for a, b, c in zip(pts, pts[1:], pts[2:])):
        errors.append("uncompressed_or_backtracking")
    for i in range(len(pts) - 3):
        for j in range(i + 2, len(pts) - 1):
            if close(segment_segment(pts[i], pts[i + 1], pts[j], pts[j + 1]), 4):
                errors.append("self_4")
    if returns(pts, r1):
        errors.append("return_start_" + str(r1))
    if returns(pts[::-1], r2):
        errors.append("return_end_" + str(r2))
    return errors


def controls():
    assert returns(((0, 0), (4, 0), (4, 4), (8, 8), (4, 4)), 6)
    assert not returns(((0, 0), (4, 0), (8, 4), (8, 8)), 6)
    assert returns(((0, 0), (8, 0), (0, 8)), 6)  # endpoints safe, interior unsafe
    assert returns(((0, 0), (6, 0), (4, 0)), 6)  # equality counts as exit
    assert not returns(((0, 0), (6, 0), (6, 6)), 6)
    assert not close((16, 1), 4) and close((8, 1), 4)
    assert "self_4" in check(((0, 0), (4, 4), (4, 0), (0, 4)), 6, 6)
    assert "self_4" in check(((0, 0), (8, 0), (12, 0), (4, 0)), 6, 6)
    assert "self_4" not in check(((0, 0), (8, 0), (8, 4), (0, 4)), 6, 6)
    assert "uncompressed_or_backtracking" in check(((0, 0), (4, 0), (8, 0)), 6, 6)
