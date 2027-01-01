import {
  type Layer,
  type Route,
  type BoardMark,
  type BoardProps,
  ALL,
  type Point,
  type Bounds,
  type Size,
  type Camera,
  type Segment,
  type Hit,
  type Row,
} from "./types";

export const clamp = (n: number, a: number, b: number) =>
  Math.max(a, Math.min(b, n));
export const dist = (a: Point, b: Point) =>
  Math.hypot(a[0] - b[0], a[1] - b[1]);
export const midpoint = (a: Point, b: Point) => [
  (a[0] + b[0]) / 2,
  (a[1] + b[1]) / 2,
];
export const at = (p: Point, c: Camera) => [
  (p[0] - c.x) / c.scale,
  (c.y - p[1]) / c.scale,
];
export const screen = (p: Point, c: Camera) => [
  c.x + c.scale * p[0],
  c.y - c.scale * p[1],
];
export const eventPoint = (
  e: { clientX: number; clientY: number },
  el: HTMLElement,
) => {
  const r = el.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
};

export function bounds(points: Point[], fallback: Bounds) {
  if (!points.length) return fallback;
  let left = Infinity,
    right = -Infinity,
    bottom = Infinity,
    top = -Infinity;
  for (const [x, y] of points) {
    left = Math.min(x, left);
    right = Math.max(x, right);
    bottom = Math.min(y, bottom);
    top = Math.max(y, top);
  }
  return { left, right, bottom, top };
}

export function frame(b: Bounds, s: Size) {
  const left = s.w > 430 ? 39 : 21;
  const right = 20;
  const scale = Math.min(
    Math.max(s.w - left - right, 1) / Math.max(60, b.right - b.left + 76),
    Math.max(s.h - 100, 1) / Math.max(60, b.top - b.bottom + 76),
  );
  return {
    scale,
    x: (s.w + left - right - (b.left + b.right) * scale) / 2,
    y: (s.h + 16 + (b.bottom + b.top) * scale) / 2,
  };
}

export function rescale(
  cam: Camera,
  pivot: Point,
  factor: number,
  fit: Camera,
  whole: Camera,
) {
  const scale = clamp(
    cam.scale * factor,
    Math.min(fit.scale, whole.scale) * 0.6,
    Math.max(fit.scale * 32, 1.5),
  );
  const k = scale / cam.scale;
  return {
    x: pivot[0] + (cam.x - pivot[0]) * k,
    y: pivot[1] + (cam.y - pivot[1]) * k,
    scale,
  };
}

export function geometry(
  routes: Route[],
  layers: Layer[],
  micro: BoardProps["micro"],
  missing: string[],
) {
  const rows: Row[] = [],
    segments: Segment[] = [],
    lengths = new Map<string, number>();
  const loose = new Set(missing);
  for (const r of routes) {
    let length = 0;
    for (const layer of ALL) {
      const path = r[layer] || [];
      const visible = layers.includes(layer);
      if (visible && path.length) rows.push({ name: r.netname, layer, path });
      for (let j = 1; j < path.length; j++) {
        const a = path[j - 1],
          b = path[j];
        length += dist(a, b);
        if (visible)
          segments.push({
            name: r.netname,
            layer,
            a,
            b,
            r1: layer === "m1" && j === 1 ? 20 : 0,
            r2: layer === "m4" && j === path.length - 1 ? 12 : 0,
          });
      }
    }
    lengths.set(r.netname, length);
  }
  if (layers.includes("m4")) {
    for (const [name, p] of Object.entries(micro || {})) {
      if (lengths.has(name) && !loose.has(name)) continue;
      segments.push({ name, layer: "m4", a: p, b: p, r1: 12, r2: 12 });
    }
  }
  return { rows, segments, lengths };
}

export function distanceToLine(p: Point, a: Point, b: Point) {
  const dx = b[0] - a[0],
    dy = b[1] - a[1];
  const u = clamp(
    ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1),
    0,
    1,
  );
  return Math.hypot(a[0] + dx * u - p[0], a[1] + dy * u - p[1]);
}
export function nearest(p: Point, segments: Segment[], limit: number) {
  let match: Hit | null = null;
  for (const { a, b, layer, name, r1, r2 } of segments) {
    const guard = limit + 20;
    if (
      Math.min(a[0], b[0]) - guard > p[0] ||
      Math.max(a[0], b[0]) + guard < p[0] ||
      Math.min(a[1], b[1]) - guard > p[1] ||
      Math.max(a[1], b[1]) + guard < p[1]
    )
      continue;
    const d = Math.min(
      distanceToLine(p, a, b),
      r1 ? dist(p, a) - r1 : Infinity,
      r2 ? dist(p, b) - r2 : Infinity,
    );
    if (d <= limit) {
      limit = d;
      match = { name, layer };
    }
  }
  return match;
}
export function cross(a: Point, b: Point, c: Point) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}
// Exact intersection, including wires crossing an annotation without an endpoint inside it.
export function inBox({ a, b, r1, r2 }: Segment, box: Bounds) {
  const { left, right, bottom, top } = box;
  const padDistance = ([x, y]: Point) =>
    Math.hypot(x - clamp(x, left, right), y - clamp(y, bottom, top));
  if ((r1 && padDistance(a) <= r1) || (r2 && padDistance(b) <= r2)) return true;
  if (
    Math.min(a[0], b[0]) > right ||
    Math.max(a[0], b[0]) < left ||
    Math.min(a[1], b[1]) > top ||
    Math.max(a[1], b[1]) < bottom
  )
    return false;
  const d = Math.abs(cross(a, b, [left + right - a[0], top + bottom - a[1]]));
  return (
    d <=
    Math.abs(b[1] - a[1]) * (right - left) +
      Math.abs(b[0] - a[0]) * (top - bottom)
  );
}
export function nearStroke(
  c: Point,
  d: Point,
  { a, b, r1, r2 }: Segment,
  r: number,
) {
  const gap = r + Math.max(r1, r2);
  if (
    Math.min(a[0], b[0]) > Math.max(c[0], d[0]) + gap ||
    Math.min(c[0], d[0]) > Math.max(a[0], b[0]) + gap ||
    Math.min(a[1], b[1]) > Math.max(c[1], d[1]) + gap ||
    Math.min(c[1], d[1]) > Math.max(a[1], b[1]) + gap
  )
    return false;
  if (
    cross(a, b, c) * cross(a, b, d) < 0 &&
    cross(c, d, a) * cross(c, d, b) < 0
  )
    return true;
  return (
    distanceToLine(c, a, b) <= r ||
    distanceToLine(d, a, b) <= r ||
    distanceToLine(a, c, d) <= r + r1 ||
    distanceToLine(b, c, d) <= r + r2
  );
}
export function isClosed(points: Point[]) {
  return points.length > 3 && dist(points[0], points[points.length - 1]) === 0;
}
export function enclosed([x, y]: Point, points: Point[]) {
  let inside = false;
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1],
      [x1, y1] = points[i];
    if (y0 > y !== y1 > y && x < x0 + ((x1 - x0) * (y - y0)) / (y1 - y0))
      inside = !inside;
  }
  return inside;
}
export function penMark(
  points: Point[],
  scale: number,
  layers: Layer[],
): BoardMark {
  const copy = [...points];
  if (copy.length > 3 && dist(copy[0], copy[copy.length - 1]) * scale <= 10)
    copy.push(copy[0]);
  return { kind: "brush", points: copy, layers };
}
export function marked(
  mark: BoardMark,
  segments: Segment[],
  brushRadius: number,
) {
  const names = new Set<string>();
  const box = bounds(mark.points, { left: 0, right: 0, bottom: 0, top: 0 });
  const closed = mark.kind === "brush" && isClosed(mark.points);
  const area = {
    left: box.left - brushRadius,
    right: box.right + brushRadius,
    bottom: box.bottom - brushRadius,
    top: box.top + brushRadius,
  };
  for (const seg of segments) {
    if (names.has(seg.name)) continue;
    if (mark.kind === "brush" && !inBox(seg, area)) continue;
    const match =
      mark.kind === "box"
        ? inBox(seg, box)
        : (closed && enclosed(seg.a, mark.points)) ||
          mark.points.some(
            (p, i) =>
              i > 0 && nearStroke(mark.points[i - 1], p, seg, brushRadius),
          );
    if (match) names.add(seg.name);
  }
  return [...names];
}
