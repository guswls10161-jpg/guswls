import { type Graphics } from "pixi.js";
import {
  type Layer,
  type BoardMark,
  LAYER_COLORS,
  ALL,
  INK,
  type Point,
  type Size,
  type Camera,
  type Row,
  type Batch,
} from "./types";
import { clamp, screen, isClosed } from "./geometry";

// One vector display list feeds both WebGL and the no-GPU canvas renderer.
export function artwork(rows: Row[], selection: Set<string>, scale: number) {
  const all: Batch[] = [];
  const wire = Math.max(4, 1.38 / scale);
  const c4Radius = Math.max(20, 2.25 / scale);
  const microRadius = Math.max(12, 1.52 / scale);
  const viaRadius = Math.max(4, 0.85 / scale);
  function group(part: Row[], alpha: number, highlight = false) {
    const c4: Point[] = [],
      micro: Point[] = [],
      vias: Point[] = [];
    const paths: Record<Layer, Point[][]> = { m1: [], m2: [], m3: [], m4: [] };
    for (const row of part) {
      const { path, layer } = row;
      paths[layer].push(path);
      if (layer === "m1") c4.push(path[0]);
      if (layer === "m4") micro.push(path[path.length - 1]);
      else vias.push(path[path.length - 1]);
    }
    if (highlight)
      all.push({
        paths: part.map((r) => r.path),
        weight: wire + 4 / scale,
        color: "#ffe9a7",
        alpha: 0.42,
      });
    for (const layer of ALL) {
      if (paths[layer].length)
        all.push({
          paths: paths[layer],
          weight: wire + (highlight ? 1 / scale : 0),
          color: LAYER_COLORS[layer],
          alpha,
        });
    }
    if (vias.length)
      all.push({
        pads: vias,
        radius: viaRadius,
        color: "#d6eeff",
        alpha: alpha * 0.84,
      });
    if (c4.length) {
      all.push({ pads: c4, radius: c4Radius, color: LAYER_COLORS.m1, alpha });
      all.push({
        pads: c4,
        radius: c4Radius * 0.53,
        color: "#3f352e",
        alpha: 1,
      });
      if (c4Radius * scale > 5)
        all.push({
          pads: c4,
          radius: c4Radius * 0.25,
          color: "#ffe2a0",
          alpha,
        });
    }
    if (micro.length) {
      all.push({
        pads: micro,
        radius: microRadius,
        color: LAYER_COLORS.m4,
        alpha,
      });
      if (microRadius * scale > 3)
        all.push({
          pads: micro,
          radius: microRadius * 0.48,
          color: "#0e504b",
          alpha: 1,
        });
    }
  }
  if (selection.size) {
    group(
      rows.filter((r) => !selection.has(r.name)),
      0.29,
    );
    group(
      rows.filter((r) => selection.has(r.name)),
      1,
      true,
    );
  } else group(rows, 0.98);
  return all;
}

export function pathCommands(
  out: Graphics | CanvasRenderingContext2D,
  batch: Batch,
  k = 1,
) {
  if (batch.paths) {
    for (const path of batch.paths) {
      out.moveTo(k * path[0][0], k * path[0][1]);
      for (let i = 1; i < path.length; i++)
        out.lineTo(k * path[i][0], k * path[i][1]);
    }
  }
}
export function plotGPU(lines: Graphics, batches: Batch[], level: number) {
  // Pixi tessellates circles according to drawing-space radii. Normalize the
  // geometry first so a 2 px pad at overview zoom uses only a few triangles.
  const k = clamp(level, 0.025, 1);
  lines.clear();
  lines.scale.set(1 / k);
  for (const batch of batches) {
    const { pads, radius, weight, color, alpha } = batch;
    if (pads && radius) {
      for (const [x, y] of pads) lines.circle(x * k, y * k, radius * k);
      lines.fill({ color, alpha });
    } else {
      pathCommands(lines, batch, k);
      lines.stroke({
        width: k * (weight || 1),
        color,
        alpha,
        cap: "butt",
        join: "round",
      });
    }
  }
}
export function plotCanvas(
  ctx: CanvasRenderingContext2D,
  c: Camera,
  batches: Batch[],
) {
  ctx.save();
  ctx.translate(c.x, c.y);
  ctx.scale(c.scale, -c.scale);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const batch of batches) {
    const { pads, radius, weight, color, alpha } = batch;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    if (pads && radius) {
      for (const [x, y] of pads) {
        ctx.moveTo(x + radius, y);
        ctx.arc(x, y, radius, 0, Math.PI * 2);
      }
      ctx.fillStyle = color;
      ctx.fill();
    } else {
      pathCommands(ctx, batch);
      ctx.lineWidth = weight || 1;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
  }
  ctx.restore();
}

export function nextStep(x: number) {
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  return ([1, 2, 5, 10].find((n) => p * n >= x) || 10) * p;
}
export function canvasContext(canvas: HTMLCanvasElement, s: Size) {
  const w = Math.max(1, Math.round(s.w * s.dpr)),
    h = Math.max(1, Math.round(s.h * s.dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(s.dpr, 0, 0, s.dpr, 0, 0);
  ctx.clearRect(0, 0, s.w, s.h);
  return ctx;
}

export function grid(
  ctx: CanvasRenderingContext2D,
  s: Size,
  c: Camera,
  width: number,
  height: number,
  c4: Point[],
  micro: Point[],
  scaleAlpha: number,
) {
  const { w, h } = s;
  const k = c.scale;
  ctx.fillStyle = INK;
  ctx.fillRect(0, 0, w, h);
  const x1 = c.x,
    y1 = c.y - height * k;
  ctx.fillStyle = "#112740";
  ctx.fillRect(x1, y1, width * k, height * k);
  const step = nextStep(72 / k);
  const left = -c.x / k,
    bottom = (c.y - h) / k;
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, Consolas, monospace";
  for (const major of [false, true]) {
    const spacing = major ? step : step / 4;
    ctx.strokeStyle = major ? "#31608670" : "#34608a36";
    ctx.fillStyle = "#92afcb";
    ctx.beginPath();
    ctx.textAlign = "center";
    for (
      let i = Math.ceil(left / spacing);
      i <= (left + w / k) / spacing;
      i++
    ) {
      if (!major && i % 4 === 0) continue;
      const x = Math.round(c.x + i * k * spacing) + 0.5;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      if (major && i >= 0 && i * spacing <= width && x > 35 && x < w - 16) {
        ctx.fillText(String(Math.round(i * spacing)), x, h - 11);
      }
    }
    ctx.textAlign = "left";
    for (
      let i = Math.ceil(bottom / spacing);
      i <= (bottom + h / k) / spacing;
      i++
    ) {
      if (!major && i % 4 === 0) continue;
      const y = Math.round(c.y - i * k * spacing) + 0.5;
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      if (
        major &&
        i >= 0 &&
        i * spacing <= height &&
        y > 60 &&
        y < h - 32 &&
        w > 430
      ) {
        ctx.fillText(String(Math.round(i * spacing)), 8, y + 3);
      }
    }
    ctx.stroke();
  }
  ctx.strokeStyle = "#5b8eb185";
  ctx.lineWidth = 1;
  ctx.strokeRect(x1, y1, width * k, height * k);
  ctx.fillStyle = "#89b1ca";
  ctx.fillText("µm", 8, h - 11);
  if (c4.length) {
    const r = Math.max(1.4, k * 20);
    ctx.strokeStyle = "#88a6c548";
    ctx.lineWidth = Math.max(0.85, Math.min(1.8, k));
    ctx.beginPath();
    for (const pad of c4) {
      const [x, y] = screen(pad, c);
      if (x + r < 0 || x - r > w || y + r < 0 || y - r > h) continue;
      ctx.moveTo(x + r, y);
      ctx.arc(x, y, r, 0, Math.PI * 2);
    }
    ctx.stroke();
  }
  if (micro.length) {
    ctx.fillStyle = LAYER_COLORS.m4;
    ctx.globalAlpha = scaleAlpha;
    ctx.beginPath();
    const r = Math.max(1.52, k * 12);
    for (const pad of micro) {
      const [x, y] = screen(pad, c);
      ctx.moveTo(x + r, y);
      ctx.arc(x, y, r, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

export function drawMark(
  ctx: CanvasRenderingContext2D,
  c: Camera,
  mark: BoardMark,
  brushRadius: number,
) {
  const points = mark.points.map((p) => screen(p, c));
  if (!points.length || mark.kind === "net") return;
  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.fillStyle = "#fcd65b20";
  ctx.strokeStyle = "#ffdd78";
  if (mark.kind === "box" && points.length >= 2) {
    const [[x0, y0], [x1, y1]] = points;
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.fillStyle = "#fff1bb";
    for (const x of [x0, x1])
      for (const y of [y0, y1]) ctx.fillRect(x - 2, y - 2, 4, 4);
  } else if (mark.kind === "brush") {
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (const [x, y] of points.slice(1)) ctx.lineTo(x, y);
    if (isClosed(mark.points)) ctx.fill("evenodd");
    ctx.lineWidth = 2 * c.scale * brushRadius;
    ctx.strokeStyle = "#ffce524a";
    ctx.stroke();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffe18a";
    ctx.stroke();
  }
  ctx.restore();
}
