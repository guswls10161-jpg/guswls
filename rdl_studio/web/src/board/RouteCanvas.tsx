"use client";
import type { KeyboardEvent, PointerEvent } from "react";
import styles from "./RouteCanvas.module.css";
import { useState, useEffect, useRef, useMemo, memo } from "react";
import {
  Plus,
  SquareDashed,
  Eraser,
  Focus,
  Hand,
  Minus,
  Pencil,
  Scan,
} from "lucide-react";
import {
  type BoardMark,
  type BoardProps,
  LAYER_COLORS,
  ALL,
  NO_PADS,
  NO_MICRO,
  NO_MISSING,
  BRUSH,
  type Point,
  type Size,
  type Camera,
  type Hit,
  type Tool,
  type Drag,
  type GPU,
} from "./types";
import {
  clamp,
  dist,
  midpoint,
  at,
  screen,
  eventPoint,
  bounds,
  frame,
  rescale,
  geometry,
  nearest,
  penMark,
  marked,
} from "./geometry";
import {
  artwork,
  plotGPU,
  plotCanvas,
  canvasContext,
  grid,
  drawMark,
} from "./renderLayers";

const modes = [
  {
    tool: "pan",
    label: "이동",
    icon: Hand,
    help: "드래그로 이동하고 전선을 클릭해 선택합니다",
  },
  {
    tool: "box",
    label: "영역",
    icon: SquareDashed,
    help: "사각형과 겹치는 전선을 선택합니다",
  },
  {
    tool: "brush",
    label: "펜",
    icon: Pencil,
    help: "그린 선이 지나는 전선을 선택합니다. 고리를 닫으면 내부도 선택합니다",
  },
] as const;

function RouteCanvas({
  routes,
  width,
  height,
  layers = ALL,
  selected,
  onSelect,
  mark: replay,
  c4 = NO_PADS,
  micro = NO_MICRO,
  missing = NO_MISSING,
  className = "",
}: BoardProps) {
  const host = useRef<HTMLDivElement>(null);
  const paper = useRef<HTMLCanvasElement>(null);
  const webgl = useRef<HTMLDivElement>(null);
  const ink = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState<Size>({ w: 640, h: 450, dpr: 1 });
  const [gpu, setGpu] = useState<GPU | null>(null);
  const [tool, setTool] = useState<Tool>("pan");
  const [saved, setSaved] = useState<{
    mark: BoardMark;
    radius: number;
  } | null>(null);
  const [draft, setDraft] = useState<BoardMark | null>(null);
  const annotation =
    replay === undefined ? (selected.length ? saved?.mark : null) : replay;
  const [pointer, setPointer] = useState<{ p: Point; hit: Hit | null } | null>(
    null,
  );
  const [panning, setPanning] = useState(false);
  const [emptyMark, setEmptyMark] = useState(0);
  const [view, setView] = useState<Camera | null>(null);
  const drag = useRef<Drag | null>(null);
  const touches = useRef(new Map<number, Point>());
  const wholeBounds = useMemo(
    () => ({ left: 0, right: width, bottom: 0, top: height }),
    [width, height],
  );
  const mask = ALL.reduce(
    (n, l, i) => n + (layers.includes(l) ? 1 << i : 0),
    0,
  );
  const visible = useMemo(
    () => ALL.filter((_, i) => (mask & (1 << i)) !== 0),
    [mask],
  );
  const data = useMemo(
    () => geometry(routes, visible, micro, missing),
    [routes, visible, micro, missing],
  );
  const selection = useMemo(() => new Set(selected), [selected]);
  const pads = useMemo(() => Object.values(micro), [micro]);
  const activity = useMemo(() => {
    const points = [...pads];
    for (const r of routes) for (const l of ALL) points.push(...(r[l] || []));
    return bounds(points, wholeBounds);
  }, [pads, routes, wholeBounds]);
  const fit = useMemo(() => frame(activity, size), [activity, size]);
  const whole = useMemo(() => frame(wholeBounds, size), [wholeBounds, size]);
  const camera = view || fit;
  // Avoid retessellating thousands of paths for every pixel of a zoom gesture.
  const level = 2 ** (Math.round(Math.log2(camera.scale) * 4) / 4);
  const batches = useMemo(
    () => artwork(data.rows, selection, level),
    [data.rows, selection, level],
  );

  useEffect(() => {
    const el = host.current!;
    function measure() {
      const w = el.clientWidth,
        h = el.clientHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (w > 0 && h > 0)
        setSize((old) =>
          old.w === w && old.h === h && old.dpr === dpr ? old : { w, h, dpr },
        );
    }
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);
  useEffect(() => {
    setView(null);
    setSaved(null);
    setPointer(null);
    setDraft(null);
    drag.current = null;
  }, [width, height]);
  useEffect(() => {
    if (!selected.length) setSaved(null);
  }, [selected.length]);
  useEffect(() => {
    setPointer(null);
  }, [visible, routes]);
  useEffect(() => {
    if (!emptyMark) return;
    const timer = setTimeout(() => setEmptyMark(0), 2100);
    return () => clearTimeout(timer);
  }, [emptyMark]);

  // First paint is Canvas2D; a browser without WebGL keeps exactly the same
  // geometry, interaction and hit tests. No continuous animation or polling.
  useEffect(() => {
    let live = true,
      dispose: (() => void) | undefined;
    const mount = webgl.current!;
    if (!window.WebGL2RenderingContext && !window.WebGLRenderingContext) return;
    void (async () => {
      try {
        const { Application, Graphics } = await import("pixi.js");
        if (!live) return;
        const app = new Application();
        await app.init({
          preference: "webgl",
          width: 1,
          height: 1,
          antialias: true,
          backgroundAlpha: 0,
          autoStart: false,
          autoDensity: true,
          eventMode: "none",
          powerPreference: "low-power",
        });
        const lost = () => {
          if (live) setGpu(null);
          app.canvas.style.visibility = "hidden";
        };
        dispose = () => {
          app.canvas.removeEventListener("webglcontextlost", lost);
          app.destroy(true, { children: true });
        };
        if (!live) {
          dispose();
          return;
        }
        const lines = new Graphics();
        app.stage.addChild(lines);
        app.canvas.addEventListener("webglcontextlost", lost);
        mount.appendChild(app.canvas);
        setGpu({ app, lines });
      } catch {
        if (live) setGpu(null);
      }
    })();
    return () => {
      live = false;
      dispose?.();
    };
  }, []);
  useEffect(() => {
    if (!gpu) return;
    try {
      plotGPU(gpu.lines, batches, level);
    } catch {
      gpu.app.canvas.style.visibility = "hidden";
      setGpu(null);
    }
  }, [gpu, batches, level]);
  useEffect(() => {
    const ctx = canvasContext(paper.current!, size);
    grid(
      ctx,
      size,
      camera,
      width,
      height,
      visible.includes("m1") ? c4 : NO_PADS,
      visible.includes("m4") ? pads : NO_PADS,
      selection.size ? 0.25 : 0.78,
    );
    if (gpu) {
      const { app } = gpu;
      try {
        if (
          app.screen.width !== size.w ||
          app.screen.height !== size.h ||
          app.renderer.resolution !== size.dpr
        ) {
          app.renderer.resize(size.w, size.h, size.dpr);
        }
        app.stage.position.set(camera.x, camera.y);
        app.stage.scale.set(camera.scale, -camera.scale);
        app.render();
        return;
      } catch {
        app.canvas.style.visibility = "hidden";
        setGpu(null);
      }
    }
    plotCanvas(ctx, camera, batches);
  }, [size, camera, width, height, visible, c4, pads, selection, gpu, batches]);
  useEffect(() => {
    const ctx = canvasContext(ink.current!, size);
    if (pointer?.hit) {
      const rows = data.rows.filter((r) => r.name === pointer.hit?.name);
      plotCanvas(ctx, camera, [
        {
          paths: rows.map((r) => r.path),
          color: "#f5fbff",
          weight: Math.max(4, 3.3 / camera.scale),
          alpha: 0.95,
        },
      ]);
    }
    if (visible.includes("m4")) {
      for (const name of missing) {
        if (!micro[name]) continue;
        const [x, y] = screen(micro[name], camera);
        ctx.beginPath();
        ctx.arc(x, y, Math.max(6, camera.scale * 15), 0, Math.PI * 2);
        ctx.strokeStyle = selection.has(name) ? "#fff" : "#ff687e";
        ctx.fillStyle = "#ee3f5666";
        ctx.lineWidth = 2;
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fff";
        ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
      }
    }
    // A live gesture temporarily replaces the replay. A restored box may have
    // no matching nets (e.g. a user highlighted an empty routing corridor).
    const active = draft || annotation;
    if (active)
      drawMark(
        ctx,
        camera,
        active,
        saved?.mark === active ? saved.radius : BRUSH / camera.scale,
      );
  }, [
    size,
    camera,
    pointer,
    data,
    visible,
    missing,
    micro,
    selection,
    draft,
    saved,
    annotation,
  ]);

  function zoom(factor: number) {
    setPointer(null);
    setView((prev) =>
      rescale(prev || fit, [size.w / 2, size.h / 2], factor, fit, whole),
    );
  }
  useEffect(() => {
    const target = ink.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      if (drag.current || touches.current.size) return;
      const point = eventPoint(e, target);
      const amount =
        e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? size.h : 1);
      setPointer(null);
      setView((prev) =>
        rescale(
          prev || fit,
          point,
          Math.exp(clamp(-0.002 * amount, -0.65, 0.65)),
          fit,
          whole,
        ),
      );
    };
    target.addEventListener("wheel", wheel, { passive: false });
    return () => target.removeEventListener("wheel", wheel);
  }, [fit, whole, size]);
  function clear() {
    setSaved(null);
    setPointer(null);
    onSelect([]);
  }
  function focusSelection() {
    const points: Point[] = [];
    for (const r of data.rows)
      if (selection.has(r.name)) points.push(...r.path);
    for (const name of selection) if (micro[name]) points.push(micro[name]);
    if (!points.length) return;
    setView(frame(bounds(points, activity), size));
  }
  function cancel() {
    touches.current.clear();
    drag.current = null;
    setDraft(null);
    setPanning(false);
    setPointer(null);
  }
  function down(e: PointerEvent<HTMLCanvasElement>) {
    if (e.button !== 0 && e.button !== 1) return;
    const el = e.currentTarget;
    el.focus({ preventScroll: true });
    el.setPointerCapture(e.pointerId);
    const p = eventPoint(e, el);
    setEmptyMark(0);
    setPointer(null);
    if (e.pointerType === "touch") {
      touches.current.set(e.pointerId, p);
      if (touches.current.size > 1) {
        drag.current = null;
        setPanning(false);
        setDraft(null);
        return;
      }
    }
    const active = e.button === 1 || e.altKey || !mask ? "pan" : tool;
    drag.current = {
      id: e.pointerId,
      tool: active,
      start: p,
      initial: camera,
      points: [at(p, camera)],
      moved: false,
    };
    setPanning(active === "pan");
  }
  function move(e: PointerEvent<HTMLCanvasElement>) {
    const p = eventPoint(e, e.currentTarget);
    const fingers = touches.current;
    if (e.pointerType === "touch") {
      if (!fingers.has(e.pointerId)) return;
      const previous = [...fingers.values()];
      fingers.set(e.pointerId, p);
      if (fingers.size >= 2) {
        const [a, b] = [...fingers.values()];
        const before = midpoint(previous[0], previous[1]),
          after = midpoint(a, b);
        const ratio = dist(a, b) / Math.max(1, dist(previous[0], previous[1]));
        setView((prev) => {
          const z = rescale(prev || fit, before, ratio, fit, whole);
          return {
            ...z,
            x: z.x + after[0] - before[0],
            y: z.y + after[1] - before[1],
          };
        });
        return;
      }
    }
    const d = drag.current;
    if (!d) {
      if (e.pointerType !== "touch" && !e.buttons)
        setPointer({
          p,
          hit: nearest(at(p, camera), data.segments, 6 / camera.scale),
        });
      return;
    }
    if (e.pointerId !== d.id) return;
    if (!d.moved && dist(d.start, p) < 3) return;
    d.moved = true;
    if (d.tool === "pan") {
      setView({
        ...d.initial,
        x: d.initial.x + p[0] - d.start[0],
        y: d.initial.y + p[1] - d.start[1],
      });
    } else {
      const q = at(p, d.initial);
      if (d.tool === "box") d.points[1] = q;
      else if (dist(q, d.points[d.points.length - 1]) * d.initial.scale >= 2) {
        // Long touch strokes must stay inside the service's 6,000-point limit.
        if (d.points.length >= 5998)
          d.points = d.points.filter((_, i) => !(i % 2));
        d.points.push(q);
      }
      setDraft(
        d.tool === "box"
          ? { kind: "box", points: [...d.points], layers: visible }
          : penMark(d.points, d.initial.scale, visible),
      );
    }
  }
  function up(e: PointerEvent<HTMLCanvasElement>) {
    touches.current.delete(e.pointerId);
    const d = drag.current;
    if (!d || e.pointerId !== d.id) return;
    drag.current = null;
    setPanning(false);
    setDraft(null);
    const p = eventPoint(e, e.currentTarget);
    const q = at(p, d.initial);
    const radius = BRUSH / d.initial.scale;
    let mark: BoardMark;
    const names = new Set<string>(e.shiftKey ? selection : []);
    if (d.moved || dist(p, d.start) > 3) {
      if (d.tool === "pan") return;
      mark =
        d.tool === "box"
          ? { kind: "box", points: [d.points[0], q], layers: visible }
          : penMark([...d.points, q], d.initial.scale, visible);
      for (const name of marked(mark, data.segments, radius)) names.add(name);
      if (!names.size) setEmptyMark((n) => n + 1);
    } else {
      const hit = nearest(
        q,
        data.segments,
        (e.pointerType === "touch" ? 12 : 6) / camera.scale,
      );
      mark = { kind: "net", points: [q], layers: visible };
      if (hit) {
        if (names.has(hit.name)) names.delete(hit.name);
        else names.add(hit.name);
      }
    }
    if (!names.size) {
      clear();
      return;
    }
    setSaved({ mark, radius });
    onSelect([...names], mark);
  }
  function key(e: KeyboardEvent<HTMLCanvasElement>) {
    const delta: Record<string, Point> = {
      ArrowLeft: [32, 0],
      ArrowRight: [-32, 0],
      ArrowUp: [0, 32],
      ArrowDown: [0, -32],
    };
    if (e.key === "Escape") {
      if (drag.current) cancel();
      else clear();
    } else if (e.key === "+" || e.key === "=") zoom(1.35);
    else if (e.key === "-") zoom(1 / 1.35);
    else if (e.key === "Home") setView(null);
    else if (delta[e.key])
      setView({
        ...camera,
        x: camera.x + delta[e.key][0],
        y: camera.y + delta[e.key][1],
      });
    else return;
    e.preventDefault();
  }
  const hit = pointer?.hit;
  const pos = pointer ? at(pointer.p, camera) : null;
  const hoverPosition = pointer
    ? {
        left: clamp(
          pointer.p[0] + (pointer.p[0] > size.w - 165 ? -160 : 14),
          6,
          Math.max(size.w - 153, 6),
        ),
        top: clamp(
          pointer.p[1] + (pointer.p[1] > size.h - 95 ? -78 : 15),
          6,
          size.h - 70,
        ),
      }
    : {};
  return (
    <div
      className={styles.board + " " + className}
      ref={host}
      data-renderer={gpu ? "pixi" : "canvas"}
    >
      <canvas className={styles.plane} ref={paper} aria-hidden="true" />
      <div ref={webgl} className={styles.plane} aria-hidden="true" />
      <canvas
        ref={ink}
        tabIndex={0}
        role="application"
        aria-label="배선도. 휠로 확대하고 전선을 클릭하거나 영역을 표시하세요. Shift를 누르면 추가 선택, Esc로 해제합니다."
        className={styles.ink}
        style={{
          cursor: panning
            ? "grabbing"
            : tool !== "pan" && mask
              ? "crosshair"
              : hit
                ? "pointer"
                : "grab",
        }}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={cancel}
        onPointerLeave={() => setPointer(null)}
        onKeyDown={key}
        onDoubleClick={() => setView(null)}
      />

      <div className={styles.top}>
        <div className={styles.tools} role="group" aria-label="배선 표시 도구">
          {modes.map(({ tool: t, label, icon: Icon, help }) => (
            <button
              key={t}
              type="button"
              aria-pressed={t === tool}
              aria-label={label}
              title={help + " · Shift로 추가 선택"}
              disabled={t !== "pan" && !mask}
              onClick={() => {
                setTool(t);
                setPointer(null);
              }}
            >
              <Icon size={16} />
              <span>{label}</span>
            </button>
          ))}
          <i />
          <button
            type="button"
            aria-label="선택 해제"
            title="표시와 선택 해제 (Esc)"
            disabled={!selected.length && !annotation}
            onClick={clear}
          >
            <Eraser size={16} />
          </button>
        </div>
        <div
          className={styles.tools}
          role="group"
          aria-label="배선도 확대 및 축소"
        >
          <button
            type="button"
            aria-label="축소"
            title="축소"
            onClick={() => zoom(1 / 1.32)}
          >
            <Minus size={15} />
          </button>
          <button
            type="button"
            aria-label="배선에 맞춤"
            title="배선에 맞춤 (Home)"
            className={styles.percent}
            onClick={() => setView(null)}
          >
            {Math.round((camera.scale / fit.scale) * 100)}%
          </button>
          <button
            type="button"
            aria-label="확대"
            title="확대"
            onClick={() => zoom(1.32)}
          >
            <Plus size={15} />
          </button>
          <i />
          <button
            type="button"
            aria-label="전체 기판 보기"
            title="전체 기판 보기"
            onClick={() => setView(whole)}
          >
            <Scan size={16} />
          </button>
        </div>
      </div>
      {!mask && <div className={styles.empty}>표시할 레이어를 선택하세요</div>}
      {!!mask && !!emptyMark && (
        <div role="status" className={styles.empty}>
          표시한 곳에 전선이 없어요
        </div>
      )}
      {selected.length > 0 && mask !== 0 && (
        <button
          type="button"
          className={styles.focus}
          title="선택한 전선에 맞춤"
          onClick={focusSelection}
        >
          <Focus size={15} />
          {selected.length}개 선택
        </button>
      )}
      {pos &&
        pos[0] >= 0 &&
        pos[1] >= 0 &&
        pos[0] <= width &&
        pos[1] <= height && (
          <div className={styles.coords}>
            X {Math.round(pos[0])}　Y {Math.round(pos[1])} µm
          </div>
        )}
      {hit && (
        <div className={styles.tip} style={hoverPosition}>
          <strong>{hit.name}</strong>
          <div>
            <b style={{ background: LAYER_COLORS[hit.layer] }} />
            {hit.layer.toUpperCase()} ·{" "}
            {missing.includes(hit.name)
              ? "미연결"
              : data.lengths.has(hit.name)
                ? data.lengths.get(hit.name)!.toFixed(1) + " µm"
                : "마이크로 범프"}
          </div>
        </div>
      )}
    </div>
  );
}

// Typing a message does not require recomputing or repainting wire geometry.
export default memo(RouteCanvas);
