import { type Application, type Graphics } from "pixi.js";

export type Layer = "m1" | "m2" | "m3" | "m4";
export type Route = { netname: string } & Record<Layer, number[][]>;
export type BoardMark = {
  kind: "box" | "brush" | "net";
  points: number[][];
  layers: Layer[];
};
export type BoardProps = {
  routes: Route[];
  width: number;
  height: number;
  layers?: Layer[];
  selected: string[];
  /** Omit for local drawing state. Pass a mark to replay it, or null to hide it. */
  mark?: BoardMark | null;
  onSelect: (names: string[], mark?: BoardMark) => void;
  c4?: number[][];
  micro?: Record<string, number[]>;
  missing?: string[];
  className?: string;
};

export const LAYER_COLORS = {
  m1: "#ffb655",
  m2: "#4cd9ed",
  m3: "#a78bfa",
  m4: "#63e89d",
};
export const ALL: Layer[] = ["m1", "m2", "m3", "m4"];
export const NO_PADS: number[][] = [];
export const NO_MICRO: Record<string, number[]> = {};
export const NO_MISSING: string[] = [];
export const INK = "#0c1a2d";
export const BRUSH = 5;
export type Point = number[];
export type Bounds = {
  left: number;
  right: number;
  bottom: number;
  top: number;
};
export type Size = { w: number; h: number; dpr: number };
// Wire geometry and saved annotations always use the original, y-up µm coordinates.
export type Camera = { x: number; y: number; scale: number };
export type Segment = {
  a: Point;
  b: Point;
  name: string;
  layer: Layer;
  r1: number;
  r2: number;
};
export type Hit = { name: string; layer: Layer };
export type Tool = "pan" | "box" | "brush";
export type Drag = {
  id: number;
  tool: Tool;
  start: Point;
  initial: Camera;
  points: Point[];
  moved: boolean;
};
export type GPU = { app: Application; lines: Graphics };
export type Row = { name: string; layer: Layer; path: Point[] };
export type Batch = {
  paths?: Point[][];
  pads?: Point[];
  radius?: number;
  weight?: number;
  color: string;
  alpha: number;
};
