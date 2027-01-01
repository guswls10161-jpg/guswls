import { type BoardMark } from "../board/types";

export type Proof = {
  verified: boolean;
  board: string;
  lower_bound: number;
  objective: number;
  gap: number;
  score?: number | null;
  archived?: boolean;
  search_seconds?: number;
  source: string;
  input_sha: string;
  route_sha: string;
  proof_lp?: number;
  children?: number;
  unresolved?: number;
};
export type RecoveryReport = {
  message?: string;
  reason?: string;
  source?: string;
  action?: string;
  qwen?: boolean;
  learned?: boolean;
  verified?: boolean;
};
export type VerificationStep = {
  label: string;
  status: string;
  reason?: string;
  valid?: boolean;
  objective?: number | null;
  missing?: number;
  calls?: number;
  seconds?: number;
};
type Pipeline = {
  pipeline?: string;
  report?: RecoveryReport | null;
};
export type Result = {
  proof?: Proof | null;
  mode: string;
  valid: boolean;
  objective: number | null;
  length: number;
  bends: number;
  missing: string[];
  seconds: number;
  calls: number;
  checks: string[];
  m1_fraction?: number;
};
export type Brief = {
  id: string;
  kind: string;
  input: string;
  name: string;
  time: number;
  count: number;
  n: number;
  valid: boolean;
  status: string;
};
export type Status = {
  cases: Brief[];
  db: string;
  advisor: {
    model: string;
    error: string | null;
    revision: number;
    qwen: string;
    repair_learning?: boolean;
    continual?: { samples?: number; revision?: number; events?: number; available?: boolean };
  };
  modes: Record<string, string>;
  samples: string[];
};
export type Log = { at: number; title: string; [key: string]: unknown };
export type Plan = Pipeline & {
  id: string;
  expert: string;
  ai: string;
  model: string;
  revision: number;
  focus: string[];
  scores?: Record<string, number>;
  region: number[] | null;
};
export type Experiment = Pipeline & {
  id: string;
  region: number[] | null;
  results: Result[];
  seed: number;
  focus: string[];
  mark?: BoardMark;
  before: Result;
  at: number;
  adopted: boolean;
  winner: number;
  model: string;
  policy_revision: number;
  learning: {
    consent?: boolean;
    deep?: { stored?: boolean; eligible?: boolean; reason: string };
    reason: string;
    revision: number;
    updated: boolean;
    delta?: Record<string, number>;
    replay?: number;
    pairs?: number;
  };
};
export type Post = {
  role: string;
  id: string;
  text: string;
  model?: string;
  at: number;
  focus?: string[];
  mark?: BoardMark;
  replyTo?: string;
  experiment?: string;
  attachments?: {
    file: string;
    kind: string;
    note: string;
    name: string;
    focus?: string[];
  }[];
};
export type Project = Brief & {
  stage: string;
  precision?: Pipeline & {
    status: string;
    steps?: VerificationStep[];
    summary?: string;
    elapsed_s?: number;
    strategy?: string;
    qwen?: boolean;
    primary_cost?: number | null;
    math_cost?: number | null;
    selected?: string;
    failures?: string[];
    proof_s?: number;
    replay_s?: number;
  };
  best: Result | null;
  reference: Result | null;
  proposal?: Plan;
  events: Log[];
  turns: Post[];
  experiments: Experiment[];
  meta: {
    width: number;
    height: number;
    nets: { netname: string; x: number; y: number }[];
    c4: number[][];
    groups: Record<string, number>;
    rho: { M1: number };
    sigma: Record<string, number>;
  };
  initial_search?: {
    trials: {
      mode: string;
      valid: boolean;
      objective: number | null;
      missing: number;
    }[];
    calls: number;
    elapsed_s: number;
    selected: string;
  };
  diagnosis?: RecoveryReport & {
    counts?: { competing_nets: number; max_neighbors_152: number };
    ranking?: string[];
  };
};
