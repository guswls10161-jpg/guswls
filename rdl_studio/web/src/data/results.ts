import { type Route } from "../board/types";
import { type Result, type Project, type Experiment, type Plan, type VerificationStep } from "./contracts";

export const isRecovery = (item?: { pipeline?: string } | null) =>
  item?.pipeline === "verification_recovery";
export const choiceLabel = (item: Experiment | Plan | undefined, index: number) => {
  const labels = isRecovery(item)
    ? ["실행 전 배선", "사용자 제안", item?.report?.source === "qwen" ? "Qwen 제안" : "복구 제안"]
    : ["기본 배선", "전문가 제안", "AI 대안"];
  return labels[index] ?? "비교 결과";
};
export const stepLabel = (step: VerificationStep) => {
  const translations: Record<string, string> = {
    proved: "최적성 확인", feasible: "유효 배선", valid: "통과", verified: "검증 완료",
    failed: "실패", skipped: "건너뜀", unsupported: "적용 범위 밖", needs_repair: "복구 필요",
    no_plan: "배정 없음", running: "실행 중", pending: "대기 중", incomplete: "미완성",
    optimal: "해당 단계 최적", timeout: "시간 초과", selected: "채택", success: "완료",
    imported: "입력 경로", rejected: "기각", invalid: "검산 실패", done: "완료",
  };
  return translations[step.status.toLowerCase()] || step.status;
};
export const busy = (item?: { status: string } | null) =>
  ["queued", "running"].includes(item?.status || "");
export const validatedProof = (r?: Result | null) =>
  r?.valid && r.proof?.verified && r.proof.gap === 0 &&
  (r.proof.archived !== false ||
    (r.proof.unresolved === 0 &&
      r.objective != null &&
      r.objective === r.proof.objective &&
      r.objective === r.proof.lower_bound))
    ? r.proof
    : null;
export const resultName = (r?: Result | null) =>
  validatedProof(r)
    ? "검증된 최적해"
    : r?.valid
      ? "현재 최선해"
      : r?.missing?.length === 0 ? "검산 보류" : "미완성 배선";
export const findExperiment = (c: Project, ver: string) =>
  c.experiments.find((e) => e.id === ver.slice(0, ver.lastIndexOf("-")));
export const findResult = (c: Project, ver: string) =>
  ver === "reference"
    ? c.reference
    : ver === "best"
      ? c.best
      : findExperiment(c, ver)?.results[
          Number(ver.slice(ver.lastIndexOf("-") + 1))
        ];
export const total = (r: Route) =>
  [r.m1, r.m2, r.m3, r.m4].reduce(
    (s, l) =>
      s +
      l
        .slice(1)
        .reduce((a, p, i) => a + Math.hypot(p[0] - l[i][0], p[1] - l[i][1]), 0),
    0,
  );
