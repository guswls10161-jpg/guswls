import { ShieldCheck } from "lucide-react";
import { type Project, type Proof, type Result } from "../data/contracts";
import { dec, label } from "../shared/format";
import { isRecovery } from "../data/results";
import { VerificationSteps } from "./VerificationSteps";

export function ProofSummary({
  proof,
  result,
  project,
}: {
  proof: Proof;
  result: Result;
  project: Project | null;
}) {
  const run = proof.archived === false ? project?.precision : null;
  return (
    <div className="prosePanel">
      <div className="info">
        <ShieldCheck size={23} />
        <div>
          <b>{project?.name || (proof.board ? label(proof.board) : "입력 기판")} · 검증된 최적해</b>
          <p>
            이 기판의 모든 규칙을 지키면서 비용을 더 낮출 수 없음을 확인한
            배선입니다.
          </p>
        </div>
      </div>
      <h3>무엇을 확인했나요?</h3>
      <p>
        {proof.archived === false
          ? "이번 실행에서 CSV와 YAML을 읽어 단자를 배정하고 배선을 계산했습니다. 두 검산기를 통과한 비용이 새로 계산한 전역 하한과 일치합니다."
          : "이전 분석에서 보관한 경로를 두 검산기로 다시 확인한 기록입니다. 그 비용이 당시 증명한 전역 하한과 일치합니다."}
      </p>
      <dl className="proofNumbers">
        <div>
          <dt>총 길이</dt>
          <dd>{dec(result.length, 4)} µm</dd>
        </div>
        <div>
          <dt>꺾임 비용</dt>
          <dd>
            25 × {result.bends} = {dec(25 * result.bends)}
          </dd>
        </div>
        <div>
          <dt>목적함수 값</dt>
          <dd>{dec(proof.objective, 4)}</dd>
        </div>
        <div>
          <dt>전역 하한</dt>
          <dd>{dec(proof.lower_bound, 4)}</dd>
        </div>
        <div>
          <dt>최적성 격차</dt>
          <dd>{dec(proof.gap)}%</dd>
        </div>
        {proof.score != null && (
          <div>
            <dt>이 문제의 자체 채점</dt>
            <dd>{dec(proof.score, 5)}점</dd>
          </div>
        )}
        {run?.elapsed_s != null && (
          <div>
            <dt>계산 및 검산 시간</dt>
            <dd>{dec(run.elapsed_s, 2)}초</dd>
          </div>
        )}
      </dl>
      {isRecovery(run) && <VerificationSteps run={run || undefined} />}
      {!isRecovery(run) && run?.strategy && (
        <>
          <h3>이전 방식의 배선 선택 기록</h3>
          <p>
            {run.qwen ? "Qwen과 GraphSAGE가" : "GraphSAGE가"} ‘{run.strategy}’ 전략을 골랐습니다.{" "}
            {run.primary_cost == null
              ? "해당 전략에서 유효한 배선을 얻지 못해 수리최적화 경로를 사용했습니다."
              : run.selected === "primary"
                ? "두 배선의 비용이 같아 이 전략으로 구한 경로를 유지했습니다."
                : "수리최적화로 찾은 경로의 비용이 더 낮아 그 경로를 채택했습니다."}
          </p>
          <dl className="proofNumbers">
            <div>
              <dt>AI가 고른 전략의 배선 비용</dt>
              <dd>{dec(run.primary_cost ?? null, 4)}</dd>
            </div>
            <div>
              <dt>정밀 수리최적화 비용</dt>
              <dd>{dec(run.math_cost ?? null, 4)}</dd>
            </div>
          </dl>
        </>
      )}
      <p>
        좌표나 설계 규칙을 바꾸면 다른 문제가 됩니다. 변경한 조건에서 새로 구한
        경로는 별도로 검산합니다.
      </p>
      <details className="proofMetadata">
        <summary>검증 기록과 식별값</summary>
        <p>{proof.source}</p>
        {proof.proof_lp != null && proof.unresolved != null && (
          <p>
            선형계획 풀이 {dec(proof.proof_lp)}회 · 미해결 분기{" "}
            {dec(proof.unresolved)}개
          </p>
        )}
        {run?.proof_s != null && run.replay_s != null && (
          <p>증명 {dec(run.proof_s, 2)}초 · 독립 재검산 {dec(run.replay_s, 2)}초</p>
        )}
        <b>입력</b>
        <code>{proof.input_sha}</code>
        <b>경로</b>
        <code>{proof.route_sha}</code>
      </details>
    </div>
  );
}
