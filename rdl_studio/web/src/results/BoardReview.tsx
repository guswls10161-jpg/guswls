import {
  ArrowUpRight,
  ChevronRight,
  ClipboardCheck,
  ScanLine,
} from "lucide-react";
import { dec } from "../shared/format";
import { isRecovery } from "../data/results";
import { type ReadyWorkspace } from "../workspace/useWorkspace";

export function BoardReview({
  view,
}: {
  view: Pick<
    ReadyWorkspace,
    | "system"
    | "project"
    | "selectWires"
    | "openDialog"
    | "ordered"
    | "result"
    | "proof"
    | "setTab"
    | "casual"
    | "isAlternate"
  >;
}) {
  const {
    system,
    project,
    selectWires,
    openDialog,
    ordered,
    result,
    proof,
    setTab,
    casual,
    isAlternate,
  } = view;
  const run = !isAlternate ? project.precision : undefined;
  const updated = project.experiments.some((item) => item.adopted);
  const legacyRank = project.diagnosis?.ranking?.[0];
  const trace = !!run?.steps?.length && (
    <button className="textlink traceLink" onClick={() => setTab(2)}>
      {updated ? "초기 검증 과정 보기" : "검증 과정 보기"} <ChevronRight size={14} />
    </button>
  );
  return (
    <>
      {(!casual || isAlternate) &&
        (proof ? (
          <div className="intro proofReview">
            <h3>
              <ClipboardCheck size={18} />
              {proof.archived === false ? "원본에서 최적해 계산 완료" : "보관된 최적해 검산 기록"}
              <button onClick={() => openDialog("최적성 검증")}>
                검증 근거 <ChevronRight size={14} />
              </button>
            </h3>
            <p>
              전선 {dec(project.meta.nets.length)}개가 설계 규칙을 충족하고,
              배선 비용이 이 기판에서 가능한{" "}
              <b>최솟값 {dec(proof.lower_bound, 2)}</b>와 같습니다.
            </p>
            {proof.archived === false ? (
              <p>
                {run?.elapsed_s != null &&
                  `단자 배정부터 검산까지 ${dec(run.elapsed_s, 1)}초가 걸렸습니다. `}
                {run?.summary || "도면에 의견을 표시하거나 좌표 CSV를 첨부해 새 조건으로 비교해 보세요."}
              </p>
            ) : (
              <p>원본부터 다시 계산하려면 ‘공개 문제’에서 같은 기판을 선택하세요.</p>
            )}
            {trace}
          </div>
        ) : (
          <div className="intro">
            <h3>
              <ClipboardCheck size={18} />배선 검토 요약
            </h3>
            {run?.status === "imported" && !run.summary && (
              <p>첨부한 배선 경로를 검산했습니다. 원본부터 풀려면 CSV 두 개와 YAML만 올리세요.</p>
            )}
            {!updated && run?.summary && <p>{run.summary}</p>}
            {!isAlternate && updated && <p>복구 비교에서 채택한 배선입니다.</p>}
            {!isRecovery(run) && run?.status === "failed" && (
              <p>정밀 계산 또는 증명 검증에 실패해 기본 탐색 결과를 표시합니다.</p>
            )}
            {!isRecovery(run) && run?.status === "unsupported" && (
              <p>이 기판은 정밀 탐색의 적용 범위를 벗어나 기본 탐색으로 계산했습니다.</p>
            )}
            {result.valid ? (
              <p>
                총 길이 <b>{dec(result.length, 2)} µm</b>로 전선{" "}
                {dec(project.meta.nets.length)}개를 모두 연결했습니다. 설계
                규칙을 통과했으며 최적성은 아직 확인되지 않았습니다.
              </p>
            ) : (
              <p>
                {result.missing.length
                  ? <>미연결 전선 <b>{result.missing.length}개</b>가 남았습니다. </>
                  : "모든 전선이 연결됐지만 설계 규칙 검산을 통과하지 못했습니다. "}
                유효한 배선을 확보하기 전에는 목적함수를 비교하지 않습니다.
              </p>
            )}
            {trace}
            {!isRecovery(run) && project.initial_search && !isAlternate && (
              <p>
                이전 탐색 기록 · {project.initial_search.trials.length}개 전략 중{" "}
                <b>{system.modes[project.initial_search.selected] || project.initial_search.selected}</b> 채택
              </p>
            )}
            {legacyRank && !isRecovery(run) && !project.initial_search && !isAlternate && (
              <p>
                이전 추천 기록 · <b>{system.modes[legacyRank] || legacyRank}</b>
              </p>
            )}
          </div>
        ))}
      {!project.turns.length && (
        <div className="hotspot">
          <div>
            <div>
              <ScanLine size={18} />
              <b>
                {result.missing.length ? "연결이 필요한 전선" : "가장 긴 전선"}
              </b>
            </div>
            <button
              onClick={() =>
                selectWires(
                  result.missing.length
                    ? result.missing
                    : ordered.slice(0, 1).map((r) => r.name),
                )
              }
            >
              도면에서 보기 <ArrowUpRight size={15} />
            </button>
          </div>
          {result.missing.length ? (
            <p>{result.missing.slice(0, 6).join(", ")}</p>
          ) : (
            ordered[0] && (
              <p>
                <strong>{ordered[0].name}</strong>　{dec(ordered[0].length, 2)}{" "}
                µm
              </p>
            )
          )}
        </div>
      )}
    </>
  );
}
