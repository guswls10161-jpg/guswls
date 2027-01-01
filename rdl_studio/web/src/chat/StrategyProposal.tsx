import { ChevronRight, GitCompareArrows } from "lucide-react";
import { apiPath } from "../data/client";
import { choiceLabel, isRecovery } from "../data/results";
import { Button } from "../shared/Button";
import { type ReadyWorkspace } from "../workspace/useWorkspace";

export function StrategyProposal({
  view,
}: {
  view: Pick<
    ReadyWorkspace,
    | "system"
    | "project"
    | "id"
    | "setConsentId"
    | "working"
    | "submit"
    | "selectWires"
    | "openDialog"
    | "learn"
    | "pendingTurn"
    | "selectionChanged"
    | "isAlternate"
  >;
}) {
  const {
    system,
    project,
    id,
    setConsentId,
    working,
    submit,
    selectWires,
    openDialog,
    learn,
    pendingTurn,
    selectionChanged,
    isAlternate,
  } = view;
  const proposal = project.proposal;
  if (!proposal || working) return null;
  if (!isRecovery(proposal)) {
    return (
      <div className="proposal">
        <b>이전 방식으로 받은 제안입니다.</b>
        <p>현재 배선에서 다시 검토하려면 전선이나 구역을 선택하고 같은 의견을 보내 주세요.</p>
      </div>
    );
  }
  const message = proposal.report?.message;
  const alreadyShown = message && project.turns.some(
    (turn) => turn.replyTo === proposal.id && turn.text.includes(message),
  );
  return (
        <div className="proposal">
          <b>검산 전 복구 제안</b>
          {message && !alreadyShown && <p>{message}</p>}
          <div className="options">
            <span>
              사용자 제안 <b>{system.modes[proposal.expert] || proposal.expert}</b>
            </span>
            <span>
              {choiceLabel(proposal, 2)} <b>{system.modes[proposal.ai] || proposal.ai}</b>
            </span>
          </div>
          <button
            className="inspect"
            onClick={() => {
              selectWires(
                proposal.focus,
                pendingTurn?.mark,
              );
              if (proposal.focus.length) openDialog("전선 목록");
            }}
          >
            대상{" "}
            {proposal.focus.length
              ? proposal.focus.length + "개 전선"
              : proposal.region
                ? "표시 구역"
                : "전체 기판"}{" "}
            {proposal.region && proposal.focus.length > 0 ? "· 영역 지정" : ""}
            <ChevronRight size={14} />
          </button>
          {system.advisor.repair_learning === false || system.advisor.continual?.available === false ? (
            <small>현재 복구 사례 학습은 중지되어 있습니다. 배선 비교와 검산은 계속할 수 있습니다.</small>
          ) : (
          <label className="consent">
            <input
              type="checkbox"
              checked={learn}
              onChange={(e) =>
                setConsentId(e.target.checked ? proposal.id : "")
              }
            />{" "}
            <span>
              <b>검증된 개선 사례의 공동 학습에 동의합니다 (선택)</b>
              <small>
                이번 비교에서 기존 배선보다 개선된 경우에만 복구 사례를 한 번 반영합니다.
                대화와 첨부 원본은 제외합니다.
              </small>
            </span>
          </label>
          )}
          {selectionChanged && (
            <button
              className="restore"
              onClick={() =>
                selectWires(proposal.focus, pendingTurn?.mark)
              }
            >
              표시가 바뀌었습니다. 기존 제안의 범위로 복원
            </button>
          )}
          <Button
            disabled={working || selectionChanged || isAlternate}
            onClick={() => {
              selectWires([]);
              void submit(
                apiPath(id) +
                  "/compare/" +
                  proposal.id +
                  "?learn=" +
                  learn,
              );
            }}
          >
            <GitCompareArrows size={17} />
            현재 배선과 비교·검산
          </Button>
        </div>
  );
}
