import { Activity } from "lucide-react";
import { dec } from "../shared/format";
import { ValidationBadge } from "./ValidationBadge";
import { type ReadyWorkspace } from "../workspace/useWorkspace";

const names = ["설계 검토", "복구 비교", "검증 기록"];
export function ResultsHeader({
  view,
}: {
  view: Pick<
    ReadyWorkspace,
    | "project"
    | "version"
    | "tab"
    | "setTab"
    | "openDialog"
    | "result"
    | "proof"
    | "currentTag"
  >;
}) {
  const {
    project,
    version,
    tab,
    setTab,
    openDialog,
    result,
    proof,
    currentTag,
  } = view;
  return (
    <div className="resultTop">
      <div className="rowTitle">
        <h2>
          <Activity size={20} />
          {version === "best" && proof ? "배선 결과" : currentTag}
        </h2>
        <ValidationBadge
          v={result.valid}
          proof={proof ? () => openDialog("최적성 검증") : undefined}
        />
      </div>
      <div className="numbers">
        <div>
          <label>목적함수</label>
          <strong>{dec(result.valid ? result.objective : null, 2)}</strong>
        </div>
        <div>
          <label>연결 전선</label>
          <strong>
            {dec(project.meta.nets.length - result.missing.length)}
            <small> / {dec(project.meta.nets.length)}</small>
          </strong>
        </div>
        <div>
          <label>총 꺾임</label>
          <strong>
            {dec(result.bends)}
            <small> 회</small>
          </strong>
        </div>
      </div>
      <div className="segments tabs">
        {names.map((v, i) => (
          <button key={v} onClick={() => setTab(i)} aria-pressed={tab === i}>
            {v}
            {i === 1 && project.experiments.length > 0 && (
              <em>{project.experiments.length}</em>
            )}
          </button>
        ))}
      </div>
    </div>
  );
}
