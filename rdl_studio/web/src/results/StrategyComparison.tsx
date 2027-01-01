import { ArrowRight, ChevronRight } from "lucide-react";
import { dec, stamp } from "../shared/format";
import { choiceLabel, isRecovery, validatedProof } from "../data/results";
import { Button } from "../shared/Button";
import { type ReadyWorkspace } from "../workspace/useWorkspace";

export function StrategyComparison({
  view,
}: {
  view: Pick<
    ReadyWorkspace,
    | "system"
    | "project"
    | "version"
    | "experimentIndex"
    | "setExperimentIndex"
    | "selectVersion"
    | "stagePrompt"
    | "proof"
    | "bestTitle"
    | "otherReference"
    | "experiment"
    | "viewTrial"
    | "showSystem"
  >;
}) {
  const {
    system,
    project,
    version,
    experimentIndex,
    setExperimentIndex,
    selectVersion,
    stagePrompt,
    proof,
    bestTitle,
    otherReference,
    experiment,
    viewTrial,
    showSystem,
  } = view;
  const recovery = isRecovery(experiment);
  const winner = experiment?.results[experiment.winner];
  const before = experiment?.before;
  return (
    <div className="compare">
      {experiment ? (
        <>
          <label className="pickEx">
            검증 회차{" "}
            <select
              value={experimentIndex}
              onChange={(e) => {
                setExperimentIndex(+e.target.value);
                selectVersion("best");
              }}
            >
              {project.experiments.map((r, i) => (
                <option key={r.id} value={i}>
                  {i + 1}차 · {stamp(r.at)}{isRecovery(r) ? "" : " · 이전 기록"}
                </option>
              ))}
            </select>
          </label>
          <button className="beforeRun" onClick={() => selectVersion("best")}>
            <span>
              <strong>{bestTitle}</strong>
              <small>
                {validatedProof(project.best)
                  ? "원본 설계 기준"
                  : "이 분석의 현재 결과"}
              </small>
            </span>
            <b>
              {project.best?.valid
                ? dec(project.best.objective, 4)
                : "검산 보류"}
            </b>
            <ChevronRight size={15} />
          </button>
          {recovery ? (
            <p>
              실행 전 경로를 기준으로 두 제안을 검산했습니다.
              {experiment.seed != null && ` · 시드 ${experiment.seed}`}
            </p>
          ) : (
            <p>이전 비교 기록 · 전략당 배선 호출 {dec(experiment.results[0]?.calls ?? null)}회 · 시드 {experiment.seed}</p>
          )}
          {experiment.results.map((r, i) => (
            <button
              key={i}
              className={
                "rowRun " +
                (version === experiment.id + "-" + i ? "viewing" : "")
              }
              onClick={() => viewTrial(experiment, i)}
            >
              <span>
                <b>{choiceLabel(experiment, i)}</b>
                <small>{i === 0 ? "비교 기준" : system.modes[r.mode] || r.mode}</small>
                {recovery && i > 0 && r.calls != null && <small>배선 호출 {dec(r.calls)}회</small>}
              </span>
              <span>
                <b>{r.valid ? dec(r.objective, 4) : "검산 보류"}</b>
                <small>
                  {r.valid ? "제약 충족" : r.missing.length ? "미연결 " + r.missing.length + "개" : "검산 실패"}
                  {(!recovery || i > 0) && r.seconds != null && ` · ${dec(r.seconds, 2)}초`}
                </small>
              </span>
              <ChevronRight size={15} />
            </button>
          ))}
          <div className="note">
            {experiment.adopted && winner?.valid
              ? choiceLabel(experiment, experiment.winner) +
                " 채택 · " +
                (before?.valid && before.objective != null && winner.objective != null
                  ? `비용 ${dec(before.objective - winner.objective, 4)} 절감`
                  : "유효한 배선 확보")
              : "기존 배선을 유지했습니다."}
            {experiment.learning && (
              <p>{experiment.learning.updated
                ? (recovery ? "복구 학습" : "이전 정책") + " " + experiment.learning.revision + "차에 반영했습니다."
                : experiment.learning.reason}</p>
            )}
            {!recovery && experiment.learning?.deep && (
              <p>
                Qwen·GNN 학습 ·{" "}
                {experiment.learning.deep.eligible
                  ? "검증 자료에 추가"
                  : experiment.learning.deep.reason}
              </p>
            )}
          </div>
          <button className="textlink" onClick={showSystem}>
            학습 기록 보기 <ArrowRight size={15} />
          </button>
        </>
      ) : (
        <>
          <h3>현재 배선에서 복구를 시도해 보세요</h3>
          <p>
            {proof && "이미 최적해가 확인된 원본은 그대로 보존합니다. "}
            검토할 전선이나 구역을 표시하고 의견을 보내세요. 실행 전 경로와
            두 제안의 결과를 이곳에서 비교할 수 있습니다.
          </p>
          <Button
            variant="outline"
            onClick={() =>
              stagePrompt("C4는 고정하고 막힌 전선부터 다시 배선해 줘")
            }
          >
            검증할 의견 작성
          </Button>
        </>
      )}
      {otherReference && project.reference && (
        <button
          className="rowRun ref"
          onClick={() => selectVersion("reference")}
        >
          <span>
            보관한 해 <small>검산 결과 보기</small>
          </span>
          <b>{dec(project.reference.objective, 4)}</b>
          <ChevronRight size={15} />
        </button>
      )}
    </div>
  );
}
