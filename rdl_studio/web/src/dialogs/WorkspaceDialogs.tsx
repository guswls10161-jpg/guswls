import { ChevronRight } from "lucide-react";
import { dec } from "../shared/format";
import { Button } from "../shared/Button";
import { Modal } from "../shared/Modal";
import { ProofSummary } from "../results/ProofSummary";
import { ImportProblem } from "../workspace/ImportProblem";
import { ModelDetails } from "./ModelDetails";
import { WorkspaceRecovery } from "./WorkspaceRecovery";
import { UsageGuide } from "./UsageGuide";
import { type Workspace } from "../workspace/useWorkspace";

export function WorkspaceDialogs({
  view,
}: {
  view: Pick<
    Workspace,
    | "system"
    | "project"
    | "focus"
    | "pending"
    | "dialog"
    | "setDialog"
    | "ordered"
    | "preview"
    | "query"
    | "setQuery"
    | "submit"
    | "sendMessage"
    | "selectWires"
    | "openDialog"
    | "result"
    | "proof"
  >;
}) {
  const {
    system,
    project,
    focus,
    pending,
    dialog,
    setDialog,
    ordered,
    preview,
    query,
    setQuery,
    submit,
    sendMessage,
    selectWires,
    openDialog,
    result,
    proof,
  } = view;
  return (
    <Modal
      title={dialog || ""}
      open={!!dialog}
      close={() => setDialog(null)}
      wide={dialog === "첨부 이미지"}
    >
      {(dialog === "문제 불러오기" || dialog === "새 배선 분석") && (
        <ImportProblem
          tab={dialog === "문제 불러오기" ? 1 : 0}
          sample={(k) => submit("/api/samples/" + k)}
          send={(f, n) => sendMessage(f, n, true)}
          pending={pending}
        />
      )}
      {dialog === "사용 안내" && <UsageGuide />}
      {dialog === "기록 이어보기" && <WorkspaceRecovery />}
      {dialog === "최적성 검증" && proof && result && (
        <ProofSummary proof={proof} result={result} project={project} />
      )}
      {dialog === "복구 도우미와 학습 기록" && system && (
        <ModelDetails project={project} status={system} />
      )}
      {dialog === "첨부 이미지" && (
        <img className="preview" src={preview} alt="참고용 이미지" />
      )}
      {dialog === "설계 규칙" && project && result && (
        <div className="prosePanel">
          <h3>기판과 배선</h3>
          <p>
            {dec(project.meta.width)} × {dec(project.meta.height)} µm, 4 µm
            격자. C4에서 출발해 M1, M2, M3, M4를 차례로 지나 마이크로 범프까지
            연결합니다. 모든 층에 길이가 있어야 하며 공통 층의 비아 중심 거리는
            최소 12 µm입니다.
          </p>
          <h3>목적함수</h3>
          <p>
            총 배선 길이 + 25 × 꺾임 수<br />
            {result.valid
              ? `${dec(result.length, 4)} + 25 × ${result.bends} = ${dec(result.objective, 4)}`
              : "유효한 배선을 확보한 뒤 비용을 비교합니다."}
          </p>
          <h3>검산 결과</h3>
          {proof && (
            <button
              className="textlink"
              onClick={() => openDialog("최적성 검증")}
            >
              원본 배선 최적성 검증 근거 <ChevronRight size={14} />
            </button>
          )}
          {result.checks.map((v) => (
            <p key={v}>{v}</p>
          ))}
          {result.m1_fraction != null && (
            <p>
              M1 사용률 {dec(result.m1_fraction * 100, 2)}% · 허용 상한{" "}
              {dec(project.meta.rho.M1 * 100, 1)}%
            </p>
          )}
          <h3>그룹별 전선 수와 길이 편차 상한</h3>
          {Object.entries(project.meta.groups).map(([k, n]) => (
            <p key={k}>
              {k} · {n}개 ·{" "}
              {project.meta.sigma[k] == null
                ? "제한 없음"
                : dec(project.meta.sigma[k] * 100, 1) + "%"}
            </p>
          ))}
        </div>
      )}
      {dialog === "전선 목록" && project && (
        <div className="lookup">
          <input
            autoFocus
            placeholder="전선 이름 검색"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <p>선택 {focus.length}개 · 길이순</p>
          <div>
            {[
              ...result!.missing.map((name) => ({ name, length: 0 })),
              ...ordered,
            ]
              .filter((x) => x.name.toLowerCase().includes(query.toLowerCase()))
              .sort(
                (a, b) =>
                  Number(focus.includes(b.name)) -
                  Number(focus.includes(a.name)),
              )
              .map(({ name, length }) => (
                <label key={name}>
                  <input
                    type="checkbox"
                    checked={focus.includes(name)}
                    onChange={() =>
                      selectWires(
                        focus.includes(name)
                          ? focus.filter((n) => n !== name)
                          : [...focus, name],
                      )
                    }
                  />
                  {name}
                  <span>{length ? dec(length, 2) + " µm" : "미연결"}</span>
                </label>
              ))}
          </div>
          <Button className="w-full" onClick={() => setDialog(null)}>
            도면에서 보기
          </Button>
        </div>
      )}
    </Modal>
  );
}
