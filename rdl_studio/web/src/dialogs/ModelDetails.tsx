import { Cpu, Database, Network } from "lucide-react";
import { type Status, type Project } from "../data/contracts";
import { isRecovery } from "../data/results";
import { dec, stamp } from "../shared/format";

export function ModelDetails({
  status,
  project,
}: {
  status: Status;
  project: Project | null;
}) {
  const a = status.advisor;
  const history = project?.experiments.filter((item) => item.learning).slice().reverse() ?? [];
  return (
    <div className="prosePanel">
      <div className="info">
        <Cpu size={24} />
        <div>
          <b>{a.model || "배선 복구 도우미"}</b>
          <p>
            {a.qwen === "ready"
              ? "Qwen이 질문을 해석하고 복구 방향을 제안할 수 있습니다."
              : a.qwen === "loading"
                ? "Qwen을 준비하고 있습니다. 준비 중에는 규칙에 따라 제안합니다."
                : "현재는 기판 상태와 명령 규칙을 바탕으로 복구를 제안합니다."}
          </p>
          <p>제안은 검산 전 가설입니다. 배선 계산과 설계 규칙 검사는 별도로 진행합니다.</p>
        </div>
      </div>
      <h3>
        <Network size={17} />복구 학습 · {dec(a.revision ?? 0)}회
      </h3>
      <p>
        실행 전 경로와 사용자 제안, 도우미 제안의 결과를 대조합니다.
        학습에 동의한 비교에서 검산을 통과한 결과가 기존 배선을 개선한 경우에만
        복구 사례를 한 번 반영합니다.
      </p>
      {(a.repair_learning === false || a.continual?.available === false) && (
        <p>현재 복구 사례 학습은 중지되어 있습니다.</p>
      )}
      {a.continual?.samples != null && (
        <p>저장한 복구 사례 {dec(a.continual.samples)}건</p>
      )}
      <h3>
        <Database size={17} />대화 저장 ·{" "}
        {status.db === "postgresql" ? "PostgreSQL" : status.db === "sqlite" ? "SQLite" : status.db}
      </h3>
      <p>
        서버는 이 브라우저의 작업실별로 질문과 답변을 저장합니다. 대화와 첨부 원본은 학습에서 제외합니다.
      </p>
      {history.length > 0 && <h3>이 기판의 학습 기록</h3>}
      {history.map((item) => (
        <div className="auditBox" key={item.id}>
          <b>
            {stamp(item.at)} · {isRecovery(item) ? "복구 비교" : "이전 전략 비교"} ·{" "}
            {item.learning.updated ? `${item.learning.revision}차 반영` : "미반영"}
          </b>
          <p>{item.learning.reason}</p>
          {!isRecovery(item) && item.learning.deep && <p>Qwen·GNN · {item.learning.deep.reason}</p>}
          {!isRecovery(item) && item.learning.delta && (
            <div className="deltas">
              {Object.entries(item.learning.delta).map(([k, v]) => (
                <span key={k}>
                  {status.modes[k] || k}{" "}
                  <strong>{v >= 0 ? "+" : ""}{v.toFixed(4)}</strong>
                </span>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
