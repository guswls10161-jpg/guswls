import { FileUp, ArrowRight, SquareDashed } from "lucide-react";
import { apiPath } from "../data/client";
import { MessageTime } from "../shared/MessageTime";
import { type ReadyWorkspace } from "../workspace/useWorkspace";

export function Conversation({
  view,
}: {
  view: Pick<
    ReadyWorkspace,
    | "project"
    | "id"
    | "setDialog"
    | "setTab"
    | "setPreview"
    | "setExperimentIndex"
    | "selectWires"
  >;
}) {
  const {
    project,
    id,
    setDialog,
    setTab,
    setPreview,
    setExperimentIndex,
    selectWires,
  } = view;
  return (
    <>
      {project.turns.map((t) => (
        <div key={t.id} className={"post " + t.role}>
          <div className="by">
            {t.role === "user"
              ? "나"
              : t.replyTo &&
                  (t.replyTo === project.proposal?.id ||
                    project.experiments.some((e) => e.id === t.replyTo))
                ? "비교 제안 · " + t.model
                : t.model}
            <MessageTime at={t.at} />
          </div>
          <div className="bubble">
            {t.attachments?.map((a) => (
              <div className="attachment" key={a.file}>
                {a.kind === "image" ? (
                  <button
                    onClick={() => {
                      setPreview(apiPath(id) + "/asset/" + a.file);
                      setDialog("첨부 이미지");
                    }}
                  >
                    <img src={apiPath(id) + "/asset/" + a.file} alt={a.name} />
                  </button>
                ) : (
                  <FileUp size={19} />
                )}
                <div>
                  <strong>{a.name}</strong>
                  <p>{a.note}</p>
                </div>
              </div>
            ))}
            {(!!t.focus?.length || t.mark) && (
              <button
                className="markLink"
                onClick={() => selectWires(t.focus || [], t.mark)}
              >
                <SquareDashed size={14} />
                {t.focus?.length
                  ? "전선 " + t.focus.length + "개"
                  : "표시 영역"}{" "}
                다시 보기
              </button>
            )}
            <div dir="auto">{t.text}</div>
            {t.experiment && (
              <button
                className="viewResults"
                onClick={() => {
                  setExperimentIndex(
                    project.experiments.findIndex((x) => x.id === t.experiment),
                  );
                  setTab(1);
                }}
              >
                비교 결과 보기 <ArrowRight size={15} />
              </button>
            )}
          </div>
        </div>
      ))}
    </>
  );
}
