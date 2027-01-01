import { Download } from "lucide-react";
import { MessageTime } from "../shared/MessageTime";
import { type ReadyWorkspace } from "../workspace/useWorkspace";
import { VerificationSteps } from "./VerificationSteps";

export function ExecutionLog({
  view,
}: {
  view: Pick<ReadyWorkspace, "project" | "download">;
}) {
  const { project, download } = view;
  return (
    <div className="logs">
      <VerificationSteps run={project.precision} />
      {!!project.events.length && <h3>실행 기록</h3>}
      {project.events
        .slice()
        .reverse()
        .map((r, i) => (
          <details key={i}>
            <summary>
              <i className="eventDot" />
              {r.title}
              <MessageTime at={r.at} />
            </summary>
            <pre>{JSON.stringify(r, null, 2)}</pre>
          </details>
        ))}
      <a download className="textlink" href={download("log")}>
        <Download size={15} />
        기록 전체 저장
      </a>
    </div>
  );
}
