import { CircuitBoard, ClipboardCheck } from "lucide-react";
import { dec } from "../shared/format";
import { type ReadyWorkspace } from "./useWorkspace";
import { BoardPanel } from "../board/BoardPanel";
import { ReviewPanel } from "../results/ReviewPanel";

export function WorkspacePanel({ view }: { view: ReadyWorkspace }) {
  const { project, setDragOver, attachFiles, openDialog, isAlternate } = view;
  return (
    <section className="frame">
      <div className="frameHeader">
        <span className="chipIcon">
          <CircuitBoard size={22} strokeWidth={2.1} />
        </span>
        <h1>RDL 배선 분석</h1>
        <div className="meta">
          <span>{dec(project.meta.nets.length)}개 전선</span>
          <i />
          C4 후보 {dec(project.meta.c4.length)}개<i />
          {Object.keys(project.meta.groups).length}개 그룹
        </div>
        <button className="spec" onClick={() => openDialog("설계 규칙")}>
          <ClipboardCheck size={16} />
          설계 규칙
        </button>
      </div>
      <div
        className="workspace"
        onDragOver={(e) => {
          if (!isAlternate && e.dataTransfer.types.includes("Files")) {
            e.preventDefault();
            setDragOver(true);
          }
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node))
            setDragOver(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          if (!isAlternate) attachFiles(e.dataTransfer.files);
        }}
      >
        <BoardPanel view={view} />
        <ReviewPanel view={view} />
      </div>
    </section>
  );
}
