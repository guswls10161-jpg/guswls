import { Loader2, Network, ChevronRight, PanelLeftOpen } from "lucide-react";
import { ExportMenu } from "./ExportMenu";
import { type Workspace } from "./useWorkspace";

export function WorkspaceHeader({
  view,
}: {
  view: Pick<
    Workspace,
    | "system"
    | "project"
    | "connection"
    | "setFolded"
    | "setMobileMenu"
    | "showSystem"
  >;
}) {
  const { system, project, connection, setFolded, setMobileMenu, showSystem } =
    view;
  return (
    <>
      <header className="topbar">
        <button
          aria-label="메뉴 열기"
          className="openMenu"
          onClick={() => {
            setFolded(false);
            if (window.innerWidth < 900) setMobileMenu(true);
          }}
        >
          <PanelLeftOpen size={20} />
        </button>
        <div className="crumb">
          <span>배선 분석</span>
          <ChevronRight size={15} />
          <strong>{project?.name || "작업실"}</strong>
        </div>
        <div className="topActions">
          <button className="saveNote" onClick={showSystem}>
            <Network size={16} />
            {system?.advisor.repair_learning === false || system?.advisor.continual?.available === false
              ? "복구 학습 중지"
              : `복구 학습 ${system?.advisor.revision ?? 0}회`}
          </button>
          {project?.best && <ExportMenu project={project} />}
        </div>
      </header>
      {connection === "offline" && (
        <div className="offline" role="status">
          <Loader2 className="spin" size={15} />
          작업실에 다시 연결하고 있습니다. 작성 중인 내용은 이 화면에 남아
          있습니다.
        </div>
      )}
    </>
  );
}
