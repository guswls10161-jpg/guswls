import { Loader2, CircleAlert } from "lucide-react";
import { apiPath } from "../data/client";
import { Button } from "../shared/Button";
import { StudioLogo } from "../shared/StudioLogo";
import { type Workspace } from "./useWorkspace";

export function ProjectLoading({
  view,
}: {
  view: Pick<Workspace, "system" | "project" | "submit" | "openDialog">;
}) {
  const { system, project, submit, openDialog } = view;
  return (
    <section className="frame waitingPanel">
      {project?.status === "error" ? (
        <>
          <CircleAlert size={26} />
          <h2>{project.stage}</h2>
          <Button onClick={() => submit(apiPath(project.id) + "/retry")}>
            다시 계산
          </Button>
        </>
      ) : !system || project || system.cases.length ? (
        <>
          <Loader2 className="spin" size={26} />
          <h2 role="status">{project?.stage || "배선 작업실을 준비하고 있습니다"}</h2>
          {project && (
            <p className="runNote">
              {project.name} · 전선 {project.meta.nets.length.toLocaleString("ko-KR")}개
              <br />
              서버에서 계산 중입니다. 다른 분석을 열어도 ‘내 분석 기록’에서 진행 상황을 확인할 수 있어요.
            </p>
          )}
        </>
      ) : (
        <>
          <StudioLogo />
          <h2>배선 분석을 시작하세요</h2>
          <Button onClick={() => openDialog("새 배선 분석")}>새 분석</Button>
        </>
      )}
    </section>
  );
}
