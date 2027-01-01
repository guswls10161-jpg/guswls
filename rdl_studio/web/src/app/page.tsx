"use client";
import { X, CircleAlert } from "lucide-react";
import { StudioLogo } from "../shared/StudioLogo";
import { useWorkspace, isReady } from "../workspace/useWorkspace";
import { Navigation } from "../workspace/Navigation";
import { WorkspaceHeader } from "../workspace/WorkspaceHeader";
import { WorkspacePanel } from "../workspace/WorkspacePanel";
import { ProjectLoading } from "../workspace/ProjectLoading";
import { WorkspaceDialogs } from "../dialogs/WorkspaceDialogs";

export default function Home() {
  const view = useWorkspace();
  const { connection, folded, mobileMenu, error, setError } = view;
  if (connection === "denied")
    return (
      <div className="entryNotice">
        <StudioLogo />
        <h1>팀 초대 링크로 접속해 주세요</h1>
        <p>
          공유받은 전체 주소를 열면 별도 로그인 없이 작업실에 들어갈 수
          있습니다.
        </p>
      </div>
    );
  return (
    <div
      className={
        "shell " + (folded ? "fold " : "") + (mobileMenu ? "showNav" : "")
      }
    >
      <Navigation view={view} />
      <main>
        <WorkspaceHeader view={view} />
        <div className="canvasArea">
          {isReady(view) ? (
            <WorkspacePanel view={view} />
          ) : (
            <ProjectLoading view={view} />
          )}
        </div>
      </main>
      <WorkspaceDialogs view={view} />
      {error && (
        <button className="toast" onClick={() => setError("")} role="alert">
          <CircleAlert size={17} />
          {error}
          <X size={16} />
        </button>
      )}
    </div>
  );
}
