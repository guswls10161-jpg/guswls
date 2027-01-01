import {
  Cpu,
  BrainCircuit,
  ChevronRight,
  CircleHelp,
  CircuitBoard,
  FolderClosed,
  PanelLeftClose,
  Plus,
  RotateCcw,
} from "lucide-react";
import { dec, stamp } from "../shared/format";
import { busy } from "../data/results";
import { Button } from "../shared/Button";
import { StudioLogo } from "../shared/StudioLogo";
import { type Workspace } from "./useWorkspace";

export function Navigation({
  view,
}: {
  view: Pick<
    Workspace,
    | "system"
    | "id"
    | "setFolded"
    | "mobileMenu"
    | "setMobileMenu"
    | "setTab"
    | "selectProject"
    | "selectVersion"
    | "openDialog"
    | "status"
    | "onGPU"
    | "showSystem"
    | "isAlternate"
  >;
}) {
  const {
    system,
    id,
    setFolded,
    mobileMenu,
    setMobileMenu,
    setTab,
    selectProject,
    selectVersion,
    openDialog,
    status,
    onGPU,
    showSystem,
    isAlternate,
  } = view;
  return (
    <>
      {mobileMenu && (
        <button
          className="mobileShade"
          aria-label="메뉴 닫기"
          onClick={() => setMobileMenu(false)}
        />
      )}
      <aside className="rail">
        <div className="railLogo">
          <StudioLogo />
          <strong>RDL Studio</strong>
          <button
            className="foldIcon"
            aria-label="메뉴 접기"
            onClick={() => {
              setMobileMenu(false);
              setFolded(true);
            }}
          >
            <PanelLeftClose size={18} />
          </button>
        </div>
        <div className="railActions">
          <Button
            className="newCase w-full"
            onClick={() => openDialog("새 배선 분석")}
          >
            <Plus size={19} />새 분석
          </Button>
          <button
            className="navItem current"
            onClick={() => {
              setMobileMenu(false);
              setTab(0);
              if (isAlternate) selectVersion("best");
            }}
          >
            <CircuitBoard size={19} />
            배선 분석
          </button>
          <button
            className="navItem"
            onClick={() => openDialog("문제 불러오기")}
          >
            <FolderClosed size={19} />
            공개 문제
            <ChevronRight size={15} className="ml-auto" />
          </button>
          <button className="navItem" onClick={showSystem}>
            <BrainCircuit size={19} />
            복구 도우미
          </button>
        </div>
        <div className="railHeading">
          <span>
            내 분석 기록 <em>{system?.cases.length || 0}</em>
          </span>
          <button
            className="continueLink"
            onClick={() => openDialog("기록 이어보기")}
          >
            <RotateCcw size={13} />
            기록 이어보기
          </button>
        </div>
        <div className="history">
          {system?.cases.map((x) => (
            <button
              key={x.id}
              className={"entry " + (x.id === id ? "active" : "")}
              onClick={() => selectProject(x.id)}
            >
              <i className={busy(x) ? "waiting" : x.valid ? "ok" : "issue"} />
              <span>
                <b>{x.name}</b>
                <small>
                  {stamp(x.time)}　·　전선 {dec(x.n)}개
                </small>
              </span>
            </button>
          ))}
        </div>
        <div className="railFoot">
          <button className="navItem" onClick={() => openDialog("사용 안내")}>
            <CircleHelp size={18} />
            사용 안내
          </button>
          <button className="modelTile" onClick={showSystem}>
            <Cpu size={19} />
            <span>
              <b>
                {onGPU
                  ? "Qwen 도우미"
                  : status?.qwen === "loading"
                    ? "Qwen 준비 중"
                    : "배선 도우미"}
              </b>
              <small>
                {onGPU
                  ? "질문 해석 · 복구 제안"
                  : status?.qwen === "loading"
                    ? "GPU 메모리 로딩"
                    : "규칙 기반 복구 제안"}
              </small>
            </span>
            <i className={status?.qwen === "loading" ? "waiting" : "ok"} />
          </button>
        </div>
      </aside>
    </>
  );
}
