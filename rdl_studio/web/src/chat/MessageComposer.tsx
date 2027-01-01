import { Paperclip, X, ArrowUp, RotateCcw, SquareDashed } from "lucide-react";
import { accept } from "../data/client";
import { isRecovery } from "../data/results";
import { Button } from "../shared/Button";
import { AttachmentHint, AttachmentChips } from "./Attachments";
import { type ReadyWorkspace } from "../workspace/useWorkspace";

export function MessageComposer({
  view,
}: {
  view: Pick<
    ReadyWorkspace,
    | "project"
    | "focus"
    | "mark"
    | "text"
    | "setText"
    | "files"
    | "setFiles"
    | "tab"
    | "setTab"
    | "dragOver"
    | "inputRef"
    | "uploadRef"
    | "working"
    | "attachFiles"
    | "sendMessage"
    | "selectWires"
    | "selectVersion"
    | "openDialog"
    | "stagePrompt"
    | "bestTitle"
    | "casual"
    | "pendingTurn"
    | "isAlternate"
    | "promptList"
  >;
}) {
  const {
    project,
    focus,
    mark,
    text,
    setText,
    files,
    setFiles,
    tab,
    setTab,
    dragOver,
    inputRef,
    uploadRef,
    working,
    attachFiles,
    sendMessage,
    selectWires,
    selectVersion,
    openDialog,
    stagePrompt,
    bestTitle,
    casual,
    pendingTurn,
    isAlternate,
    promptList,
  } = view;
  return (
    <>
      {isAlternate ? (
        <div className="returnPanel">
          <Button
            variant="outline"
            className="w-full"
            onClick={() => {
              selectVersion("best");
              setTab(0);
              if (project.proposal && isRecovery(project.proposal))
                selectWires(project.proposal.focus, pendingTurn?.mark);
            }}
          >
            <RotateCcw size={15} />
            {bestTitle}
            {project.best?.valid ? "로" : "으로"} 돌아가기
          </Button>
        </div>
      ) : (
        <div className={"compose " + (dragOver ? "dragged" : "")}>
          {!working &&
            !project.proposal &&
            (!casual || !!focus.length || !!mark) &&
            tab === 0 &&
            !text &&
            !files.length && (
              <div className="prompts">
                {promptList.map((v) => (
                  <button key={v} onClick={() => stagePrompt(v)}>
                    {v}
                  </button>
                ))}
              </div>
            )}
          <div className="inputBox">
            {focus.length > 0 && (
              <div className="chosen">
                <button onClick={() => openDialog("전선 목록")}>
                  <SquareDashed size={14} />
                  {focus.length === 1
                    ? focus[0]
                    : "전선 " + focus.length + "개"}{" "}
                  선택
                </button>
                <button
                  aria-label="표시 초기화"
                  onClick={() => selectWires([])}
                >
                  <X size={14} />
                </button>
              </div>
            )}
            <AttachmentChips
              files={files}
              remove={(n) => setFiles((v) => v.filter((_, i) => n !== i))}
            />
            <AttachmentHint files={files} />
            <textarea
              ref={inputRef}
              placeholder={
                dragOver
                  ? "파일을 여기에 놓으세요"
                  : files.length
                    ? "첨부 파일과 함께 보낼 의견을 입력하세요 (선택)"
                    : working
                      ? "답변을 기다리며 다음 질문을 작성할 수 있어요"
                      : "질문이나 배선 의견을 자유롭게 입력하세요"
              }
              rows={2}
              value={text}
              maxLength={1600}
              onChange={(e) => setText(e.target.value)}
              onPaste={(e) => {
                if (e.clipboardData.files.length) {
                  e.preventDefault();
                  attachFiles(e.clipboardData.files);
                }
              }}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  if (!working && (text.trim() || files.length || focus.length))
                    sendMessage();
                }
              }}
            />
            <div className="composerFoot">
              <input
                ref={uploadRef}
                type="file"
                multiple
                hidden
                accept={accept}
                onChange={(e) => {
                  if (e.target.files) attachFiles(e.target.files);
                  e.target.value = "";
                }}
              />
              <button
                title="이미지, CSV, YAML, JSON, ZIP 첨부"
                onClick={() => uploadRef.current?.click()}
              >
                <Paperclip size={18} />
                파일 첨부
              </button>
              <button
                className="formats"
                onClick={() => openDialog("사용 안내")}
              >
                CSV · 이미지 · ZIP
              </button>
              <Button
                size="icon"
                className="send"
                disabled={
                  working || !(text.trim() || files.length || focus.length)
                }
                aria-label="의견 보내기"
                onClick={() => sendMessage()}
              >
                <ArrowUp size={20} strokeWidth={2.4} />
              </Button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
