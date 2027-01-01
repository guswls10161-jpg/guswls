import { Loader2, CircleAlert } from "lucide-react";
import { busy } from "../data/results";
import { type ReadyWorkspace } from "../workspace/useWorkspace";
import { ResultsHeader } from "./ResultsHeader";
import { BoardReview } from "./BoardReview";
import { Conversation } from "../chat/Conversation";
import { StrategyProposal } from "../chat/StrategyProposal";
import { StrategyComparison } from "./StrategyComparison";
import { ExecutionLog } from "./ExecutionLog";
import { MessageComposer } from "../chat/MessageComposer";

export function ReviewPanel({ view }: { view: ReadyWorkspace }) {
  const { project, pending, tab, scrollRef } = view;
  return (
    <div
      className={
        "right " +
        (project.proposal || project.turns.length || tab > 0 ? "reviewing" : "")
      }
    >
      <ResultsHeader view={view} />
      <div className="scrollpane" ref={scrollRef}>
        {tab === 0 && (
          <>
            <BoardReview view={view} />
            <Conversation view={view} />
            <StrategyProposal view={view} />
          </>
        )}
        {tab === 1 && <StrategyComparison view={view} />}
        {tab === 2 && <ExecutionLog view={view} />}
      </div>
      {(pending || busy(project)) && (
        <div className="progress" role="status">
          <Loader2 className="spin" size={16} />
          {project.stage || "요청을 확인하는 중"}
        </div>
      )}
      {project.status === "error" && !pending && (
        <div className="warning">
          <CircleAlert size={16} />
          {project.stage}
        </div>
      )}
      <MessageComposer view={view} />
    </div>
  );
}
