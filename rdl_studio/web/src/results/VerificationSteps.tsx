import { type Project } from "../data/contracts";
import { stepLabel } from "../data/results";
import { dec } from "../shared/format";

export function VerificationSteps({ run }: { run?: Project["precision"] }) {
  if (!run?.steps?.length && !run?.summary) return null;
  return (
    <section className="verificationTrace" aria-label="배선 계산과 검증">
      <h3>
        초기 배선 계산과 검증
        {run.elapsed_s != null && <small>총 {dec(run.elapsed_s, 2)}초</small>}
      </h3>
      {run.summary && <p>{run.summary}</p>}
      {!!run.steps?.length && (
        <ol>
          {run.steps.map((step, index) => {
            const facts = [
              step.seconds != null && `${dec(step.seconds, 2)}초`,
              step.calls != null && `배선 호출 ${dec(step.calls)}회`,
              step.missing != null && `미연결 ${dec(step.missing)}개`,
              step.valid && step.objective != null && `비용 ${dec(step.objective, 4)}`,
            ].filter(Boolean);
            return (
              <li key={index}>
                <header>
                  <b>{step.label}</b>
                  <span className={step.valid == null ? "" : step.valid ? "passed" : "pendingCheck"}>
                    {stepLabel(step)}
                  </span>
                </header>
                {step.reason && <p>{step.reason}</p>}
                {facts.length > 0 && <small>{facts.join(" · ")}</small>}
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
