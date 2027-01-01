import { ShieldCheck, ChevronRight, CircleAlert } from "lucide-react";

export function ValidationBadge({
  v,
  proof,
}: {
  v: boolean;
  proof?: () => void;
}) {
  if (proof)
    return (
      <button
        className="valid certified"
        onClick={proof}
        aria-label="최적성 검증 근거 보기"
      >
        <ShieldCheck size={15} />
        검증된 최적해
        <ChevronRight size={14} />
      </button>
    );
  return (
    <span className={"valid " + (v ? "" : "bad")}>
      {v ? <ShieldCheck size={15} /> : <CircleAlert size={15} />}
      {v ? "제약 충족" : "검산 보류"}
    </span>
  );
}
