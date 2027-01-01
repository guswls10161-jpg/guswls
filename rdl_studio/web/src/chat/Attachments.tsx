import { useState, useEffect } from "react";
import { FileText, X } from "lucide-react";

export function AttachmentHint({ files }: { files: File[] }) {
  const [tip, setTip] = useState("");
  useEffect(() => {
    let active = true;
    setTip("");
    if (!files.length) return;
    async function inspect() {
      let nets = false;
      const changes: string[] = [];
      for (const f of files) {
        if (/\.ya?ml$/i.test(f.name)) changes.push("설계 규칙");
        if (/\.csv$/i.test(f.name)) {
          const header = (await f.slice(0, 4096).text()).split(/[\n\r]/, 1)[0];
          const keys = new Set(header.replaceAll('"', "").split(","));
          if (keys.has("C4_x") && keys.has("C4_y")) changes.push("C4 좌표");
          else if (keys.has("micro_x") && keys.has("micro_y"))
            changes.push("마이크로 범프 좌표");
          else if (keys.has("netname")) nets = true;
        }
      }
      if (!active) return;
      if (changes.length) {
        setTip(
          changes.join(" · ") +
            " 변경 시 원본을 보존하고 새 분석에서 다시 계산합니다.",
        );
      } else if (nets) {
        setTip("CSV에 적힌 전선을 현재 기판에서 찾아 선택합니다.");
      }
    }
    void inspect().catch(() => {});
    return () => {
      active = false;
    };
  }, [files]);
  return tip ? (
    <div className="fileNote" role="status">
      {tip}
    </div>
  ) : null;
}
export function AttachmentChips({
  files,
  remove,
}: {
  files: File[];
  remove: (n: number) => void;
}) {
  return (
    <div className="fileChips">
      {files.map((f, i) => (
        <div key={i}>
          {f.type.startsWith("image/") ? (
            <ImagePreview file={f} />
          ) : (
            <FileText size={17} />
          )}
          <span title={f.name}>{f.name}</span>
          <button aria-label={f.name + " 제거"} onClick={() => remove(i)}>
            <X size={14} />
          </button>
        </div>
      ))}
    </div>
  );
}
function ImagePreview({ file }: { file: File }) {
  const [src, setImageUrl] = useState("");
  useEffect(() => {
    const url = URL.createObjectURL(file);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return src ? <img src={src} alt="첨부 이미지" /> : null;
}
