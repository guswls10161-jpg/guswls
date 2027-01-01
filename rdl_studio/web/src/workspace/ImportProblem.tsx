import { useState, useRef } from "react";
import {
  ArrowDownToLine,
  FileUp,
  Layers3,
  Loader2,
  UploadCloud,
} from "lucide-react";
import { accept } from "../data/client";
import { label } from "../shared/format";
import { Button } from "../shared/Button";
import { AttachmentChips } from "../chat/Attachments";

export function ImportProblem({
  sample,
  send,
  tab,
  pending,
}: {
  sample: (k: string) => void;
  send: (f: File[], name: string) => void;
  tab: number;
  pending: boolean;
}) {
  const [items, setItems] = useState<File[]>([]),
    [name, setName] = useState(""),
    [section, setSection] = useState(tab),
    [over, setDragging] = useState(false);
  const ref = useRef<HTMLInputElement>(null);
  const add = (fs: FileList | null) =>
    setItems((v) => [...v, ...Array.from(fs || [])]);
  return (
    <>
      <div className="segments">
        {["파일 업로드", "공개 문제 9개"].map((v, i) => (
          <button
            key={v}
            aria-pressed={section === i}
            onClick={() => setSection(i)}
          >
            {v}
          </button>
        ))}
      </div>
      {section === 0 ? (
        <div className="uploadForm">
          <label>
            분석 이름
            <input
              type="text"
              placeholder="예) 대형 기판 재배선"
              maxLength={46}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <input
            hidden
            multiple
            type="file"
            ref={ref}
            accept={accept}
            onChange={(e) => {
              add(e.target.files);
              e.target.value = "";
            }}
          />
          <button
            className={"droparea " + (over ? "over" : "")}
            onClick={() => ref.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              add(e.dataTransfer.files);
            }}
          >
            <UploadCloud size={32} />
            <b>파일을 선택하거나 여기에 놓으세요</b>
            <span>문제 파일 3개 또는 한 문제를 담은 ZIP</span>
          </button>
          <AttachmentChips
            files={items}
            remove={(n) => setItems((a) => a.filter((_, i) => i !== n))}
          />
          <p>
            micro_bump.csv, C4_candidate.csv, 입력 YAML만 올리면 처음부터 풉니다.
            routing_result.json을 추가하면 첨부한 경로를 검산합니다.
          </p>
          <a className="textlink" href="/api/samples/small_1/files" download>
            <ArrowDownToLine size={15} /> 예시 문제 내려받기
          </a>
          <Button
            className="w-full"
            disabled={pending || !items.length}
            onClick={() => send(items, name)}
          >
            {pending ? (
              <Loader2 className="spin" size={18} />
            ) : (
              <FileUp size={17} />
            )}
            배선 분석 시작
          </Button>
        </div>
      ) : (
        <div className="samples">
          <p>
            문제를 고르면 원본 입력으로 배선을 다시 계산하고 설계 규칙과 최적성을
            검토합니다. 이전 결과는 ‘내 분석 기록’에서 열 수 있어요.
          </p>
          {["small", "medium", "large"].map((s, i) => (
            <section key={s}>
              <h4>{["소형", "중형", "대형"][i]}</h4>
              <div>
                {[1, 2, 3].map((n) => {
                  const k = s + "_" + n;
                  return (
                    <button
                      disabled={pending}
                      key={n}
                      onClick={() => sample(k)}
                    >
                      <Layers3 size={17} />
                      {label(k)}
                    </button>
                  );
                })}
              </div>
            </section>
          ))}
        </div>
      )}
    </>
  );
}
