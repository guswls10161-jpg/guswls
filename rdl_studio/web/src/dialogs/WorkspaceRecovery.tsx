import { useState, useRef } from "react";
import { ArrowDownToLine, FileUp } from "lucide-react";
import { Button } from "../shared/Button";

export function WorkspaceRecovery() {
  const picker = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const run = async (file?: File) => {
    if (busy) return;
    if (
      file &&
      (!/\.rdlkey$/i.test(file.name) || !file.size || file.size > 1024)
    ) {
      setMessage(
        "이 작업실에서 저장한 1KB 이하의 .rdlkey 파일을 선택해 주세요.",
      );
      return;
    }
    setBusy(true);
    setMessage("");
    try {
      const res = await fetch(
        "/api/continuity/" + (file ? "restore" : "export"),
        {
          method: "POST",
          mode: "same-origin",
          credentials: "same-origin",
          redirect: "error",
          cache: "no-store",
          headers: file
            ? { "X-RDL": "studio", "Content-Type": "application/octet-stream" }
            : { "X-RDL": "studio" },
          body: file ?? "",
        },
      );
      if (!res.ok) throw new Error();
      if (file) {
        if ((await res.json()).ok !== true) throw new Error();
        sessionStorage.removeItem("rdl-project");
        window.location.reload();
        return;
      }
      const blob = await res.blob();
      if (!blob.size || blob.size > 1024) throw new Error();
      const href = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = href;
      anchor.download = "rdl-workspace.rdlkey";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(href), 30000);
      setMessage("다운로드 폴더에서 복구 파일을 확인해 주세요.");
    } catch {
      setMessage(
        file
          ? "기록을 열지 못했습니다. 초대 링크와 복구 파일을 확인해 주세요."
          : "복구 파일을 저장하지 못했습니다. 연결을 확인하고 다시 시도해 주세요.",
      );
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="prosePanel continuity">
      <h3>지금 사용 중인 작업실</h3>
      <p>
        주소가 바뀌기 전에 복구 파일을 따로 저장해 두세요. 가장 최근에 저장한
        파일만 유효해요.
      </p>
      <p className="privateNote">
        이 파일을 가진 사람은 내 기록을 열 수 있어요. 개인 보관용입니다. 팀에는
        초대 링크만 보내세요.
      </p>
      <Button disabled={busy} onClick={() => void run()}>
        <ArrowDownToLine size={17} />
        복구 파일 저장
      </Button>
      <h3>이전에 사용한 작업실</h3>
      <p>
        주소가 바뀌면 새 초대 링크를 연 다음 이 파일을 불러오세요. 이전 작업실로
        전환하면서 화면을 새로 고칩니다.
      </p>
      <input
        type="file"
        accept=".rdlkey"
        hidden
        ref={picker}
        onChange={(e) => {
          const file = e.currentTarget.files?.[0];
          e.currentTarget.value = "";
          if (file) void run(file);
        }}
      />
      <Button
        variant="outline"
        disabled={busy}
        onClick={() => picker.current?.click()}
      >
        <FileUp size={17} />
        이전 기록 열기
      </Button>
      {(busy || message) && (
        <p className="statusText" role="status">
          {busy ? "처리 중입니다." : message}
        </p>
      )}
    </div>
  );
}
