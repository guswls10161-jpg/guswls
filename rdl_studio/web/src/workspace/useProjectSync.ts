import { useState, useEffect, useRef, useCallback } from "react";
import { type Status, type Project } from "../data/contracts";
import { apiPath, ServerError, json } from "../data/client";
import { busy } from "../data/results";

/** Poll only the active analysis. Never let a late response replace another project. */
export function useProjectSync(resetWorkspace: () => void) {
  const [system, setStatus] = useState<Status | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [id, setId] = useState("");
  const [connection, setConnection] = useState<"ready" | "offline" | "denied">(
    "ready",
  );
  const [pollRevision, setPollRevision] = useState(0);
  const active = useRef("");
  const loaded = useRef("");
  const selectProject = useCallback(
    (cid: string) => {
      if (!cid) return;
      sessionStorage.setItem("rdl-project", cid);
      loaded.current = "";
      active.current = cid;
      setId(cid);
      setProject(null);
      resetWorkspace();
      setPollRevision((n) => n + 1);
    },
    [resetWorkspace],
  );

  const markQueued = () => {
    loaded.current = "";
    setProject((old) =>
      old ? { ...old, status: "queued", stage: "요청 확인 중" } : old,
    );
    setPollRevision((n) => n + 1);
  };

  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const status = await json<Status>("/api/status");
        if (stop) return;
        setConnection("ready");
        setStatus(status);
        const k = sessionStorage.getItem("rdl-project");
        if (!id && status.cases.length) {
          selectProject(
            status.cases.find((x) => x.id === k)?.id ||
              status.cases.find((x) => x.kind === "sample" && x.valid)?.id ||
              status.cases[0].id,
          );
          return;
        }
        const row = status.cases.find((x) => x.id === id);
        if (id && !row) {
          sessionStorage.removeItem("rdl-project");
          active.current = "";
          setId("");
          setProject(null);
          return;
        }
        const key = row && [row.id, row.time, row.status, row.count].join(":");
        if (id && row && key && (busy(row) || loaded.current !== key)) {
          const current = await json<Project>(apiPath(id));
          if (stop || active.current !== id) return;
          // Receive each completed record once. Route and audit payloads can
          // grow with repeated trials, especially over a remote connection.
          loaded.current = busy(current) ? "" : key;
          setProject((prev) =>
            !prev ||
            prev.time !== current.time ||
            prev.stage !== current.stage ||
            prev.status !== current.status ||
            prev.turns.length !== current.turns.length
              ? current
              : prev,
          );
        }
        if (!stop)
          timer = setTimeout(
            refresh,
            busy(row) ? 900 : status.advisor.qwen === "loading" ? 1800 : 9500,
          );
      } catch (e) {
        if (!stop) {
          if (e instanceof ServerError && [401, 403].includes(e.status)) {
            setConnection("denied");
            return;
          }
          setConnection("offline");
          timer = setTimeout(refresh, 6000);
        }
      }
    }
    refresh();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [id, pollRevision, selectProject]);
  return { system, project, id, connection, active, selectProject, markQueued };
}
