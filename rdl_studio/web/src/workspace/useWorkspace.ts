import { useState, useEffect, useRef, useMemo, useCallback } from "react";
import { type Layer, type BoardMark, ALL } from "../board/types";
import {
  type Result,
  type Status,
  type Experiment,
  type Project,
} from "../data/contracts";
import { apiPath, ServerError, json } from "../data/client";
import {
  choiceLabel,
  findExperiment,
  isRecovery,
  busy,
  validatedProof,
  resultName,
  findResult,
  total,
} from "../data/results";
import { useProjectSync } from "./useProjectSync";
import { useRoutes } from "../board/useRoutes";

type Popup =
  | "문제 불러오기"
  | "새 배선 분석"
  | "복구 도우미와 학습 기록"
  | "사용 안내"
  | "기록 이어보기"
  | "첨부 이미지"
  | "설계 규칙"
  | "최적성 검증"
  | "전선 목록"
  | null;
const supportedFiles = /\.(zip|ya?ml|json|png|jpe?g|webp|csv)$/i;

export function useWorkspace() {
  const [version, setVersion] = useState("best");
  const [layers, setLayers] = useState<Layer[]>(ALL),
    [focus, setFocus] = useState<string[]>([]),
    [mark, setMark] = useState<BoardMark>();
  const [text, setText] = useState(""),
    [files, setFiles] = useState<File[]>([]),
    [consentId, setConsentId] = useState(""),
    [pending, setPending] = useState(false);
  const [folded, setFolded] = useState(false),
    [mobileMenu, setMobileMenu] = useState(false),
    [dialog, setDialog] = useState<Popup>(null),
    [error, setError] = useState("");
  const [tab, setTab] = useState(0),
    [preview, setPreview] = useState(""),
    [dragOver, setDragOver] = useState(false),
    [query, setQuery] = useState("");
  const [experimentIndex, setExperimentIndex] = useState(0);
  const inputRef = useRef<HTMLTextAreaElement>(null),
    uploadRef = useRef<HTMLInputElement>(null),
    scrollRef = useRef<HTMLDivElement>(null);
  const guard = useRef(false);
  const resetWorkspace = useCallback(() => {
    setVersion("best");
    setFocus([]);
    setConsentId("");
    setMark(undefined);
    setLayers(ALL);
    setMobileMenu(false);
    setError("");
    setTab(0);
    setText("");
    setFiles([]);
    setDialog(null);
  }, []);
  const { system, project, id, connection, active, selectProject, markQueued } =
    useProjectSync(resetWorkspace);
  const { routes, routeKey } = useRoutes(id, project, version, setError);
  const working = pending || busy(project) || connection !== "ready";
  useEffect(() => {
    if (scrollRef.current)
      scrollRef.current.scrollTop =
        tab === 0 && project?.turns.length ? scrollRef.current.scrollHeight : 0;
  }, [
    tab,
    project?.turns.length,
    project?.stage,
    project?.proposal?.id,
    project?.status,
    id,
  ]);
  useEffect(() => {
    if (project?.experiments.length)
      setExperimentIndex(project.experiments.length - 1);
  }, [project?.experiments.length, id]);
  useEffect(() => {
    if (inputRef.current) {
      inputRef.current.style.height = "auto";
      inputRef.current.style.height =
        Math.min(inputRef.current.scrollHeight, 110) + "px";
    }
  }, [text, dialog, tab, routeKey]);
  useEffect(() => {
    if (!error) return;
    const t = setTimeout(() => setError(""), 6800);
    return () => clearTimeout(t);
  }, [error]);
  const attachFiles = (list: FileList | File[]) => {
    const a = Array.from(list);
    if (
      a.some((f) => !supportedFiles.test(f.name) || f.size > 10485760) ||
      files.length + a.length > 12
    ) {
      setError(
        "파일 형식을 확인해 주세요. 최대 12개, 한 파일 10MB까지 지원합니다.",
      );
      return;
    }
    setFiles((p) => [...p, ...a]);
    inputRef.current?.focus();
  };
  const submit = async (
    url: string,
    body: boolean | FormData = true,
    switchProject = false,
  ) => {
    if (guard.current) return;
    guard.current = true;
    setPending(true);
    setError("");
    try {
      const resp = await json<{ id: string }>(url, body);
      if (active.current !== id) return;
      setConsentId("");
      if (resp.id !== id || switchProject) {
        selectProject(resp.id);
      } else {
        setText("");
        setFiles([]);
        setVersion("best");
        setTab(0);
        setDialog(null);
        markQueued();
      }
    } catch (e) {
      setError(
        e instanceof ServerError
          ? e.message
          : "연결이 끊겼습니다. 실행 기록을 확인한 뒤 다시 시도해 주세요.",
      );
    } finally {
      guard.current = false;
      setPending(false);
    }
  };
  const sendMessage = (ff = files, name = "", create = false) => {
    const f = new FormData();
    if (!create && version !== "best") {
      setError("현재 배선으로 돌아와 의견을 보내주세요.");
      return;
    }
    if (create) f.append("name", name);
    else {
      f.append("cid", id);
      f.append("text", text.trim());
      f.append("focus", JSON.stringify(focus));
      if (mark) f.append("mark", JSON.stringify(mark));
    }
    ff.forEach((file) => f.append("files", file));
    void submit("/api/messages", f, create);
  };
  const selectWires = useCallback((list: string[], m?: BoardMark) => {
    setFocus(list);
    setMark(m);
  }, []);
  useEffect(() => {
    if (project?.proposal && isRecovery(project.proposal))
      selectWires(
        project.proposal.focus,
        project.turns.find((t) => t.id === project.proposal?.id)?.mark,
      );
  }, [project?.proposal?.id, selectWires]);
  const selectVersion = (v: string) => {
    setVersion(v);
    selectWires([]);
  };
  const openDialog = (page: Popup) => {
    setMobileMenu(false);
    setQuery("");
    setDialog(page);
  };
  const stagePrompt = (v: string) => {
    setText(v);
    setTab(0);
    requestAnimationFrame(() => inputRef.current?.focus());
  };
  const micro = useMemo(
    () =>
      Object.fromEntries(
        project?.meta.nets.map((n) => [n.netname, [n.x, n.y]]) || [],
      ),
    [project?.meta],
  );
  const ordered = useMemo(
    () =>
      routes
        .map((r) => ({ name: r.netname, length: total(r) }))
        .sort((a, b) => b.length - a.length),
    [routes],
  );
  const result = project ? findResult(project, version) : null;
  const proof = validatedProof(result);
  const bestTitle = resultName(project?.best);
  const learn = !!project?.proposal && consentId === project.proposal.id &&
    system?.advisor.repair_learning !== false && system?.advisor.continual?.available !== false;
  const otherReference =
    project?.reference &&
    (!project.reference.proof?.verified ||
      !project.best?.proof?.verified ||
      project.reference.proof.route_sha !== project.best.proof.route_sha);
  const experiment = project?.experiments[experimentIndex];
  const viewTrial = (e: Experiment, i: number) => {
    selectVersion(e.id + "-" + i);
    selectWires(e.focus, e.mark);
    setTab(1);
  };
  const status = system?.advisor;
  const onGPU = status?.qwen === "ready";
  const showSystem = () => openDialog("복구 도우미와 학습 기록");
  const download = (kind: string) => apiPath(id) + "/export/" + kind;
  const casual = project?.turns.at(-1)?.model?.includes("일상 대화") === true;
  const pendingTurn = project?.turns.find((t) => t.id === project.proposal?.id);
  const selectionChanged =
    !!project?.proposal &&
    (focus.slice().sort().join(",") !==
      project.proposal.focus.slice().sort().join(",") ||
      JSON.stringify(mark) !== JSON.stringify(pendingTurn?.mark));
  const isAlternate = version !== "best";
  const promptList =
    focus.length || mark
      ? ["이 전선부터 배선해 줘", "이 구역을 피해 배선해 줘"]
      : proof
        ? ["왜 이 배선이 최적이야?", "C4를 다시 배정해 줘"]
        : ["막힌 전선부터 재배선해 줘", "C4를 다시 배정해 줘"];
  const currentTag =
    version === "best"
      ? bestTitle
      : version === "reference"
        ? resultName(project?.reference)
        : choiceLabel(project ? findExperiment(project, version) : undefined, Number(version.slice(version.lastIndexOf("-") + 1)));
  return {
    system,
    project,
    id,
    version,
    routes,
    layers,
    setLayers,
    focus,
    mark,
    text,
    setText,
    files,
    setFiles,
    setConsentId,
    connection,
    pending,
    folded,
    setFolded,
    mobileMenu,
    setMobileMenu,
    dialog,
    setDialog,
    error,
    setError,
    tab,
    setTab,
    preview,
    setPreview,
    dragOver,
    setDragOver,
    query,
    setQuery,
    experimentIndex,
    setExperimentIndex,
    inputRef,
    uploadRef,
    scrollRef,
    selectProject,
    working,
    attachFiles,
    submit,
    sendMessage,
    selectWires,
    selectVersion,
    openDialog,
    stagePrompt,
    micro,
    ordered,
    result,
    proof,
    bestTitle,
    learn,
    otherReference,
    experiment,
    viewTrial,
    status,
    onGPU,
    showSystem,
    download,
    casual,
    pendingTurn,
    selectionChanged,
    isAlternate,
    promptList,
    currentTag,
  };
}

export type Workspace = ReturnType<typeof useWorkspace>;
export type ReadyWorkspace = Workspace & {
  system: Status;
  project: Project;
  result: Result;
};

export function isReady(view: Workspace): view is ReadyWorkspace {
  return !!(view.project?.best && view.system && view.result);
}
