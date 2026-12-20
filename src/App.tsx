import { useEffect, useMemo, useRef, useState } from "react";
import { AppProvider, useApp } from "./store";
import { OnboardingFlow } from "./components/onboarding/OnboardingFlow";
import { SettingsDrawer } from "./components/settings/SettingsDrawer";
import { IndexingProgress } from "./components/ingestion/IndexingProgress";
import { StatusPill } from "./components/layout/StatusPill";
import { TestCasePicker } from "./components/dev/TestCasePicker";
import { SourceLibrary } from "./components/files/SourceLibrary";
import {
  AlertIcon, ArrowRightIcon, Button, ConfirmDialog, FileTextIcon, IconButton, LoaderIcon, MyFileCabiNetMark, PlusIcon, SettingsIcon, SquareIcon, TrashIcon, XIcon, cx,
} from "./components/ui";
import {
  apiBase, cancelChat, cancelIngestion, deleteChatSession, getAlerts, getChatSession, getChatSessions, getFolders, getIngestionStatus, getIngestionWarnings, getRuntimeConfig, getTestCaseDomains, optimizeMemory, pauseIngestion, previewFile, resumeIngestion, streamChat, streamSse,
  type Alert, type ChatSession, type Citation, type Folder, type IngestionProgress, type IngestionStatus, type RuntimeConfig, type TestCaseDomain,
} from "./lib/api";
import { baseName, folderLabel } from "./lib/constants";

type RouteMeta = { intent?: string; domain_hint?: string; thinking_enabled?: boolean; reason?: string };
type ConfidenceSignals = {
  route?: string;
  supporting_citations?: number;
  total_citations?: number;
  verification?: string;
  verification_mode?: string;
  revised?: boolean;
  abstained?: boolean;
  reasons?: string[];
  rerank_score?: number;
  rerank_threshold?: number;
  sql_rows?: number;
};
type ConfidenceInfo = { level?: string; score?: number; abstained?: boolean; signals?: ConfidenceSignals };
type Msg = { id: string; role: "user" | "assistant"; text: string; citations?: Citation[]; thinking?: string; streaming?: boolean; revised?: boolean; revisionReason?: string; confidence?: ConfidenceInfo; route?: RouteMeta };

function confidenceLabel(confidence: ConfidenceInfo): string {
  if (confidence.abstained) return "Insufficient evidence";
  const level = String(confidence.level || "low").toLowerCase();
  return `${level.charAt(0).toUpperCase()}${level.slice(1)} confidence`;
}

function confidenceTooltip(confidence: ConfidenceInfo): string {
  const score = typeof confidence.score === "number" ? `${Math.round(confidence.score)}/100` : "n/a";
  const level = confidence.abstained ? "insufficient evidence" : String(confidence.level || "low");
  const lines = [`Confidence: ${score} (${level})`];
  const signals = confidence.signals || {};
  if (signals.route === "sql") {
    if (typeof signals.sql_rows === "number") lines.push(`SQL rows: ${signals.sql_rows}`);
  } else {
    if (typeof signals.rerank_score === "number") {
      const threshold = typeof signals.rerank_threshold === "number" ? ` (threshold ${signals.rerank_threshold})` : "";
      lines.push(`Retrieval score: ${signals.rerank_score}${threshold}`);
    }
    if (typeof signals.supporting_citations === "number" || typeof signals.total_citations === "number") {
      const citationLabel = confidence.abstained ? "Sources checked" : "Supporting citations";
      lines.push(`${citationLabel}: ${signals.supporting_citations ?? 0} of ${signals.total_citations ?? 0}`);
    }
  }
  if (signals.verification) {
    const mode = signals.verification_mode ? ` (${signals.verification_mode})` : "";
    lines.push(`Verification: ${signals.verification}${mode}`);
  }
  if (signals.revised) lines.push("Revised after evidence check");
  if (Array.isArray(signals.reasons) && signals.reasons.length) lines.push(`Reasons: ${signals.reasons.join("; ")}`);
  return lines.join("\n");
}

function friendlyStatus(message: string): string {
  const lower = message.toLowerCase();
  if (lower.includes("starting local model")) return "Starting the AI...";
  if (lower.includes("searching local documents")) return "Searching your files...";
  if (lower.includes("decomposing") || lower.includes("multihop")) return "Looking across your documents...";
  if (lower.includes("sub-question")) return "Checking related details...";
  if (lower.includes("synthesizing")) return "Writing your answer...";
  if (lower.includes("synthesis complete")) return "Finishing up...";
  if (lower.includes("selecting relevant tables") || lower.includes("sql")) return "Looking at your spreadsheets...";
  if (lower.includes("case brief")) return "Keeping track of this conversation...";
  if (lower.includes("evidence was compacted")) return "Shortening long excerpts...";
  if (lower.includes("thinking control fallback")) return "Finishing up...";
  return message;
}

function thoughtLine(thinking: string, fallback: string): string {
  const cleaned = thinking.replace(/[*_`#>]+/g, " ").replace(/\s+/g, " ").trim();
  if (!cleaned) return fallback;
  const tail = cleaned.length > 140 ? cleaned.slice(-140).replace(/^\S*/, "").trim() || cleaned.slice(-140) : cleaned;
  return `Thinking: ${tail}`;
}

function resolveCitation(content: string, citations: Citation[]): Citation {
  const value = content.trim();
  const direct = citations.find((item) => String(item.chunk_id || "") === value);
  if (direct) return direct;
  const canonical = citations.find((item) => `${item.file_id}:${item.page_number ?? 0}:${item.chunk_id ?? ""}` === value);
  if (canonical) return canonical;

  const firstColon = value.indexOf(":");
  const fileIdRaw = firstColon >= 0 ? value.slice(0, firstColon) : value;
  const rest = firstColon >= 0 ? value.slice(firstColon + 1) : "";
  const fileId = Number(fileIdRaw);
  const hasFileId = Number.isFinite(fileId);
  if (rest) {
    const restDirect = citations.find(
      (item) => String(item.chunk_id || "") === rest
        || (hasFileId && Number(item.file_id) === fileId && String(item.chunk_id || "") === rest),
    );
    if (restDirect) return restDirect;

    const secondColon = rest.indexOf(":");
    const pageRaw = secondColon >= 0 ? rest.slice(0, secondColon) : rest;
    const chunk = secondColon >= 0 ? rest.slice(secondColon + 1) : "";
    const page = Number(pageRaw);
    const hasPage = Number.isFinite(page);
    if (chunk) {
      const byChunk = citations.find((item) => String(item.chunk_id || "") === chunk)
        || citations.find((item) => hasFileId && Number(item.file_id) === fileId && String(item.chunk_id || "") === chunk)
        || citations.find((item) => hasFileId && Number(item.file_id) === fileId && hasPage && Number(item.page_number || 0) === page);
      if (byChunk) return byChunk;
    }
    if (!chunk) {
      const byPage = citations.find(
        (item) => hasFileId && Number(item.file_id) === fileId && (!hasPage || Number(item.page_number || 0) === page),
      );
      if (byPage) return byPage;
    }
    return {
      file_id: hasFileId ? fileId : undefined,
      page_number: hasPage && page > 0 ? page : undefined,
      chunk_id: chunk || rest,
    };
  }
  return { chunk_id: value };
}

function CitationText({ text, citations, onOpen }: { text: string; citations: Citation[]; onOpen: (c: Citation) => void }) {
  const parts = useMemo(() => {
    const re = /\[\[cite:([^\]]+)\]\]/g;
    const out: any[] = [];
    let last = 0;
    let match: RegExpExecArray | null;
    while ((match = re.exec(text)) !== null) {
      if (match.index > last) out.push({ kind: "text", value: text.slice(last, match.index) });
      const [raw, content] = match;
      const citation = resolveCitation(content, citations);
      out.push({ kind: "cite", value: raw, citation });
      last = match.index + raw.length;
    }
    if (last < text.length) out.push({ kind: "text", value: text.slice(last) });
    return out;
  }, [text, citations]);

  return (
    <div className="whitespace-pre-wrap text-[15px] leading-7 text-ink">
      {parts.map((part, index) => part.kind === "text" ? <span key={index}>{part.value}</span> : (
        <button
          key={index}
          type="button"
          onClick={() => onOpen(part.citation)}
          className="mx-1 inline-flex items-center gap-1 rounded-md border border-line px-1.5 py-0.5 align-baseline text-[11px] text-muted transition-colors hover:bg-hover hover:text-ink"
        >
          <FileTextIcon className="h-3 w-3" />
          {part.citation.file_path ? baseName(part.citation.file_path) : "Source"}
          {part.citation.page_number && part.citation.page_number > 0 ? <span className="opacity-70">p.{part.citation.page_number}</span> : null}
        </button>
      ))}
    </div>
  );
}

function AppInner() {
  const { settings, hardware, refreshHardware, startupError, retryStartup } = useApp();
  const [backendOk, setBackendOk] = useState(false);
  const [folders, setFolders] = useState<Folder[]>([]);
  const [ingestion, setIngestion] = useState<IngestionStatus | null>(null);
  const [indexingProgress, setIndexingProgress] = useState<IngestionProgress | null>(null);
  const [progressOpen, setProgressOpen] = useState(false);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [statusLine, setStatusLine] = useState("");
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [preview, setPreview] = useState<any>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [filesOpen, setFilesOpen] = useState(false);
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [chatTitle, setChatTitle] = useState("");
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [deleteSessionId, setDeleteSessionId] = useState<number | null>(null);
  const [deletingSession, setDeletingSession] = useState(false);
  const [runtimeConfig, setRuntimeConfig] = useState<RuntimeConfig | null>(null);
  const [testCaseDomains, setTestCaseDomains] = useState<TestCaseDomain[]>([]);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const chatAbortRef = useRef<AbortController | null>(null);
  const chatRequestIdRef = useRef<string | null>(null);
  const ingestionEpochRef = useRef(0);
  const indexingBusy = indexingProgress?.status === "indexing" || indexingProgress?.status === "paused";
  const indexingPaused = indexingProgress?.status === "paused";
  const devMode = runtimeConfig?.profile === "dev";

  const refreshSessions = async () => {
    try { setSessions((await getChatSessions()).sessions || []); } catch { /* backend starting */ }
  };

  const refreshAll = async () => {
    let ok = false;
    try { await fetch(`${apiBase()}/health`); ok = true; setBackendOk(true); } catch { setBackendOk(false); }
    if (ok) {
      void refreshHardware();
      try { setFolders((await getFolders()).folders); } catch { /* backend starting */ }
      const epoch = ingestionEpochRef.current;
      try {
        const status = await getIngestionStatus();
        if (epoch === ingestionEpochRef.current) {
          setIngestion(status);
          if (status.indexing) {
            setIndexingProgress((current) => ({
              ...(current || { total_files: 0, processed_files: 0, folders: [], current_file: null, warnings: [], percent: 0, status: "idle" }),
              ...status.indexing,
              warnings: status.warnings || current?.warnings || [],
            }));
          }
        }
      } catch { /* backend starting */ }
      try { setWarnings((await getIngestionWarnings()).warnings || []); } catch { /* backend starting */ }
      try { setAlerts((await getAlerts()).alerts || []); } catch { /* backend starting */ }
    }
  };

  useEffect(() => {
    void refreshAll();
    const timer = setInterval(refreshAll, 2500);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (backendOk) void refreshSessions();
  }, [backendOk]);

  useEffect(() => {
    if (!backendOk || runtimeConfig) return;
    let cancelled = false;
    let timer: number | undefined;
    const load = async () => {
      try {
        const next = await getRuntimeConfig();
        if (!cancelled) setRuntimeConfig(next);
      } catch {
        if (!cancelled) timer = window.setTimeout(() => void load(), 1500);
      }
    };
    void load();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [backendOk, runtimeConfig]);

  useEffect(() => {
    if (!runtimeConfig?.test_case_selection) {
      setTestCaseDomains([]);
      return;
    }
    let cancelled = false;
    void getTestCaseDomains()
      .then((result) => { if (!cancelled) setTestCaseDomains(result.domains || []); })
      .catch(() => { if (!cancelled) setTestCaseDomains([]); });
    return () => { cancelled = true; };
  }, [runtimeConfig?.test_case_selection]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, statusLine]);

  useEffect(() => {
    const source = new EventSource(`${apiBase()}/api/ingestion/events`);
    source.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload?.data) {
          if (payload.type === "snapshot" || payload.type === "progress") setIngestion(payload.data);
          if (payload.data.warnings) setWarnings(payload.data.warnings);
        }
      } catch {
        return;
      }
    };
    return () => source.close();
  }, []);

  useEffect(() => {
    const close = streamSse<IngestionProgress>("/api/ingestion/progress", (snapshot) => {
      setIndexingProgress((current) => ({ ...(current || {} as IngestionProgress), ...snapshot }));
      if (snapshot.warnings) setWarnings(snapshot.warnings);
    });
    return close;
  }, []);

  const applyProgress = (snapshot: Partial<IngestionProgress>) => {
    setIndexingProgress((current) => ({
      ...(current || { total_files: 0, processed_files: 0, folders: [], current_file: null, warnings: [], percent: 0, status: "idle" }),
      ...snapshot,
      warnings: snapshot.warnings ?? current?.warnings ?? [],
    }));
  };

  const handlePauseIndexing = () => {
    ingestionEpochRef.current += 1;
    void pauseIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };
  const handleResumeIndexing = () => {
    ingestionEpochRef.current += 1;
    void resumeIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };
  const handleCancelIndexing = () => {
    ingestionEpochRef.current += 1;
    setProgressOpen(false);
    void cancelIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };

  useEffect(() => {
    const load = async () => {
      if (!activeCitation) { setPreview(null); return; }
      try {
        setPreview(await previewFile({
          file_id: activeCitation.file_id,
          path: activeCitation.file_path,
          page: activeCitation.page_number || 1,
          chunk_id: activeCitation.chunk_id,
        }));
      } catch (e: any) {
        setPreview({ kind: "error", note: String(e?.message || e) });
      }
    };
    void load();
  }, [activeCitation?.file_id, activeCitation?.file_path, activeCitation?.page_number, activeCitation?.chunk_id]);

  const stopChat = () => {
    const requestId = chatRequestIdRef.current;
    if (requestId) void cancelChat(requestId).catch(() => undefined);
    chatAbortRef.current?.abort();
  };

  const onSend = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    const userMsg: Msg = { id: crypto.randomUUID(), role: "user", text };
    const assistantId = crypto.randomUUID();
    setMessages((current) => [...current, userMsg, { id: assistantId, role: "assistant", text: "", citations: [], thinking: "", streaming: true }]);
    const controller = new AbortController();
    chatAbortRef.current = controller;
    const requestId = crypto.randomUUID();
    chatRequestIdRef.current = requestId;
    setBusy(true);
    setStatusLine("Reading your question...");
    let answer = "";
    let thinking = "";
    let citations: Citation[] = [];
    let routeMeta: RouteMeta | undefined;
    let revised = false;
    let revisionReason = "";
    let confidence: ConfidenceInfo | undefined;
    let cancelled = false;
    try {
      for await (const event of streamChat({ message: text, session_id: sessionId, request_id: requestId }, controller.signal)) {
        if (chatAbortRef.current !== controller) {
          cancelled = true;
          break;
        }
        if (event.type === "route") {
          routeMeta = {
            intent: event.data.intent,
            domain_hint: event.data.domain_hint,
            thinking_enabled: event.data.thinking_enabled,
            reason: event.data.reason,
          };
          setStatusLine(event.data.intent === "TABULAR_ANALYTICS" ? "Checking spreadsheets..." : event.data.intent === "MULTIHOP_REASONING" ? "Cross-referencing documents..." : "Searching your files...");
        }
        if (event.type === "status") setStatusLine(friendlyStatus(String(event.data.message || "")));
        if (event.type === "thinking") {
          thinking += event.data.text || "";
          setStatusLine((current) => thoughtLine(thinking, current || "Working on it..."));
        }
        if (event.type === "token") { answer += event.data.text || ""; setStatusLine("Writing your answer..."); }
        if (event.type === "citations") { citations = event.data.citations || []; }
        if (event.type === "sql") { setStatusLine("Calculating exact numbers..."); }
        if (event.type === "verification") {
          if (event.data?.stage && event.data.stage !== "skipped") setStatusLine("Checking your answer against the sources...");
        }
        if (event.type === "revision") {
          answer = String(event.data?.text ?? answer);
          if (Array.isArray(event.data?.citations)) citations = event.data.citations;
          revised = true;
          revisionReason = String(event.data?.reason || "");
          setStatusLine("Answer revised after evidence check.");
        }
        if (event.type === "confidence") { confidence = event.data as ConfidenceInfo; }
        if (event.type === "done") {
          if (event.data?.session_id) setSessionId(event.data.session_id);
          if (event.data?.title) setChatTitle(String(event.data.title));
          if (event.data?.cancelled) cancelled = true;
          if (!event.data?.cancelled) void refreshSessions();
        }
        const streaming = event.type !== "done" && !event.data?.cancelled;
        setMessages((current) => current.map((message) => message.id === assistantId ? { ...message, text: answer, thinking, citations, streaming, revised, revisionReason, confidence, route: routeMeta } : message));
      }
    } catch (e: any) {
      if (e?.name === "AbortError" || controller.signal.aborted) {
        cancelled = true;
      } else {
        setMessages((current) => current.map((message) => message.id === assistantId ? { ...message, text: answer || `Something went wrong: ${String(e?.message || e)}`, streaming: false } : message));
      }
    } finally {
      if (chatAbortRef.current === controller) {
        chatAbortRef.current = null;
        chatRequestIdRef.current = null;
      }
      setBusy(false);
      setStatusLine("");
      setMessages((current) => current.map((message) => message.id === assistantId ? {
        ...message,
        text: message.text || (cancelled ? "Stopped." : message.text),
        streaming: false,
      } : message));
    }
  };

  const handleTestCaseSelect = (question: string) => {
    setInput(question);
    window.requestAnimationFrame(() => composerRef.current?.focus());
  };

  const resetChat = () => {
    stopChat();
    chatAbortRef.current = null;
    chatRequestIdRef.current = null;
    setBusy(false);
    setInput("");
    setMessages([]);
    setSessionId(null);
    setChatTitle("");
    setActiveCitation(null);
    setPreview(null);
    setStatusLine("");
  };

  const startNewChat = () => {
    resetChat();
  };

  const openChat = async (id: number) => {
    if (busy) stopChat();
    chatAbortRef.current = null;
    chatRequestIdRef.current = null;
    setBusy(false);
    setInput("");
    setStatusLine("");
    setActiveCitation(null);
    setPreview(null);
    try {
      const detail = await getChatSession(id);
      setSessionId(detail.session.id);
      setChatTitle(detail.session.title || "");
      setMessages((detail.messages || []).map((message, index) => ({
        id: `history-${message.id ?? index}`,
        role: message.role === "assistant" ? "assistant" : "user",
        text: message.content || "",
        citations: message.citations || [],
        confidence: message.metadata?.confidence,
        revised: Boolean(message.metadata?.revised),
        revisionReason: message.metadata?.revision_reason || "",
        route: message.metadata?.route,
      })));
    } catch {
      /* keep current chat if history could not be loaded */
    }
  };

  const handleDeleteSession = async () => {
    const id = deleteSessionId;
    if (id == null) return;
    setDeletingSession(true);
    try {
      await deleteChatSession(id);
    } catch {
      /* refresh anyway to reflect server state */
    }
    if (sessionId === id) resetChat();
    await refreshSessions();
    setDeletingSession(false);
    setDeleteSessionId(null);
  };

  const handleClearChat = () => {
    resetChat();
    void refreshSessions();
  };

  if (!settings) {
    return (
      <div className="flex h-full items-center justify-center bg-surface px-6 text-center text-sm text-muted">
        {startupError ? (
          <div className="max-w-md">
            <div className="text-base font-medium text-ink">MyFileCabiNet could not start</div>
            <p className="mt-2 break-words leading-6">{startupError}</p>
            <Button className="mt-4" variant="secondary" onClick={() => void retryStartup()}>Try again</Button>
          </div>
        ) : "Starting MyFileCabiNet..."}
      </div>
    );
  }

  if (!settings.onboarding_complete) {
    return <OnboardingFlow />;
  }

  const testCasePicker = runtimeConfig?.test_case_selection && testCaseDomains.length > 0 ? (
    <TestCasePicker
      domains={testCaseDomains}
      disabled={busy}
      onSelect={handleTestCaseSelect}
    />
  ) : null;
  const evidenceText = activeCitation?.chunk_text || activeCitation?.snippet || preview?.chunk_text || preview?.snippet || "";

  const composer = (
    <div className="rounded-3xl border border-line bg-panel p-3 transition-colors focus-within:border-subtle">
      <textarea
        ref={composerRef}
        value={input}
        onChange={(event) => setInput(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            void onSend();
          }
        }}
        placeholder="Ask a question about your connected files..."
        rows={2}
        autoFocus
        aria-label="Ask a question about your connected files"
        className="max-h-48 min-h-[52px] w-full resize-none bg-transparent px-2 py-1 text-sm leading-6 text-ink outline-none placeholder:text-muted"
      />
      <div className="flex items-center justify-end gap-1.5 px-0.5 pt-1">
        {busy ? (
          <IconButton
            variant="primary"
            onClick={stopChat}
            aria-label="Stop generating"
            title="Stop generating"
            className="h-9 w-9 rounded-full"
          >
            <SquareIcon className="h-4 w-4" />
          </IconButton>
        ) : (
          <IconButton
            variant="primary"
            onClick={() => void onSend()}
            disabled={!input.trim()}
            aria-label="Send"
            title="Send"
            className="h-9 w-9 rounded-full"
          >
            <ArrowRightIcon className="h-4 w-4" />
          </IconButton>
        )}
      </div>
    </div>
  );

  const warningsBanner = warnings.length > 0 ? (
    <div className="mb-2 rounded-xl border border-line bg-panel px-3 py-2 text-xs text-muted">
      <div className="flex items-start gap-2">
        <AlertIcon className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        <div className="min-w-0 flex-1">
          <div className="text-ink">Some files could not be fully read.</div>
          <ul className="mt-1 space-y-1">
            {warnings.slice(-3).reverse().map((warning, index) => (
              <li key={index} className="break-words leading-5">{warning}</li>
            ))}
          </ul>
          {warnings.length > 3 ? <div className="mt-1">+{warnings.length - 3} more warnings. Open the status overview for details.</div> : null}
        </div>
      </div>
    </div>
  ) : null;

  const processingNotice = indexingBusy ? (
    <div className="mb-2 flex items-center gap-2 text-xs text-muted" aria-live="polite">
      <LoaderIcon className="h-3.5 w-3.5 shrink-0 animate-spin" />
      <span>{indexingPaused ? "File processing is paused. You can still ask about files that are already indexed." : "Processing your files in the background. You can keep chatting."}</span>
    </div>
  ) : null;

  return (
    <>
      <div className="flex h-full bg-surface text-ink">
        <aside className="flex w-60 shrink-0 flex-col border-r border-line bg-panel">
          <div className="px-3 py-4">
            <div className="flex items-center gap-2.5 px-2 pb-4">
              <MyFileCabiNetMark className="h-5 w-5" />
              <span className="text-sm font-medium tracking-[-0.01em] text-ink">MyFileCabiNet</span>
            </div>
            <Button className="w-full" onClick={startNewChat}>
              <PlusIcon />
              New chat
            </Button>
            <Button variant="secondary" className="mt-2 w-full" onClick={() => setFilesOpen(true)}>
              <FileTextIcon />
              Connected files
            </Button>
          </div>

          <div className="scrollbar-thin flex-1 overflow-auto px-3">
            <div className="space-y-0.5">
              {sessions.map((session) => (
                <div
                  key={session.id}
                  className={cx(
                    "group flex w-full items-center rounded-lg transition-colors",
                    sessionId === session.id ? "bg-raised text-ink" : "text-muted hover:bg-hover hover:text-ink"
                  )}
                >
                  <button
                    type="button"
                    onClick={() => void openChat(session.id)}
                    title={session.title}
                    className="min-w-0 flex-1 px-2.5 py-2 text-left text-xs"
                  >
                    <span className="block truncate">{session.title || "New chat"}</span>
                  </button>
                  <IconButton
                    size="sm"
                    onClick={() => setDeleteSessionId(session.id)}
                    aria-label={`Delete ${session.title || "conversation"}`}
                    title="Delete conversation"
                    className="mr-1 h-6 w-6 opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
                  >
                    <TrashIcon className="h-3.5 w-3.5" />
                  </IconButton>
                </div>
              ))}
              {sessions.length === 0 ? <div className="px-2.5 py-2 text-xs text-muted">No chats yet</div> : null}
            </div>

            {alerts.length > 0 ? (
              <div className="mt-3 rounded-xl border border-line bg-surface p-3">
                <div className="flex items-start gap-2 text-xs text-ink">
                  <AlertIcon className="mt-0.5 h-3.5 w-3.5 text-muted" />
                  <span className="leading-5">Your computer is busy. Responses may be slower.</span>
                </div>
                <Button variant="secondary" size="sm" className="mt-2.5 w-full" onClick={async () => { await optimizeMemory(); await refreshAll(); }}>
                  Free up memory
                </Button>
              </div>
            ) : null}
          </div>

          <div className="border-t border-line p-2">
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-sm text-muted transition-colors hover:bg-hover hover:text-ink"
            >
              <SettingsIcon />
              Settings
            </button>
          </div>
        </aside>

        <main className="flex min-w-0 flex-1 flex-col">
          <header className="relative flex h-12 shrink-0 items-center justify-between gap-3 border-b border-line bg-surface px-4">
            <div className="min-w-0 flex-1 truncate text-sm font-medium text-ink">{chatTitle || "New chat"}</div>
            <div className="flex shrink-0 items-center gap-2">
              {busy && statusLine ? <span className="hidden max-w-[280px] truncate text-xs text-muted sm:inline">{statusLine}</span> : null}
              <StatusPill
                progress={indexingProgress}
                onOpen={() => setProgressOpen((open) => !open)}
                onPause={handlePauseIndexing}
                onResume={handleResumeIndexing}
              />
            </div>
            {progressOpen ? (
              <div className="absolute right-4 top-[calc(100%+8px)] z-40 w-[340px] max-w-[calc(100vw-2rem)] overflow-hidden rounded-2xl border border-line bg-panel shadow-2xl">
                <div className="flex items-center justify-between border-b border-line px-3.5 py-2.5">
                  <span className="text-xs font-medium text-ink">Overview</span>
                  <IconButton size="sm" onClick={() => setProgressOpen(false)} aria-label="Close">
                    <XIcon className="h-3.5 w-3.5" />
                  </IconButton>
                </div>
                <div className="scrollbar-thin max-h-[420px] space-y-3 overflow-auto p-3">
                  <div>
                    <div className="flex items-center justify-between px-1 text-[11px] font-medium text-muted">
                      <span>Ingested folders</span>
                      <span>{folders.reduce((sum, folder) => sum + (folder.file_count ?? 0), 0)} files</span>
                    </div>
                    {folders.length > 0 ? (
                      <div className="mt-1.5 space-y-1.5">
                        {folders.map((folder) => {
                          const { name: folderName, parent: folderParent } = folderLabel(folder.path);
                          const statusText = folder.status === "error"
                            ? "Needs attention"
                            : folder.status === "warning"
                              ? "Partly read"
                              : folder.status === "paused"
                                ? "Paused"
                                : folder.status === "indexing"
                                  ? "Processing"
                                  : (folder.file_count ?? 0) === 0
                                    ? "Empty"
                                    : "Ready";
                          return (
                            <div key={folder.id} className="rounded-xl border border-line bg-surface px-3 py-2">
                              <div className="truncate text-xs text-ink" title={folder.path}>{folderName}</div>
                              <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-muted">
                                {folderParent ? (
                                  <>
                                    <span className="truncate">{folderParent}</span>
                                    <span>·</span>
                                  </>
                                ) : null}
                                <span>{folder.indexed_count ?? 0} of {folder.file_count ?? 0} files</span>
                                <span>·</span>
                                <span className={folder.status === "error" || folder.status === "warning" || folder.status === "indexing" ? "text-ink" : ""}>{statusText}</span>
                              </div>
                              {folder.status === "error" && folder.last_error ? (
                                <div className="mt-1 break-words text-[11px] leading-4 text-muted" title={folder.last_error}>
                                  {folder.error_count ? `${folder.error_count} file${folder.error_count === 1 ? "" : "s"} failed: ` : ""}{folder.last_error}
                                </div>
                              ) : null}
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="rounded-xl border border-dashed border-line px-3 py-3 text-center text-xs text-muted">No folders added yet</div>
                    )}
                  </div>
                  {indexingProgress && ["indexing", "paused", "error"].includes(indexingProgress.status) ? (
                    <IndexingProgress
                      progress={indexingProgress}
                      onPause={handlePauseIndexing}
                      onResume={handleResumeIndexing}
                      onCancel={handleCancelIndexing}
                      alwaysShow
                    />
                  ) : null}
                </div>
              </div>
            ) : null}
          </header>

          <div className="flex min-h-0 flex-1">
            <section className={cx("flex min-w-0 flex-1 flex-col", activeCitation ? "border-r border-line" : "")}>
              {messages.length === 0 ? (
                <div className="fade-in flex min-h-0 flex-1 flex-col items-center justify-center px-6 pb-24 pt-6">
                  <div className="w-full max-w-2xl">
                    <div className="mb-8 flex flex-col items-center text-center">
                      <MyFileCabiNetMark className="h-14 w-14" />
                      <h1 className="mt-5 text-2xl font-medium tracking-[-0.02em] text-ink">Ask your connected files</h1>
                      <p className="mt-2 text-sm text-muted">I answer only from the files connected to this app and cite the sources I use. Everything stays on this computer.</p>
                    </div>
                    {warningsBanner}
                    {processingNotice}
                    {testCasePicker}
                    {composer}
                  </div>
                </div>
              ) : (
                <>
                  <div className="scrollbar-thin flex-1 overflow-auto px-6 py-8">
                    <div className="mx-auto max-w-3xl space-y-6">
                      {messages.map((message) => (
                        <div key={message.id} className={cx("flex", message.role === "user" ? "justify-end" : "justify-start")}>
                          {message.role === "user" ? (
                            <div className="max-w-2xl rounded-2xl bg-raised px-4 py-2.5 text-[15px] leading-7 text-ink">
                              <div className="whitespace-pre-wrap">{message.text}</div>
                            </div>
                          ) : (
                            <div className="flex w-full max-w-3xl gap-3">
                              <MyFileCabiNetMark className="mt-1 h-5 w-5 shrink-0 opacity-80" />
                              <div className="min-w-0 flex-1">
                                {devMode && message.route?.domain_hint ? (
                                  <div className="mb-1.5 font-mono text-[10px] text-muted" title={message.route.reason || undefined}>
                                    hint: {message.route.domain_hint}
                                    {message.route.intent ? ` · intent: ${message.route.intent}` : ""}
                                    {message.route.thinking_enabled ? " · thinking" : ""}
                                  </div>
                                ) : null}
                                <CitationText text={message.text || (message.streaming ? "..." : "")} citations={message.citations || []} onOpen={setActiveCitation} />
                                {(message.confidence || message.revised) ? (
                                  <div className="mt-2 flex flex-wrap items-center gap-2">
                                    {message.confidence ? (
                                      <div
                                        className="inline-flex items-center rounded border border-line px-2 py-0.5 font-mono text-[10px] text-muted"
                                        title={confidenceTooltip(message.confidence)}
                                      >
                                        {confidenceLabel(message.confidence)}
                                      </div>
                                    ) : null}
                                    {message.revised ? (
                                      <div
                                        className="inline-flex items-center rounded border border-line px-2 py-0.5 font-mono text-[10px] text-muted"
                                        title={message.revisionReason || undefined}
                                      >
                                        Revised after evidence check
                                      </div>
                                    ) : null}
                                  </div>
                                ) : null}
                              </div>
                            </div>
                          )}
                        </div>
                      ))}
                      {busy && statusLine ? (
                        <div className="flex min-w-0 items-center gap-2 text-xs text-muted">
                          <LoaderIcon className="h-3.5 w-3.5 shrink-0 animate-spin" />
                          <span className="min-w-0 flex-1 truncate">{statusLine}</span>
                        </div>
                      ) : null}
                      <div ref={chatEndRef} />
                    </div>
                  </div>

                  <div className="bg-surface px-6 pb-6 pt-2">
                    <div className="mx-auto max-w-3xl">
                      {warningsBanner}
                      {processingNotice}
                      {testCasePicker}
                      {composer}
                    </div>
                  </div>
                </>
              )}
            </section>

            {activeCitation ? (
              <aside className="flex w-[42%] min-w-[360px] max-w-[720px] flex-col border-line bg-surface">
                <div className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-line px-4">
                  <div className="flex min-w-0 items-center gap-2">
                    <FileTextIcon className="h-4 w-4 shrink-0 text-muted" />
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium text-ink">{baseName(activeCitation.file_path || preview?.file_path) || "Source"}</div>
                      <div className="text-[11px] text-muted">
                        {(() => {
                          const page = activeCitation.page_number && activeCitation.page_number > 0 ? activeCitation.page_number : (preview?.page && preview.page > 0 ? preview.page : 0);
                          return page > 0 ? `Page ${page}${activeCitation.page_number && activeCitation.page_number > 0 ? " (from extracted metadata)" : ""}` : "Page unknown";
                        })()}
                        {activeCitation.section_header || preview?.section_header ? ` \u00b7 ${activeCitation.section_header || preview?.section_header}` : ""}
                      </div>
                    </div>
                  </div>
                  <IconButton size="sm" onClick={() => setActiveCitation(null)} aria-label="Close source" title="Close">
                    <XIcon className="h-4 w-4" />
                  </IconButton>
                </div>
                <div className="scrollbar-thin flex-1 overflow-auto p-4">
                  <div className="mb-4 rounded-xl border border-line bg-panel p-3">
                    <div className="mb-2 text-[10px] font-medium uppercase tracking-[0.08em] text-muted">Source</div>
                    <div className="break-all font-mono text-[11px] leading-5 text-muted">{activeCitation.file_path || preview?.file_path || "Unknown file"}</div>
                  </div>
                  {evidenceText ? (
                    <div className="mb-4 rounded-xl border border-line bg-panel p-3">
                      <div className="mb-2 text-[10px] font-medium uppercase tracking-[0.08em] text-muted">Matched evidence</div>
                      <div className="whitespace-pre-wrap text-sm leading-6 text-ink">{evidenceText}</div>
                    </div>
                  ) : null}
                  {!preview ? <div className="text-xs text-muted">Opening preview...</div> : null}
                  {preview?.kind === "pdf" ? (
                    <div className="space-y-3">
                      <iframe title="PDF preview" src={`${apiBase()}/api/files/content?path=${encodeURIComponent(activeCitation.file_path || preview?.file_path || "")}${((activeCitation.page_number && activeCitation.page_number > 0) ? activeCitation.page_number : (preview?.page && preview.page > 0 ? preview.page : 0)) > 0 ? `#page=${(activeCitation.page_number && activeCitation.page_number > 0) ? activeCitation.page_number : preview.page}&view=FitH` : ""}`} className="h-[65vh] w-full rounded-xl border border-line bg-panel" />
                      {preview.text ? <div className="rounded-xl border border-line bg-panel p-3"><div className="mb-2 text-[10px] font-medium uppercase tracking-[0.08em] text-muted">Page text preview{preview.page ? ` (page ${preview.page})` : ""}</div><div className="whitespace-pre-wrap text-sm leading-6 text-ink">{preview.text}</div></div> : null}
                      {!preview.text ? <div className="text-xs text-muted">{preview.note || "No extracted text preview for this page. Use the PDF view above."}</div> : null}
                    </div>
                  ) : null}
                  {preview?.kind === "image" ? <img src={`${apiBase()}/api/files/content?path=${encodeURIComponent(activeCitation.file_path || preview?.file_path || "")}`} alt="Source" className="max-w-full rounded-xl border border-line" /> : null}
                  {preview?.kind === "text" ? <pre className="scrollbar-thin whitespace-pre-wrap rounded-xl border border-line bg-panel p-3 font-mono text-[11px] leading-5 text-ink">{(preview.lines || []).join("\n") || "(No extracted text preview available.)"}</pre> : null}
                  {preview?.kind === "table" ? (
                    <div className="scrollbar-thin overflow-auto rounded-xl border border-line bg-panel">
                      <table className="min-w-full text-xs">
                        <thead>
                          <tr>
                            {(preview.columns || []).map((column: any, index: number) => <th key={index} className="whitespace-nowrap border-b border-line px-2 py-2 text-left text-xs font-medium text-muted">{String(column)}</th>)}
                          </tr>
                        </thead>
                        <tbody>
                          {(preview.rows || []).map((row: any, index: number) => (
                            <tr key={index} className="odd:bg-panel even:bg-surface">
                              {(Array.isArray(row) ? row : Object.values(row)).map((value: any, colIndex: number) => <td key={colIndex} className="border-b border-line px-2 py-1.5 text-ink">{String(value ?? "")}</td>)}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : null}
                  {preview?.kind === "json" ? <pre className="scrollbar-thin whitespace-pre-wrap rounded-xl border border-line bg-panel p-3 font-mono text-[11px] leading-5 text-ink">{JSON.stringify(preview.json, null, 2)}</pre> : null}
                  {preview?.kind === "binary" ? <a className="text-xs text-ink underline underline-offset-4" href={`${apiBase()}/api/files/content?path=${encodeURIComponent(activeCitation.file_path || preview?.file_path || "")}`} target="_blank" rel="noreferrer">Open source file</a> : null}
                  {preview?.kind === "error" ? <div className="text-sm text-ink">{preview.note}</div> : null}
                  {preview?.note && preview?.kind !== "error" ? <div className="mt-3 text-xs text-muted">{preview.note}</div> : null}
                </div>
              </aside>
            ) : null}
          </div>
        </main>
      </div>

      <SourceLibrary
        open={filesOpen}
        onClose={() => setFilesOpen(false)}
        onOpenFile={(citation) => {
          setActiveCitation(citation);
          setFilesOpen(false);
        }}
      />

      <SettingsDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        onChanged={refreshAll}
        onClearChat={handleClearChat}
        backendOk={backendOk}
        alerts={alerts}
        ingestion={ingestion}
        indexingProgress={indexingProgress}
        onPauseIndexing={handlePauseIndexing}
        onResumeIndexing={handleResumeIndexing}
        onCancelIndexing={handleCancelIndexing}
      />

      <ConfirmDialog
        open={deleteSessionId !== null}
        title="Delete conversation"
        message={`Delete "${sessions.find((session) => session.id === deleteSessionId)?.title || "New chat"}"? This cannot be undone.`}
        confirmLabel={deletingSession ? "Deleting..." : "Delete"}
        busy={deletingSession}
        onConfirm={handleDeleteSession}
        onCancel={() => setDeleteSessionId(null)}
      />
    </>
  );
}

export default function App() {
  return <AppProvider><AppInner /></AppProvider>;
}
