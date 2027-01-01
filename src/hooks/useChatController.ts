import { useEffect, useRef, useState } from "react";
import {
  cancelChat,
  deleteChatSession,
  getChatSession,
  getChatSessions,
  streamChat,
  type ChatSession,
  type Citation,
} from "../lib/api";
import {
  friendlyStatus,
  spreadsheetScopeLine,
  thoughtLine,
  type ChatMessage,
  type ConfidenceInfo,
  type RouteMeta,
} from "../lib/chat";

export function useChatController(backendOk: boolean) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [statusLine, setStatusLine] = useState("");
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [chatTitle, setChatTitle] = useState("");
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [deleteSessionId, setDeleteSessionId] = useState<number | null>(null);
  const [deletingSession, setDeletingSession] = useState(false);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const chatAbortRef = useRef<AbortController | null>(null);
  const chatRequestIdRef = useRef<string | null>(null);
  const retryPromptsRef = useRef<Record<string, string>>({});
  const devExpectedAnswersRef = useRef<Record<string, string | null>>({});

  const refreshSessions = async () => {
    try { setSessions((await getChatSessions()).sessions || []); } catch { /* backend starting */ }
  };

  useEffect(() => {
    if (backendOk) void refreshSessions();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOk]);

  const stopChat = () => {
    const requestId = chatRequestIdRef.current;
    if (requestId) void cancelChat(requestId).catch(() => undefined);
    chatAbortRef.current?.abort();
  };

  const runChat = async (text: string, options?: { appendUser?: boolean; effort?: "standard" | "deep" }) => {
    const cleanText = text.trim();
    if (!cleanText || busy) return;
    const appendUser = options?.appendUser !== false;
    const effort = options?.effort || "standard";
    const isDevQuestion = Object.prototype.hasOwnProperty.call(devExpectedAnswersRef.current, cleanText);
    const devExpectedAnswer = isDevQuestion ? devExpectedAnswersRef.current[cleanText] : undefined;
    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", text: cleanText };
    const assistantId = crypto.randomUUID();
    retryPromptsRef.current[assistantId] = cleanText;
    setMessages((current) => [
      ...current,
      ...(appendUser ? [userMsg] : []),
      { id: assistantId, role: "assistant", text: "", citations: [], thinking: "", streaming: true, question: cleanText, devExpectedAnswer },
    ]);
    const controller = new AbortController();
    chatAbortRef.current = controller;
    const requestId = crypto.randomUUID();
    chatRequestIdRef.current = requestId;
    setBusy(true);
    setStatusLine("Reading your question...");
    const startedAt = performance.now();
    let answer = "";
    let thinking = "";
    let citations: Citation[] = [];
    let routeMeta: RouteMeta | undefined;
    let confidence: ConfidenceInfo | undefined;
    let durationSeconds: number | undefined;
    let cancelled = false;
    let failed = false;
    let failureError = "";
    try {
      for await (const event of streamChat({ message: cleanText, session_id: sessionId, request_id: requestId, effort }, controller.signal)) {
        if (chatAbortRef.current !== controller) {
          cancelled = true;
          break;
        }
        if (event.type === "route") {
          routeMeta = {
            intent: event.data.intent,
            domain_hint: event.data.domain_hint,
            thinking_enabled: event.data.thinking_enabled,
            thinking_level: event.data.thinking_level,
            reason: event.data.reason,
          };
          setStatusLine(event.data.intent === "TABULAR_ANALYTICS" ? "Checking spreadsheets..." : event.data.intent === "MULTIHOP_REASONING" ? "Cross-referencing documents..." : "Searching your files...");
        }
        if (event.type === "status") setStatusLine(friendlyStatus(String(event.data.message || "")));
        if (event.type === "scope") setStatusLine(spreadsheetScopeLine(event.data));
        if (event.type === "thinking") {
          thinking += event.data.text || "";
          setStatusLine((current) => thoughtLine(thinking, current || "Working on it..."));
        }
        if (event.type === "token") { answer += event.data.text || ""; setStatusLine("Writing your answer..."); }
        if (event.type === "citations") { citations = event.data.citations || []; }
        if (event.type === "sql") { setStatusLine("Calculating exact numbers..."); }
        if (event.type === "sql_attempt" && String(event.data?.problem || "").trim()) {
          setStatusLine("Adjusting the table query...");
        }
        if (event.type === "sql_result") {
          const rows = Number(event.data?.row_count ?? (Array.isArray(event.data?.rows) ? event.data.rows.length : 0));
          setStatusLine(rows > 0 ? `Found ${rows} ${rows === 1 ? "row" : "rows"}; preparing the result...` : "No rows matched; checking the tables...");
        }
        if (event.type === "verification") {
          if (event.data?.stage && event.data.stage !== "skipped") setStatusLine("Checking your answer against the sources...");
        }
        if (event.type === "confidence") { confidence = event.data as ConfidenceInfo; }
        if (event.type === "done") {
          if (event.data?.session_id) setSessionId(event.data.session_id);
          if (event.data?.title) setChatTitle(String(event.data.title));
          if (typeof event.data?.duration_seconds === "number") durationSeconds = event.data.duration_seconds;
          if (event.data?.cancelled) cancelled = true;
          if (event.data?.ok === false && !event.data?.cancelled) {
            failed = true;
            failureError = String(event.data?.error || "The request failed. You can retry.");
          }
          if (!event.data?.cancelled) void refreshSessions();
        }
        const streaming = event.type !== "done" && !event.data?.cancelled;
        setMessages((current) => current.map((message) => message.id === assistantId ? { ...message, text: answer, thinking, citations, streaming, confidence, route: routeMeta, durationSeconds } : message));
      }
    } catch (e: any) {
      if (e?.name === "AbortError" || controller.signal.aborted) {
        cancelled = true;
      } else {
        failed = true;
        failureError = String(e?.message || e || "The request failed. You can retry.");
      }
    } finally {
      if (chatAbortRef.current === controller) {
        chatAbortRef.current = null;
        chatRequestIdRef.current = null;
      }
      if (!failed) delete retryPromptsRef.current[assistantId];
      if (!durationSeconds && !cancelled && !failed) {
        durationSeconds = Math.round((performance.now() - startedAt) / 100) / 10;
      }
      setBusy(false);
      setStatusLine("");
      setMessages((current) => current.map((message) => {
        if (message.id !== assistantId) return message;
        if (failed) {
          return { ...message, text: "", streaming: false, failed: true, error: failureError };
        }
        return {
          ...message,
          text: message.text || (cancelled ? "Stopped." : message.text),
          streaming: false,
          durationSeconds: cancelled ? undefined : (durationSeconds ?? message.durationSeconds),
        };
      }));
    }
  };

  const onRetry = async (assistantId: string) => {
    if (busy) return;
    const prompt = retryPromptsRef.current[assistantId];
    if (!prompt) return;
    delete retryPromptsRef.current[assistantId];
    setMessages((current) => current.filter((message) => message.id !== assistantId));
    await runChat(prompt, { appendUser: false });
  };

  const onDeeperSearch = async (assistantId: string) => {
    if (busy) return;
    const target = messages.find((message) => message.id === assistantId);
    const prompt = target?.question || retryPromptsRef.current[assistantId];
    if (!prompt) return;
    await runChat(prompt, { effort: "deep" });
  };

  const onSend = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    await runChat(text);
  };

  const handleTestCaseSelect = (question: string, expectedAnswer?: string | null) => {
    devExpectedAnswersRef.current[question] = expectedAnswer ?? null;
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
    retryPromptsRef.current = {};
    setSessionId(null);
    setChatTitle("");
    setActiveCitation(null);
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
    try {
      const detail = await getChatSession(id);
      retryPromptsRef.current = {};
      setSessionId(detail.session.id);
      setChatTitle(detail.session.title || "");
      let lastQuestion = "";
      setMessages((detail.messages || []).map((message, index) => {
        if (message.role === "user") lastQuestion = message.content || "";
        const hasDevExpected = message.role === "assistant" && Object.prototype.hasOwnProperty.call(devExpectedAnswersRef.current, lastQuestion);
        return {
          id: `history-${message.id ?? index}`,
          role: message.role === "assistant" ? "assistant" : "user",
          text: message.content || "",
          citations: message.citations || [],
          confidence: message.metadata?.confidence,
          devExpectedAnswer: hasDevExpected ? devExpectedAnswersRef.current[lastQuestion] : undefined,
          route: message.metadata?.route,
          durationSeconds: typeof message.metadata?.duration_seconds === "number" ? message.metadata.duration_seconds : undefined,
          question: message.role === "assistant" ? lastQuestion : undefined,
        };
      }));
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

  return {
    messages,
    input,
    setInput,
    busy,
    statusLine,
    activeCitation,
    setActiveCitation,
    sessionId,
    chatTitle,
    sessions,
    deleteSessionId,
    setDeleteSessionId,
    deletingSession,
    composerRef,
    stopChat,
    onSend,
    onRetry,
    onDeeperSearch,
    handleTestCaseSelect,
    startNewChat,
    openChat,
    handleDeleteSession,
    handleClearChat,
    refreshSessions,
  };
}
