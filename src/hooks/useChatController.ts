import { useEffect, useRef, useState } from "react";
import {
  cancelChat,
  deleteChatSession,
  getChatSession,
  getChatSessions,
  gradeDevTestCase,
  streamChat,
  type ChatSession,
  type Citation,
  type TestCase,
} from "../lib/api";
import {
  friendlyStatus,
  thoughtLine,
  type ActiveSource,
  type ChatMessage,
  type CitationContext,
  type ConfidenceInfo,
  type DevGrade,
  type RouteMeta,
} from "../lib/chat";

export function useChatController(backendOk: boolean) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [statusLine, setStatusLine] = useState("");
  const [activeCitation, setActiveCitation] = useState<ActiveSource | null>(null);
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [chatTitle, setChatTitle] = useState("");
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [deleteSessionId, setDeleteSessionId] = useState<number | null>(null);
  const [deletingSession, setDeletingSession] = useState(false);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const chatAbortRef = useRef<AbortController | null>(null);
  const chatRequestIdRef = useRef<string | null>(null);
  const devCasesRef = useRef<Record<string, TestCase>>({});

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

  const runChat = async (text: string, options?: { effort?: "standard" | "deep"; replaceAssistantId?: string }) => {
    const cleanText = text.trim();
    if (!cleanText || busy) return;
    const effort = options?.effort || "standard";
    const replaceTarget = options?.replaceAssistantId
      ? messages.find((message) => message.id === options.replaceAssistantId)
      : undefined;
    const replaceAssistantId = replaceTarget?.id;
    const replacePersistedId = replaceTarget?.persistedId;
    const devCase = devCasesRef.current[cleanText];
    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", text: cleanText };
    const assistantId = replaceAssistantId || crypto.randomUUID();
    if (replaceAssistantId) {
      setMessages((current) => current.map((message) => message.id === replaceAssistantId ? {
        ...message,
        text: "",
        citations: [],
        thinking: "",
        streaming: true,
        question: message.question || cleanText,
        confidence: undefined,
        route: undefined,
        durationSeconds: undefined,
        devGrade: undefined,
        failed: false,
        error: undefined,
      } : message));
    } else {
      setMessages((current) => [
        ...current,
        userMsg,
        {
          id: assistantId,
          role: "assistant",
          text: "",
          citations: [],
          thinking: "",
          streaming: true,
          question: cleanText,
          devCaseId: devCase?.id,
          devExpectedAnswer: devCase ? devCase.expected_answer ?? null : undefined,
        },
      ]);
    }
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
    let persistedId: number | undefined = replacePersistedId;
    let cancelled = false;
    let failed = false;
    let failureError = "";
    let devGrade: DevGrade | null | undefined;
    try {
      for await (const event of streamChat({ message: cleanText, session_id: sessionId, request_id: requestId, effort, replace_message_id: replacePersistedId }, controller.signal)) {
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
        if (event.type === "confidence") { confidence = event.data as ConfidenceInfo; }
        if (event.type === "done") {
          if (event.data?.session_id) setSessionId(event.data.session_id);
          if (event.data?.title) setChatTitle(String(event.data.title));
          if (typeof event.data?.duration_seconds === "number") durationSeconds = event.data.duration_seconds;
          if (typeof event.data?.assistant_message_id === "number") persistedId = event.data.assistant_message_id;
          if (event.data?.cancelled) cancelled = true;
          if (event.data?.ok === false && !event.data?.cancelled) {
            failed = true;
            failureError = String(event.data?.error || "The request failed.");
          }
          if (!event.data?.cancelled) void refreshSessions();
        }
        const streaming = event.type !== "done" && !event.data?.cancelled;
        setMessages((current) => current.map((message) => message.id === assistantId ? { ...message, persistedId: persistedId ?? message.persistedId, text: answer, thinking, citations, streaming, confidence, route: routeMeta, durationSeconds } : message));
      }
      if (!cancelled && !failed && devCase && answer.trim()) {
        try {
          const graded = await gradeDevTestCase(devCase.id, answer);
          devGrade = { correct: graded.correct, reason: graded.reason };
        } catch {
          devGrade = null;
        }
      }
    } catch (e: any) {
      if (e?.name === "AbortError" || controller.signal.aborted) {
        cancelled = true;
      } else {
        failed = true;
        failureError = String(e?.message || e || "The request failed.");
      }
    } finally {
      if (chatAbortRef.current === controller) {
        chatAbortRef.current = null;
        chatRequestIdRef.current = null;
      }
      if (!durationSeconds && !cancelled && !failed) {
        durationSeconds = Math.round((performance.now() - startedAt) / 100) / 10;
      }
      setBusy(false);
      setStatusLine("");
      setMessages((current) => current.map((message) => {
        if (message.id !== assistantId) return message;
        if (failed) {
          return { ...message, persistedId: persistedId ?? message.persistedId, text: "", streaming: false, failed: true, error: failureError };
        }
        return {
          ...message,
          persistedId: persistedId ?? message.persistedId,
          text: message.text || (cancelled ? "Stopped." : message.text),
          streaming: false,
          devGrade: devGrade ?? message.devGrade,
          durationSeconds: cancelled ? undefined : (durationSeconds ?? message.durationSeconds),
        };
      }));
    }
  };

  const onDeeperSearch = async (assistantId: string) => {
    if (busy) return;
    const target = messages.find((message) => message.id === assistantId);
    const prompt = target?.question;
    if (!prompt) return;
    await runChat(prompt, { effort: "deep", replaceAssistantId: assistantId });
  };

  const onSend = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    await runChat(text);
  };

  const handleTestCaseSelect = (testCase: TestCase) => {
    devCasesRef.current[testCase.question] = testCase;
    setInput(testCase.question);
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
      setSessionId(detail.session.id);
      setChatTitle(detail.session.title || "");
      let lastQuestion = "";
      const historyMessages: ChatMessage[] = (detail.messages || []).map((message, index) => {
        if (message.role === "user") lastQuestion = message.content || "";
        const devCase = message.role === "assistant" ? devCasesRef.current[lastQuestion] : undefined;
        return {
          id: `history-${message.id ?? index}`,
          persistedId: message.role === "assistant" && typeof message.id === "number" ? message.id : undefined,
          role: message.role === "assistant" ? "assistant" : "user",
          text: message.content || "",
          citations: message.citations || [],
          confidence: message.metadata?.confidence,
          devCaseId: devCase?.id,
          devExpectedAnswer: devCase ? devCase.expected_answer ?? null : undefined,
          route: message.metadata?.route,
          durationSeconds: typeof message.metadata?.duration_seconds === "number" ? message.metadata.duration_seconds : undefined,
          question: message.role === "assistant" ? lastQuestion : undefined,
        };
      });
      setMessages(historyMessages);
      for (const message of historyMessages) {
        if (message.role !== "assistant" || !message.devCaseId || !message.text.trim()) continue;
        try {
          const graded = await gradeDevTestCase(message.devCaseId, message.text);
          const grade: DevGrade = { correct: graded.correct, reason: graded.reason };
          setMessages((current) => current.map((item) => item.id === message.id ? { ...item, devGrade: grade } : item));
        } catch {
          /* dev grading is optional */
        }
      }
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

  const openCitation = (citation: Citation, context?: CitationContext) => {
    setActiveCitation({ citation, context });
  };

  const closeCitation = () => setActiveCitation(null);

  return {
    messages,
    input,
    setInput,
    busy,
    statusLine,
    activeCitation,
    openCitation,
    closeCitation,
    sessionId,
    chatTitle,
    sessions,
    deleteSessionId,
    setDeleteSessionId,
    deletingSession,
    composerRef,
    stopChat,
    onSend,
    onDeeperSearch,
    handleTestCaseSelect,
    startNewChat,
    openChat,
    handleDeleteSession,
    handleClearChat,
    refreshSessions,
  };
}
