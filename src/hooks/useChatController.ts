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

  const runChat = async (text: string, options?: { displayText?: string; filters?: Record<string, any> }) => {
    const cleanText = text.trim();
    if (!cleanText || busy) return;
    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", text: options?.displayText || cleanText };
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
    let confidence: ConfidenceInfo | undefined;
    let clarification: ChatMessage["clarification"];
    let cancelled = false;
    try {
      for await (const event of streamChat({ message: cleanText, session_id: sessionId, filters: options?.filters, request_id: requestId }, controller.signal)) {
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
        if (event.type === "clarification") {
          clarification = {
            question: String(event.data.question || cleanText),
            candidates: Array.isArray(event.data.candidates) ? event.data.candidates : [],
          };
        }
        if (event.type === "sql") { setStatusLine("Calculating exact numbers..."); }
        if (event.type === "verification") {
          if (event.data?.stage && event.data.stage !== "skipped") setStatusLine("Checking your answer against the sources...");
        }
        if (event.type === "confidence") { confidence = event.data as ConfidenceInfo; }
        if (event.type === "done") {
          if (event.data?.session_id) setSessionId(event.data.session_id);
          if (event.data?.title) setChatTitle(String(event.data.title));
          if (event.data?.clarification_data && !clarification) {
            const data = event.data.clarification_data;
            clarification = {
              question: String(data.question || cleanText),
              candidates: Array.isArray(data.candidates) ? data.candidates : [],
            };
          }
          if (event.data?.cancelled) cancelled = true;
          if (!event.data?.cancelled) void refreshSessions();
        }
        const streaming = event.type !== "done" && !event.data?.cancelled;
        setMessages((current) => current.map((message) => message.id === assistantId ? { ...message, text: answer, thinking, citations, streaming, confidence, route: routeMeta, clarification } : message));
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

  const onSend = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    await runChat(text);
  };

  const onClarificationSelect = async (clarification: NonNullable<ChatMessage["clarification"]>, candidate: NonNullable<ChatMessage["clarification"]>["candidates"][number]) => {
    if (busy) return;
    await runChat(clarification.question, {
      displayText: `Use collection: ${candidate.label}`,
      filters: { dataset_id: candidate.dataset_id },
    });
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
      setMessages((detail.messages || []).map((message, index) => ({
        id: `history-${message.id ?? index}`,
        role: message.role === "assistant" ? "assistant" : "user",
        text: message.content || "",
        citations: message.citations || [],
        confidence: message.metadata?.confidence,
        route: message.metadata?.route,
        clarification: message.metadata?.clarification ? {
          question: String(message.metadata.clarification.question || ""),
          candidates: Array.isArray(message.metadata.clarification.candidates) ? message.metadata.clarification.candidates : [],
        } : undefined,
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
    onClarificationSelect,
    handleTestCaseSelect,
    startNewChat,
    openChat,
    handleDeleteSession,
    handleClearChat,
    refreshSessions,
  };
}
