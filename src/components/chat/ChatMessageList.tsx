import { useEffect, useRef } from "react";
import type { Citation } from "../../lib/api";
import { confidenceLabel, formatDuration, needsDeeperSearch, type ChatMessage } from "../../lib/chat";
import { CitationText } from "./CitationText";
import { LoaderIcon, MyFileCabiNetMark, cx } from "../ui";

type Props = {
  messages: ChatMessage[];
  busy: boolean;
  statusLine: string;
  devMode: boolean;
  onOpenCitation: (citation: Citation) => void;
  onRetry: (assistantMessageId: string) => void;
  onDeeperSearch: (assistantMessageId: string) => void;
};

export function ChatMessageList({ messages, busy, statusLine, devMode, onOpenCitation, onRetry, onDeeperSearch }: Props) {
  const lastMessageId = messages.length ? messages[messages.length - 1]?.id : undefined;
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, statusLine]);

  return (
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
                      {message.route.thinking_level
                        ? ` · thinking: ${message.route.thinking_level}`
                        : message.route.thinking_enabled
                          ? " · thinking"
                          : ""}
                    </div>
                  ) : null}
                  {message.failed ? (
                    <div className="mt-1 flex flex-wrap items-center gap-3 rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink">
                      <span className="min-w-0 flex-1 break-words">{message.error || "The request failed. You can retry."}</span>
                      {message.id === lastMessageId ? (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => onRetry(message.id)}
                          className="shrink-0 rounded-md border border-line bg-raised px-2.5 py-1 text-xs text-ink transition-colors hover:bg-surface disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          Retry
                        </button>
                      ) : null}
                    </div>
                  ) : (
                    <CitationText text={message.text || (message.streaming ? "..." : "")} citations={message.citations || []} onOpen={onOpenCitation} />
                  )}
                  {!message.failed && (message.confidence || typeof message.durationSeconds === "number") ? (
                    <div className="mt-2 flex w-full flex-nowrap items-center gap-2 overflow-x-auto">
                      {message.confidence ? (
                        <div
                          className="inline-flex shrink-0 items-center rounded border border-line px-2 py-0.5 font-mono text-[10px] text-muted"
                          title={devMode && message.devExpectedAnswer ? message.devExpectedAnswer : undefined}
                        >
                          {confidenceLabel(message.confidence)}
                        </div>
                      ) : null}
                      {typeof message.durationSeconds === "number" ? (
                        <span
                          className="shrink-0 whitespace-nowrap font-mono text-[10px] text-muted"
                          title="Time to answer"
                        >
                          {formatDuration(message.durationSeconds)}
                        </span>
                      ) : null}
                      {!busy && !message.streaming && needsDeeperSearch(message.confidence) ? (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => onDeeperSearch(message.id)}
                          title="Run this question again with deeper search and more thinking"
                          className="ml-auto inline-flex shrink-0 items-center whitespace-nowrap rounded border border-line px-2 py-0.5 font-mono text-[10px] text-muted transition-colors hover:bg-raised hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          {message.route?.intent === "TABULAR_ANALYTICS" ? "Try Again" : "Search Again"}
                        </button>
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
        <div ref={endRef} />
      </div>
    </div>
  );
}
