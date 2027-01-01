import { useEffect, useRef } from "react";
import type { Citation } from "../../lib/api";
import { confidenceLabel, formatDuration, needsDeeperSearch, type ChatMessage } from "../../lib/chat";
import { CitationText } from "./CitationText";
import { LoaderIcon, MyFileCabiNetMark, RefreshIcon, cx } from "../ui";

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
              <div className="max-w-2xl rounded-2xl bg-raised px-4 py-2.5 text-[0.9375rem] leading-7 text-ink">
                <div className="whitespace-pre-wrap">{message.text}</div>
              </div>
            ) : (
              <div className="flex w-full max-w-3xl gap-3 pr-[12.5%]">
                <MyFileCabiNetMark className="mt-1 h-5 w-5 shrink-0 opacity-80" />
                <div className="min-w-0 flex-1">
                  <div>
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
                    ) : message.streaming && !message.text ? (
                      <div className="flex min-w-0 items-center gap-2 py-0.5 text-sm text-muted" aria-live="polite">
                        <LoaderIcon className="h-4 w-4 shrink-0 animate-spin" />
                        <span className="min-w-0 truncate">{message.id === lastMessageId && statusLine ? statusLine : "Thinking..."}</span>
                      </div>
                    ) : (
                      <CitationText text={message.text || (message.streaming ? "..." : "")} citations={message.citations || []} onOpen={onOpenCitation} />
                    )}
                    {!message.failed && (message.confidence || typeof message.durationSeconds === "number") ? (
                      <div className="mt-2 flex flex-nowrap items-center gap-2 overflow-x-auto">
                        {message.confidence ? (
                          <div
                            className="inline-flex h-6 shrink-0 items-center whitespace-nowrap rounded border border-line px-2 font-mono text-[0.625rem] leading-none text-muted"
                            title={devMode && message.devExpectedAnswer ? message.devExpectedAnswer : undefined}
                          >
                            {confidenceLabel(message.confidence)}
                          </div>
                        ) : null}
                        {typeof message.durationSeconds === "number" ? (
                          <span
                            className="inline-flex h-6 shrink-0 items-center whitespace-nowrap font-mono text-[0.625rem] leading-none text-muted"
                            title="Time to answer"
                          >
                            {formatDuration(message.durationSeconds)}
                          </span>
                        ) : null}
                      </div>
                    ) : null}
                  </div>
                  {!message.failed && !busy && !message.streaming && needsDeeperSearch(message.confidence) ? (
                    <div className="mt-1.5 flex justify-end">
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onDeeperSearch(message.id)}
                        title={message.route?.intent === "TABULAR_ANALYTICS" ? "Try Again" : "Search Again"}
                        aria-label={message.route?.intent === "TABULAR_ANALYTICS" ? "Try Again" : "Search Again"}
                        className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded border border-line bg-surface text-muted transition-colors hover:bg-raised hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <RefreshIcon className="h-3 w-3" />
                      </button>
                    </div>
                  ) : null}
                </div>
              </div>
            )}
          </div>
        ))}
        <div ref={endRef} />
      </div>
    </div>
  );
}
