import { useEffect, useRef } from "react";
import type { Citation } from "../../lib/api";
import { confidenceLabel, confidenceTooltip, type ChatMessage } from "../../lib/chat";
import { CitationText } from "./CitationText";
import { LoaderIcon, MyFileCabiNetMark, cx } from "../ui";

type Props = {
  messages: ChatMessage[];
  busy: boolean;
  statusLine: string;
  devMode: boolean;
  onOpenCitation: (citation: Citation) => void;
};

export function ChatMessageList({ messages, busy, statusLine, devMode, onOpenCitation }: Props) {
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
                      {message.route.thinking_enabled ? " · thinking" : ""}
                    </div>
                  ) : null}
                  <CitationText text={message.text || (message.streaming ? "..." : "")} citations={message.citations || []} onOpen={onOpenCitation} />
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
        <div ref={endRef} />
      </div>
    </div>
  );
}
