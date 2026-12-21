import { useEffect, useRef } from "react";
import type { Citation } from "../../lib/api";
import { confidenceLabel, confidenceTooltip, type ChatMessage, type ClarificationInfo } from "../../lib/chat";
import type { ClarificationCandidate } from "../../lib/api";
import { CitationText } from "./CitationText";
import { LoaderIcon, MyFileCabiNetMark, cx } from "../ui";

type Props = {
  messages: ChatMessage[];
  busy: boolean;
  statusLine: string;
  devMode: boolean;
  onOpenCitation: (citation: Citation) => void;
  onClarify: (clarification: ClarificationInfo, candidate: ClarificationCandidate) => void;
};

export function ChatMessageList({ messages, busy, statusLine, devMode, onOpenCitation, onClarify }: Props) {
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
                  {message.clarification && !message.streaming ? (
                    <div className="mt-3 space-y-2">
                      {(message.clarification.candidates || []).map((candidate) => (
                        <button
                          key={candidate.dataset_id}
                          type="button"
                          disabled={busy}
                          title={candidate.dataset_root || candidate.label}
                          onClick={() => onClarify(message.clarification!, candidate)}
                          className="block w-full rounded-lg border border-line bg-surface px-3 py-2 text-left transition-colors hover:border-muted disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          <div className="text-sm text-ink">{candidate.label}</div>
                          {candidate.description ? (
                            <div className="mt-0.5 break-words font-mono text-[10px] leading-4 text-muted">{candidate.description}</div>
                          ) : null}
                        </button>
                      ))}
                    </div>
                  ) : null}
                  {message.confidence ? (
                    <div className="mt-2 flex flex-wrap items-center gap-2">
                      <div
                        className="inline-flex items-center rounded border border-line px-2 py-0.5 font-mono text-[10px] text-muted"
                        title={confidenceTooltip(message.confidence)}
                      >
                        {confidenceLabel(message.confidence)}
                      </div>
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
