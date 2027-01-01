import type { RefObject } from "react";
import { ArrowRightIcon, IconButton, SquareIcon } from "../ui";

type Props = {
  input: string;
  onInputChange: (value: string) => void;
  onSend: () => void | Promise<void>;
  busy: boolean;
  onStop: () => void;
  disabled?: boolean;
  disabledReason?: string;
  textareaRef?: RefObject<HTMLTextAreaElement>;
};

export function ChatComposer({ input, onInputChange, onSend, busy, onStop, disabled = false, disabledReason, textareaRef }: Props) {
  const blockedReason = disabled ? (disabledReason || "Please wait while indexing finishes...") : undefined;
  const sendDisabled = disabled || !input.trim();
  const sendDisabledReason = disabled ? blockedReason : !input.trim() ? "Type a question to send" : undefined;
  return (
    <div
      title={blockedReason}
      className={disabled ? "flex items-stretch gap-2 rounded-3xl border border-line bg-panel p-3 opacity-70" : "flex items-stretch gap-2 rounded-3xl border border-line bg-panel p-3 transition-colors focus-within:border-subtle"}
    >
      <textarea
        ref={textareaRef}
        value={input}
        disabled={disabled}
        onChange={(event) => onInputChange(event.target.value)}
        onKeyDown={(event) => {
          if (disabled) return;
          if (event.key === "Enter" && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            void onSend();
          }
        }}
        placeholder={disabled ? (disabledReason || "Please wait while indexing finishes...") : "Ask a question about your connected files..."}
        rows={3}
        autoFocus={!disabled}
        aria-label="Ask a question about your connected files"
        className="h-full max-h-56 min-h-[84px] min-w-0 flex-1 resize-none bg-transparent px-2 py-1 text-sm leading-6 text-ink outline-none placeholder:text-muted disabled:cursor-not-allowed"
      />
      <div className="flex shrink-0 items-end">
        {busy ? (
          <IconButton
            variant="primary"
            onClick={onStop}
            aria-label="Stop generating"
            title="Stop generating"
            className="h-9 w-9 rounded-full"
          >
            <SquareIcon className="h-4 w-4 fill-current" />
          </IconButton>
        ) : (
          <span
            title={sendDisabledReason}
            className={sendDisabled ? "inline-flex cursor-not-allowed rounded-full" : "inline-flex"}
          >
            <IconButton
              variant="primary"
              onClick={() => void onSend()}
              disabled={sendDisabled}
              aria-label="Send"
              title={sendDisabledReason || "Send"}
              className={`h-9 w-9 rounded-full${sendDisabled ? " pointer-events-none" : ""}`}
            >
              <ArrowRightIcon className="h-4 w-4" />
            </IconButton>
          </span>
        )}
      </div>
    </div>
  );
}
