import type { RefObject } from "react";
import { ArrowRightIcon, IconButton, SquareIcon } from "../ui";

type Props = {
  input: string;
  onInputChange: (value: string) => void;
  onSend: () => void | Promise<void>;
  busy: boolean;
  onStop: () => void;
  textareaRef?: RefObject<HTMLTextAreaElement>;
};

export function ChatComposer({ input, onInputChange, onSend, busy, onStop, textareaRef }: Props) {
  return (
    <div className="rounded-3xl border border-line bg-panel p-3 transition-colors focus-within:border-subtle">
      <textarea
        ref={textareaRef}
        value={input}
        onChange={(event) => onInputChange(event.target.value)}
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
            onClick={onStop}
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
}
