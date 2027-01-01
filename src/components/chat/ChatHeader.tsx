import type { IngestionProgress } from "../../lib/api";
import { StatusPill } from "../layout/StatusPill";

type Props = {
  chatTitle: string;
  indexingProgress: IngestionProgress | null;
  onPauseIndexing: () => void;
  onResumeIndexing: () => void;
};

export function ChatHeader({ chatTitle, indexingProgress, onPauseIndexing, onResumeIndexing }: Props) {
  return (
    <header className="relative flex h-12 shrink-0 items-center justify-between gap-3 border-b border-line bg-surface px-4">
      <div className="min-w-0 flex-1 truncate text-sm font-medium text-ink">{chatTitle || "New chat"}</div>
      <div className="flex shrink-0 items-center gap-2">
        <StatusPill
          progress={indexingProgress}
          onPause={onPauseIndexing}
          onResume={onResumeIndexing}
        />
      </div>
    </header>
  );
}
