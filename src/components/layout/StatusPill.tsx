import type { IngestionProgress } from "../../lib/api";
import { describeProgress } from "../../lib/ingestionProgress";
import { AlertIcon, IconButton, LoaderIcon, PauseIcon, PlayIcon } from "../ui";

type Props = {
  progress: IngestionProgress | null;
  onOpen?: () => void;
  onPause?: () => void | Promise<void>;
  onResume?: () => void | Promise<void>;
};

export function StatusPill({ progress, onOpen, onPause, onResume }: Props) {
  const status = progress?.status || "idle";
  const info = describeProgress(progress);

  if (status === "indexing") {
    return (
      <div className="inline-flex max-w-full items-center gap-1 rounded-full border border-line bg-surface py-0.5 pl-2.5 pr-1 text-[11px] text-muted">
        <button type="button" onClick={onOpen} className="inline-flex min-w-0 items-center gap-1.5 transition-colors hover:text-ink" title="Processing progress">
          <LoaderIcon className="h-3 w-3 shrink-0 animate-spin" />
          <span className="truncate">{info.compact}</span>
        </button>
        {onPause ? (
          <IconButton size="sm" className="h-6 w-6 rounded-full" onClick={(event) => { event.stopPropagation(); void onPause(); }} aria-label="Pause processing" title="Pause">
            <PauseIcon className="h-3 w-3" />
          </IconButton>
        ) : null}
      </div>
    );
  }

  if (status === "paused") {
    return (
      <div className="inline-flex max-w-full items-center gap-1 rounded-full border border-line bg-surface py-0.5 pl-2.5 pr-1 text-[11px] text-muted">
        <button type="button" onClick={onOpen} className="inline-flex min-w-0 items-center gap-1.5 transition-colors hover:text-ink" title="Processing progress">
          <PauseIcon className="h-3 w-3 shrink-0" />
          <span className="truncate">{info.compact}</span>
        </button>
        {onResume ? (
          <IconButton size="sm" className="h-6 w-6 rounded-full" onClick={(event) => { event.stopPropagation(); void onResume(); }} aria-label="Resume processing" title="Resume">
            <PlayIcon className="h-3 w-3" />
          </IconButton>
        ) : null}
      </div>
    );
  }

  if (status === "error") {
    return (
      <button
        type="button"
        onClick={onOpen}
        className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1 text-[11px] text-muted transition-colors hover:bg-hover hover:text-ink"
        title="Some files need attention"
      >
        <AlertIcon className="h-3 w-3 shrink-0" />
        <span>Needs attention</span>
      </button>
    );
  }

  return (
    <button
      type="button"
      onClick={onOpen}
      className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1 text-[11px] text-muted transition-colors hover:bg-hover hover:text-ink"
      title="Processing status"
    >
      <span className="h-1.5 w-1.5 rounded-full bg-brand" aria-hidden="true" />
      <span>Ready</span>
    </button>
  );
}
