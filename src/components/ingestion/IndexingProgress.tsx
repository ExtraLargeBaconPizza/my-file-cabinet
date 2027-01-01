import { baseName } from "../../lib/constants";
import type { IngestionProgress } from "../../lib/api";
import { describeProgress, isProgressActive } from "../../lib/ingestionProgress";
import { IconButton, LoaderIcon, PauseIcon, PlayIcon, SquareIcon, XIcon } from "../ui";

type Props = {
  progress: IngestionProgress | null;
  onPause?: () => void | Promise<void>;
  onResume?: () => void | Promise<void>;
  onCancel?: () => void | Promise<void>;
  alwaysShow?: boolean;
  stale?: boolean;
  embedded?: boolean;
};

export function IndexingProgress({ progress, onPause, onResume, onCancel, alwaysShow = false, stale = false, embedded = false }: Props) {
  const status = progress?.status || "idle";
  const active = isProgressActive(progress);

  if (!active && !alwaysShow) return null;

  const info = describeProgress(progress);
  const folderName = progress?.active_folder && !progress?.active_files?.length ? baseName(progress.active_folder) : null;
  const indeterminate = info.indeterminate && status === "indexing";
  const percent = Math.min(100, Math.max(0, Number(info.percent ?? 0)));

  return (
    <div className={embedded ? "" : "rounded-xl border border-line bg-surface p-3"} aria-live="polite">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2 text-xs">
          {status === "indexing" ? <LoaderIcon className="h-3.5 w-3.5 shrink-0 animate-spin text-muted" aria-hidden="true" /> : null}
          <span className="shrink-0 font-medium text-ink">{info.label}</span>
          {folderName ? <span className="truncate text-muted" title={progress?.active_folder || undefined}>{folderName}</span> : null}
        </div>
        <div className="flex shrink-0 items-center gap-0.5">
          {status === "indexing" && onPause ? (
            <IconButton size="sm" onClick={() => void onPause()} aria-label="Pause processing" title="Pause">
              <PauseIcon className="h-3.5 w-3.5" />
            </IconButton>
          ) : null}
          {status === "paused" && onResume ? (
            <IconButton size="sm" onClick={() => void onResume()} aria-label="Resume processing" title="Resume">
              <PlayIcon className="h-3.5 w-3.5" />
            </IconButton>
          ) : null}
          {active && onCancel ? (
            <IconButton size="sm" onClick={() => void onCancel()} aria-label="Stop processing" title="Stop">
              {status === "error" || status === "paused" ? <XIcon className="h-3.5 w-3.5" /> : <SquareIcon className="h-3.5 w-3.5" />}
            </IconButton>
          ) : null}
        </div>
      </div>

      <div
        className="mt-2.5 h-1 w-full overflow-hidden rounded-full bg-line"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={info.percent !== null ? Math.round(percent) : undefined}
        aria-label={info.label}
      >
        {indeterminate ? (
          <div className="progress-indeterminate h-full w-1/3 rounded-full bg-brand" />
        ) : (
          <div className="h-full rounded-full bg-brand transition-[width] duration-300 ease-out" style={{ width: `${percent}%` }} />
        )}
      </div>

      <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-muted">
        <span className="min-w-0 truncate">{info.detail}</span>
        <span className="shrink-0">{info.meta}</span>
      </div>

      {info.activeFile && status === "indexing" ? (
        <div className="mt-1 truncate text-[11px] text-muted" title={info.activeFile}>
          Working on {info.activeFile}{info.activeStage ? ` — ${info.activeStage}` : ""}
        </div>
      ) : null}

      {stale && active && status !== "error" ? (
        <div className="mt-1 text-[11px] text-ink">
          Connection interrupted. Reconnecting...
        </div>
      ) : null}
    </div>
  );
}
