import { useEffect, useState } from "react";
import { baseName } from "../../lib/constants";
import type { IngestionProgress } from "../../lib/api";
import { describeProgress, formatElapsed, isProgressActive } from "../../lib/ingestionProgress";
import { IconButton, PauseIcon, PlayIcon, SquareIcon, XIcon } from "../ui";

type Props = {
  progress: IngestionProgress | null;
  onPause?: () => void | Promise<void>;
  onResume?: () => void | Promise<void>;
  onCancel?: () => void | Promise<void>;
  alwaysShow?: boolean;
  stale?: boolean;
};

export function IndexingProgress({ progress, onPause, onResume, onCancel, alwaysShow = false, stale = false }: Props) {
  const [now, setNow] = useState(() => Date.now());
  const status = progress?.status || "idle";
  const active = isProgressActive(progress);
  useEffect(() => {
    if (!active || status === "paused" || status === "error") return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [active, status]);

  if (!active && !alwaysShow) return null;

  const info = describeProgress(progress, now);
  const folderName = progress?.active_folder && !progress?.active_files?.length ? baseName(progress.active_folder) : null;
  const indeterminate = info.indeterminate && status === "indexing";
  const percent = Math.min(100, Math.max(0, Number(info.percent ?? 0)));
  const elapsed = Math.max(0, Number(progress?.elapsed_seconds || 0) + (progress?.receivedAt ? (now - progress.receivedAt) / 1000 : 0));
  const quietSeconds = progress?.receivedAt ? Math.max(0, Math.floor((now - progress.receivedAt) / 1000)) : 0;
  const meta = status === "indexing"
    ? `${info.percent !== null ? `${Math.round(percent)}% \u2022 ` : ""}${formatElapsed(status === "indexing" ? elapsed : Number(progress?.elapsed_seconds || 0))} elapsed`
    : info.meta;

  return (
    <div className="rounded-xl border border-line bg-surface p-3" aria-live="polite">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2 text-xs">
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
        <span className="shrink-0">{meta}</span>
      </div>

      {info.activeFile && status === "indexing" ? (
        <div className="mt-1 truncate text-[11px] text-muted" title={info.activeFile}>Working on {info.activeFile}</div>
      ) : null}

      {stale && active && status !== "error" ? (
        <div className="mt-1 text-[11px] text-ink">
          Connection interrupted. {quietSeconds > 0 ? `No update for ${quietSeconds}s. ` : ""}Reconnecting...
        </div>
      ) : null}
    </div>
  );
}
