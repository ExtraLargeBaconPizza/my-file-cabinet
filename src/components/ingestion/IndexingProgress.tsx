import { baseName } from "../../lib/constants";
import type { IngestionProgress } from "../../lib/api";
import { IconButton, PauseIcon, PlayIcon, SquareIcon, XIcon } from "../ui";

type Props = {
  progress: IngestionProgress | null;
  onPause?: () => void | Promise<void>;
  onResume?: () => void | Promise<void>;
  onCancel?: () => void | Promise<void>;
  alwaysShow?: boolean;
};

function formatClock(seconds?: number | null): string {
  const total = Math.max(0, Math.floor(Number(seconds || 0)));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

export function IndexingProgress({ progress, onPause, onResume, onCancel, alwaysShow = false }: Props) {
  const status = progress?.status || "idle";
  const active = status === "indexing" || status === "paused" || status === "error";
  if (!active && !alwaysShow) return null;

  const total = progress?.total_files || 0;
  const processed = progress?.processed_files || 0;
  const percent = Math.min(100, Math.max(0, Number(progress?.percent || 0)));
  const current = progress?.current_file ? baseName(progress.current_file) : null;
  const folderName = progress?.active_folder ? baseName(progress.active_folder) : null;
  const eta = progress?.eta_seconds || 0;
  const scanning = progress?.phase === "scanning";
  const discovering = progress?.phase === "discovering";
  const scanningKnown = scanning && total > 0;

  const label = status === "indexing" ? "Processing Folder" : status === "paused" ? "Paused" : status === "error" ? "Needs attention" : "Waiting";
  const lastWarning = progress?.warnings?.length ? progress.warnings[progress.warnings.length - 1] : null;
  const detail = status === "error"
    ? (lastWarning || "Some files could not be processed")
    : discovering
      ? total > 0
        ? `${total} files found...`
        : "Finding documents..."
      : scanning
        ? scanningKnown
          ? `${processed} of ${total} files`
          : "Finding documents..."
        : current && status === "indexing"
          ? current
          : `${processed} of ${total} files`;
  const meta = status === "indexing"
    ? discovering || (scanning && !scanningKnown)
      ? "Scanning..."
      : `${Math.round(percent)}% \u2022 ${formatClock(eta)} left`
    : `${Math.round(percent)}%`;

  return (
    <div className="rounded-xl border border-line bg-surface p-3" aria-live="polite">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2 text-xs">
          <span className="shrink-0 font-medium text-ink">{label}</span>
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

      <div className="mt-2.5 h-1 w-full overflow-hidden rounded-full bg-line" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(percent)}>
        <div className="h-full rounded-full bg-brand transition-[width] duration-300 ease-out" style={{ width: `${percent}%` }} />
      </div>

      <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-muted">
        <span className="min-w-0 truncate">{detail}</span>
        <span className="shrink-0">{meta}</span>
      </div>
    </div>
  );
}
