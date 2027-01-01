import { useState } from "react";
import type { Folder, IngestionProgress } from "../../lib/api";
import { pickFolders } from "../../lib/pickers";
import { folderLabel } from "../../lib/constants";
import { Button, ConfirmDialog, FolderIcon, FolderPlusIcon, IconButton, LoaderIcon, RefreshIcon, TrashIcon } from "../ui";
import { IndexingProgress } from "../ingestion/IndexingProgress";
import { isProgressActive } from "../../lib/ingestionProgress";

type Props = {
  folders: Folder[];
  onAdd: (paths: string[]) => void | Promise<void>;
  onRemove: (id: number) => void | Promise<void>;
  onRetry?: (id: number) => void | Promise<void>;
  onRetryFailed?: (id: number) => void | Promise<void>;
  busy?: boolean;
  removingId?: number | null;
  retryingId?: number | null;
  error?: string | null;
  activeFolder?: string | null;
  indexingStatus?: string | null;
  progress?: IngestionProgress | null;
  progressStale?: boolean;
  onPause?: () => void | Promise<void>;
  onResume?: () => void | Promise<void>;
  onCancel?: () => void | Promise<void>;
};

const REMOVE_CONFIRM = "Remove this folder and its processed data?";

function norm(path?: string | null): string {
  return String(path || "").replace(/^\\\\\?\\/, "").replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();
}

export function FolderList({ folders, onAdd, onRemove, onRetry, onRetryFailed, busy = false, removingId = null, retryingId = null, error = null, activeFolder = null, indexingStatus = null, progress = null, progressStale = false, onPause, onResume, onCancel }: Props) {
  const [picking, setPicking] = useState(false);
  const [confirmRemoveId, setConfirmRemoveId] = useState<number | null>(null);
  const [confirmRescanId, setConfirmRescanId] = useState<number | null>(null);
  const uniqueFolders = Array.from(new Map(folders.map((f) => [norm(f.path) || String(f.id), f])).values());

  const handleAdd = async () => {
    if (busy || picking) return;
    setPicking(true);
    try {
      const paths = await pickFolders();
      if (paths.length) await onAdd(paths);
    } finally {
      setPicking(false);
    }
  };

  const handleRemove = async () => {
    const id = confirmRemoveId;
    if (id == null || busy) return;
    await onRemove(id);
    setConfirmRemoveId(null);
  };

  const handleConfirmRescan = async () => {
    const id = confirmRescanId;
    if (id == null || busy || retryingId === id) return;
    const target = folders.find((folder) => folder.id === id);
    setConfirmRescanId(null);
    if (target?.status === "error" && onRetryFailed) await onRetryFailed(id);
    else if (onRetry) await onRetry(id);
  };

  const hasActiveIndexing = indexingStatus === "indexing" || indexingStatus === "paused";
  const showProgress = isProgressActive(progress);
  const hasScopedProgress = Boolean(progress && (progress.run_active !== undefined || progress.single_folder !== undefined));
  const inlineFolderPath = progress?.single_folder || (!hasScopedProgress ? progress?.active_folder || "" : "");
  const inlineFolder = showProgress && progress && inlineFolderPath
    ? uniqueFolders.find((folder) => norm(inlineFolderPath) === norm(folder.path)) || null
    : null;
  const showTopProgress = showProgress && !inlineFolder;
  const rescanTarget = confirmRescanId !== null ? folders.find((folder) => folder.id === confirmRescanId) || null : null;
  const rescanRetriesFailed = Boolean(rescanTarget?.status === "error" && onRetryFailed);
  const rescanTargetLabel = rescanTarget ? folderLabel(rescanTarget.path).name || rescanTarget.path : "this folder";

  return (
    <div>
      <Button variant="secondary" className="w-full" onClick={() => void handleAdd()} disabled={busy || picking}>
        {picking || busy ? <LoaderIcon className="animate-spin" /> : <FolderPlusIcon />}
        {picking ? "Choosing..." : busy ? "Adding..." : "Add folder"}
      </Button>

      <div className="mt-3 space-y-2">
        {showTopProgress && progress ? (
          <IndexingProgress progress={progress} stale={progressStale} onPause={onPause} onResume={onResume} onCancel={onCancel} />
        ) : null}
        {uniqueFolders.length === 0 ? (
          <div className="rounded-xl border border-dashed border-line px-3 py-4 text-center text-xs text-muted">No folders yet</div>
        ) : uniqueFolders.map((folder) => {
          const matchesActive = hasActiveIndexing && Boolean(activeFolder) && norm(activeFolder) === norm(folder.path);
          const inline = Boolean(inlineFolder && inlineFolder.id === folder.id && progress);
          const paused = folder.status === "paused" || (matchesActive && indexingStatus === "paused");
          const errored = folder.status === "error";
          const warned = folder.status === "warning";
          const empty = (folder.file_count ?? 0) === 0;
          const { name: folderName, parent: folderParent } = folderLabel(folder.path);
          const statusLabel = errored ? "Error" : warned ? "Partly read" : paused ? "Paused" : matchesActive ? "Processing" : empty ? "Empty" : "Ready";
          return (
            <div key={folder.id} className="rounded-xl border border-line bg-surface">
              <div className="flex items-center gap-3 px-3 py-2.5">
              <FolderIcon className="h-4 w-4 shrink-0 text-muted" />
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm text-ink" title={folder.path}>{folderName}</div>
                <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-muted">
                  {folderParent ? (
                    <>
                      <span className="truncate">{folderParent}</span>
                      <span>·</span>
                    </>
                  ) : null}
                  <span>{folder.file_count ?? 0} files</span>
                  <span>·</span>
                  <span className={errored || warned || matchesActive || paused ? "text-ink" : ""}>{statusLabel}</span>
                </div>
                {errored && folder.last_error ? (
                  <div className="mt-1 break-words text-[11px] leading-4 text-muted" title={folder.last_error}>
                    {folder.error_count ? `${folder.error_count} file${folder.error_count === 1 ? "" : "s"} failed: ` : ""}{folder.last_error}
                  </div>
                ) : null}
              </div>
              <div className="flex shrink-0 items-center gap-0.5">
                {onRetry && !inline ? (
                  <IconButton
                    size="sm"
                    aria-label={`${errored && onRetryFailed ? "Retry failed files in" : "Rescan"} ${folder.path}`}
                    title={errored && onRetryFailed ? "Retry failed files" : "Rescan Folder"}
                    onClick={() => setConfirmRescanId(folder.id)}
                    disabled={busy || retryingId === folder.id}
                  >
                    {retryingId === folder.id ? <LoaderIcon className="h-3.5 w-3.5 animate-spin" /> : <RefreshIcon className="h-3.5 w-3.5" />}
                  </IconButton>
                ) : null}
                <IconButton
                  size="sm"
                  aria-label={`Remove ${folder.path}`}
                  title="Remove"
                  onClick={() => setConfirmRemoveId(folder.id)}
                  disabled={busy || removingId === folder.id}
                >
                  {removingId === folder.id ? <LoaderIcon className="h-3.5 w-3.5 animate-spin" /> : <TrashIcon className="h-3.5 w-3.5" />}
                </IconButton>
              </div>
              </div>
              {inline && progress ? (
                <div className="border-t border-line px-3 pb-3 pt-2.5">
                  <IndexingProgress
                    embedded
                    progress={progress}
                    stale={progressStale}
                    onPause={onPause}
                    onResume={onResume}
                    onCancel={onCancel}
                  />
                </div>
              ) : null}
            </div>
          );
        })}
      </div>

      {error ? <div className="mt-3 break-words text-xs leading-5 text-ink">{error}</div> : null}

      <ConfirmDialog
        open={confirmRescanId !== null}
        title={rescanRetriesFailed ? "Retry failed files" : "Rescan folder"}
        message={rescanRetriesFailed
          ? `Try processing the failed files in ${rescanTargetLabel} again?`
          : `Recheck every file in ${rescanTargetLabel} and update anything that changed?`}
        confirmLabel={rescanRetriesFailed ? "Retry" : "Rescan"}
        busy={false}
        icon={<RefreshIcon />}
        onConfirm={handleConfirmRescan}
        onCancel={() => setConfirmRescanId(null)}
      />

      <ConfirmDialog
        open={confirmRemoveId !== null}
        title="Remove folder"
        message={REMOVE_CONFIRM}
        confirmLabel="Remove"
        busy={busy}
        onConfirm={handleRemove}
        onCancel={() => setConfirmRemoveId(null)}
      />
    </div>
  );
}
