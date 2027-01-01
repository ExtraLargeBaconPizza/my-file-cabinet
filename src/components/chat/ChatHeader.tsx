import { useState } from "react";
import type { Folder, IngestionProgress } from "../../lib/api";
import { folderLabel } from "../../lib/constants";
import { IndexingProgress } from "../ingestion/IndexingProgress";
import { StatusPill } from "../layout/StatusPill";
import { IconButton, XIcon } from "../ui";

type Props = {
  chatTitle: string;
  busy: boolean;
  statusLine: string;
  indexingProgress: IngestionProgress | null;
  progressStale?: boolean;
  folders: Folder[];
  onPauseIndexing: () => void;
  onResumeIndexing: () => void;
  onCancelIndexing: () => void;
};

export function ChatHeader({
  chatTitle,
  busy,
  statusLine,
  indexingProgress,
  progressStale = false,
  folders,
  onPauseIndexing,
  onResumeIndexing,
  onCancelIndexing,
}: Props) {
  const [progressOpen, setProgressOpen] = useState(false);

  return (
    <header className="relative flex h-12 shrink-0 items-center justify-between gap-3 border-b border-line bg-surface px-4">
      <div className="min-w-0 flex-1 truncate text-sm font-medium text-ink">{chatTitle || "New chat"}</div>
      <div className="flex shrink-0 items-center gap-2">
        {busy && statusLine ? <span className="hidden max-w-[280px] truncate text-xs text-muted sm:inline">{statusLine}</span> : null}
        <StatusPill
          progress={indexingProgress}
          onOpen={() => setProgressOpen((open) => !open)}
          onPause={onPauseIndexing}
          onResume={onResumeIndexing}
        />
      </div>
      {progressOpen ? (
        <div className="absolute right-4 top-[calc(100%+8px)] z-40 w-[340px] max-w-[calc(100vw-2rem)] overflow-hidden rounded-2xl border border-line bg-panel shadow-2xl">
          <div className="flex items-center justify-between border-b border-line px-3.5 py-2.5">
            <span className="text-xs font-medium text-ink">Overview</span>
            <IconButton size="sm" onClick={() => setProgressOpen(false)} aria-label="Close">
              <XIcon className="h-3.5 w-3.5" />
            </IconButton>
          </div>
          <div className="scrollbar-thin max-h-[420px] space-y-3 overflow-auto p-3">
            <div>
              <div className="flex items-center justify-between px-1 text-[11px] font-medium text-muted">
                <span>Ingested folders</span>
                <span>{folders.reduce((sum, folder) => sum + (folder.file_count ?? 0), 0)} files</span>
              </div>
              {folders.length > 0 ? (
                <div className="mt-1.5 space-y-1.5">
                  {folders.map((folder) => {
                    const { name: folderName, parent: folderParent } = folderLabel(folder.path);
                    const statusText = folder.status === "error"
                      ? "Needs attention"
                      : folder.status === "warning"
                        ? "Partly read"
                        : folder.status === "paused"
                          ? "Paused"
                          : folder.status === "indexing"
                            ? "Processing"
                            : (folder.file_count ?? 0) === 0
                              ? "Empty"
                              : "Ready";
                    return (
                      <div key={folder.id} className="rounded-xl border border-line bg-surface px-3 py-2">
                        <div className="truncate text-xs text-ink" title={folder.path}>{folderName}</div>
                        <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-muted">
                          {folderParent ? (
                            <>
                              <span className="truncate">{folderParent}</span>
                              <span>·</span>
                            </>
                          ) : null}
                          <span>{folder.indexed_count ?? 0} of {folder.file_count ?? 0} files</span>
                          <span>·</span>
                          <span className={folder.status === "error" || folder.status === "warning" || folder.status === "indexing" ? "text-ink" : ""}>{statusText}</span>
                        </div>
                        {folder.status === "error" && folder.last_error ? (
                          <div className="mt-1 break-words text-[11px] leading-4 text-muted" title={folder.last_error}>
                            {folder.error_count ? `${folder.error_count} file${folder.error_count === 1 ? "" : "s"} failed: ` : ""}{folder.last_error}
                          </div>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="mt-1.5 rounded-xl border border-dashed border-line px-3 py-3 text-center text-xs text-muted">No folders added yet</div>
              )}
            </div>
            {indexingProgress && ["indexing", "paused", "error"].includes(indexingProgress.status) ? (
              <IndexingProgress
                progress={indexingProgress}
                stale={progressStale}
                onPause={onPauseIndexing}
                onResume={onResumeIndexing}
                onCancel={() => { setProgressOpen(false); onCancelIndexing(); }}
                alwaysShow
              />
            ) : null}
          </div>
        </div>
      ) : null}
    </header>
  );
}
