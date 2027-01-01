import { useEffect, useState } from "react";
import {
  addFoldersBatch,
  getFolders,
  removeFolder,
  rescanFolder,
  retryFailedFolder,
  type Citation,
  type Folder,
  type IngestionProgress,
} from "../../lib/api";
import { FolderList } from "./FolderList";
import { SourceLibrary } from "../files/SourceLibrary";
import { IconButton, XIcon } from "../ui";

type Props = {
  open: boolean;
  onClose: () => void;
  onChanged: () => void | Promise<void>;
  onOpenFile: (citation: Citation) => void;
  indexingProgress?: IngestionProgress | null;
  progressStale?: boolean;
  onPauseIndexing?: () => void | Promise<void>;
  onResumeIndexing?: () => void | Promise<void>;
  onCancelIndexing?: () => void | Promise<void>;
};

export function FolderManager({
  open,
  onClose,
  onChanged,
  onOpenFile,
  indexingProgress = null,
  progressStale = false,
  onPauseIndexing,
  onResumeIndexing,
  onCancelIndexing,
}: Props) {
  const [folders, setFolders] = useState<Folder[]>([]);
  const [folderBusy, setFolderBusy] = useState(false);
  const [retryingId, setRetryingId] = useState<number | null>(null);
  const [folderError, setFolderError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"folders" | "files">("folders");

  const refreshFolders = async () => {
    try {
      setFolders((await getFolders()).folders);
    } catch {
      return;
    }
  };

  useEffect(() => {
    if (open) setActiveTab("folders");
  }, [open]);

  useEffect(() => {
    if (!open) return;
    setFolderError(null);
    void refreshFolders();
    const timer = window.setInterval(() => {
      void refreshFolders();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [open, indexingProgress?.status, indexingProgress?.active_folder]);

  const handleAddFolders = async (paths: string[]) => {
    if (!paths.length) return;
    setFolderError(null);
    setFolderBusy(true);
    try {
      await addFoldersBatch(paths);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setFolderBusy(false);
    }
  };

  const handleRemoveFolder = async (id: number) => {
    setFolderError(null);
    setFolderBusy(true);
    try {
      await removeFolder(id);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setFolderBusy(false);
    }
  };

  const handleRetryFolder = async (id: number) => {
    setFolderError(null);
    setRetryingId(id);
    try {
      await rescanFolder(id);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setRetryingId(null);
    }
  };

  const handleRetryFailed = async (id: number) => {
    setFolderError(null);
    setRetryingId(id);
    try {
      await retryFailedFolder(id);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setRetryingId(null);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={onClose} aria-hidden="true" />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Folders"
        className="fade-in relative flex h-[min(720px,86vh)] max-h-[86vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-line bg-panel text-ink shadow-2xl"
      >
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-line px-5 py-3.5">
          <div>
            <h1 className="text-sm font-medium">Folders</h1>
            <p className="mt-0.5 text-xs text-muted">
              {activeTab === "folders"
                ? "Add folders and manage the files this assistant can search."
                : "Search and open the files this assistant answers from."}
            </p>
          </div>
          <IconButton size="sm" onClick={onClose} aria-label="Close folders" title="Close">
            <XIcon className="h-4 w-4" />
          </IconButton>
        </div>

        <div className="flex shrink-0 gap-1 border-b border-line px-4 pt-2" role="tablist" aria-label="Folder management">
          {([
            { key: "folders", label: "Folders" },
            { key: "files", label: "Connected files" },
          ] as const).map((tab) => {
            const selected = activeTab === tab.key;
            return (
              <button
                key={tab.key}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => setActiveTab(tab.key)}
                className={`rounded-t-lg border-b-2 px-3 py-2 text-xs transition-colors ${
                  selected
                    ? "border-brand text-ink"
                    : "border-transparent text-muted hover:text-ink"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="scrollbar-thin flex-1 overflow-auto p-5">
          {activeTab === "folders" ? (
            <FolderList
              folders={folders}
              onAdd={handleAddFolders}
              onRemove={handleRemoveFolder}
              onRetry={handleRetryFolder}
              onRetryFailed={handleRetryFailed}
              busy={folderBusy}
              retryingId={retryingId}
              error={folderError}
              activeFolder={indexingProgress?.active_folder || null}
              indexingStatus={indexingProgress?.status || null}
              progress={indexingProgress}
              progressStale={progressStale}
              onPause={onPauseIndexing}
              onResume={onResumeIndexing}
              onCancel={onCancelIndexing}
            />
          ) : (
            <SourceLibrary
              embedded
              open={open}
              onClose={onClose}
              onOpenFile={onOpenFile}
              refreshKey={`${indexingProgress?.status || "idle"}:${indexingProgress?.run_id ?? 0}`}
            />
          )}
        </div>
      </div>
    </div>
  );
}
