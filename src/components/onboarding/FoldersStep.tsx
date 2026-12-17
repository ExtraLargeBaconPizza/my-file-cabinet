import { useEffect, useState } from "react";
import { addFoldersBatch, cancelIngestion, getFolders, pauseIngestion, removeFolder, rescanFolder, resumeIngestion, retryFailedFolder, streamSse, type Folder, type IngestionProgress } from "../../lib/api";
import { CheckIcon } from "../ui";
import { FolderList } from "../folders/FolderList";
import { Button } from "../ui";

export function FoldersStep({ onFinish, onSkip }: { onFinish: () => void | Promise<void>; onSkip: () => void | Promise<void> }) {
  const [folders, setFolders] = useState<Folder[]>([]);
  const [progress, setProgress] = useState<IngestionProgress | null>(null);
  const [busyAdd, setBusyAdd] = useState(false);
  const [removingId, setRemovingId] = useState<number | null>(null);
  const [retryingId, setRetryingId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshFolders = async () => {
    try {
      setFolders((await getFolders()).folders);
    } catch {
      return;
    }
  };

  useEffect(() => {
    let active = true;
    void refreshFolders();
    const close = streamSse<IngestionProgress>("/api/ingestion/progress", (snapshot) => {
      if (active) setProgress(snapshot);
    });
    return () => {
      active = false;
      close();
    };
  }, []);

  const progressStatus = progress?.status;
  useEffect(() => {
    if (progressStatus === "idle" || progressStatus === "error" || progressStatus === "cancelled") {
      void refreshFolders();
    }
  }, [progressStatus]);

  const handleAdd = async (paths: string[]) => {
    setError(null);
    setBusyAdd(true);
    try {
      const result = await addFoldersBatch(paths);
      if (result.folders) setFolders(result.folders);
      void refreshFolders();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setBusyAdd(false);
    }
  };

  const handleRetry = async (id: number) => {
    setError(null);
    setRetryingId(id);
    try {
      await rescanFolder(id);
      await refreshFolders();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setRetryingId(null);
    }
  };

  const handleRetryFailed = async (id: number) => {
    setError(null);
    setRetryingId(id);
    try {
      await retryFailedFolder(id);
      await refreshFolders();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setRetryingId(null);
    }
  };

  const handleRemove = async (id: number) => {
    setError(null);
    setRemovingId(id);
    try {
      await removeFolder(id);
      await refreshFolders();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setRemovingId(null);
    }
  };

  const patchProgress = (patch: Partial<IngestionProgress>) => {
    setProgress((current) => ({
      ...(current || { total_files: 0, processed_files: 0, folders: [], current_file: null, warnings: [], percent: 0, status: "idle" }),
      ...patch,
    }));
  };

  const handlePause = () => {
    void pauseIngestion().then((snapshot) => patchProgress(snapshot)).catch(() => undefined);
  };

  const handleResume = () => {
    void resumeIngestion().then((snapshot) => patchProgress(snapshot)).catch(() => undefined);
  };

  const handleCancel = () => {
    void cancelIngestion().then((snapshot) => patchProgress(snapshot)).catch(() => undefined);
  };

  return (
    <div className="w-full">
      <div>
        <h1 className="text-xl font-medium tracking-[-0.02em] text-ink">Add folders</h1>
        <p className="mt-1.5 text-sm text-muted">Choose folders for the AI to search and chat with on this device.</p>
      </div>

      <div className="mt-5">
        <FolderList
          folders={folders}
          onAdd={handleAdd}
          onRemove={handleRemove}
          onRetry={handleRetry}
          onRetryFailed={handleRetryFailed}
          busy={busyAdd}
          removingId={removingId}
          retryingId={retryingId}
          error={error}
          activeFolder={progress?.active_folder || null}
          indexingStatus={progress?.status || null}
          progress={progress}
          onPause={handlePause}
          onResume={handleResume}
          onCancel={handleCancel}
        />
      </div>

      <div className="mt-6 space-y-2">
        {folders.length > 0 ? (
          <Button className="w-full" onClick={() => void onFinish()}>
            <CheckIcon />
            Finish setup
          </Button>
        ) : (
          <Button variant="ghost" className="w-full" onClick={() => void onSkip()}>Skip for now</Button>
        )}
      </div>
    </div>
  );
}
