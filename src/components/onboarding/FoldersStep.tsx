import { useState } from "react";
import { addFoldersBatch, removeFolder, rescanFolder, retryFailedFolder, type Folder, type IngestionProgress } from "../../lib/api";
import { CheckIcon } from "../ui";
import { FolderList } from "../folders/FolderList";
import { Button } from "../ui";

type Props = {
  folders: Folder[];
  progress: IngestionProgress | null;
  progressStale?: boolean;
  onRefresh: () => void | Promise<void>;
  onPause: () => void | Promise<void>;
  onResume: () => void | Promise<void>;
  onCancel: () => void | Promise<void>;
  onFinish: () => void | Promise<void>;
  onSkip: () => void | Promise<void>;
};

export function FoldersStep({ folders, progress, progressStale = false, onRefresh, onPause, onResume, onCancel, onFinish, onSkip }: Props) {
  const [busyAdd, setBusyAdd] = useState(false);
  const [removingId, setRemovingId] = useState<number | null>(null);
  const [retryingId, setRetryingId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleAdd = async (paths: string[]) => {
    setError(null);
    setBusyAdd(true);
    try {
      await addFoldersBatch(paths);
      await onRefresh();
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
      await onRefresh();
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
      await onRefresh();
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
      await onRefresh();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setRemovingId(null);
    }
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
          progressStale={progressStale}
          onPause={onPause}
          onResume={onResume}
          onCancel={onCancel}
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
