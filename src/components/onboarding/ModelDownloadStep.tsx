import { useEffect, useRef, useState } from "react";
import { getModelDownloadStatus, startModelSetup, streamSse, type DownloadProgress } from "../../lib/api";
import { formatBytes } from "../../lib/constants";
import { ArrowRightIcon, CheckIcon, DownloadIcon, LoaderIcon, ProgressBar, Button } from "../ui";

const ROLE_LABELS: Record<string, string> = {
  llm: "Chat model",
  embedding: "Search embedding model",
  vlm: "Image captioning model",
  vlm_mmproj: "Image captioning projector",
  reranker: "Search ranking model",
  reranker_tokenizer: "Search ranking model support files",
};

function setupIsReady(snapshot: DownloadProgress | null): boolean {
  if (!snapshot || snapshot.status !== "ready" || snapshot.verified === false || snapshot.error) return false;
  const files = snapshot.files || [];
  return snapshot.setup === true || (files.length > 0 && files.every((item) => item.status === "ready"));
}

export function ModelDownloadStep({ onContinue }: { onContinue: () => void | Promise<void> }) {
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [checking, setChecking] = useState(true);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const activeRef = useRef(true);
  const closeRef = useRef<(() => void) | null>(null);

  const subscribe = () => {
    if (closeRef.current) return;
    closeRef.current = streamSse<DownloadProgress>("/api/system/models/download/progress", (snapshot) => {
      if (activeRef.current) setProgress(snapshot);
    });
  };

  const beginSetup = async () => {
    if (starting) return;
    setError(null);
    setStarting(true);
    try {
      const started = await startModelSetup();
      if (!activeRef.current) return;
      setProgress(started);
      subscribe();
    } catch (e: any) {
      if (activeRef.current) setError(String(e?.message || e));
    } finally {
      if (activeRef.current) setStarting(false);
    }
  };

  useEffect(() => {
    activeRef.current = true;
    const pollTimer = window.setInterval(() => {
      void getModelDownloadStatus()
        .then((snapshot) => { if (activeRef.current) setProgress(snapshot); })
        .catch(() => undefined);
    }, 1500);
    const run = async () => {
      setChecking(true);
      setError(null);
      try {
        const current = await getModelDownloadStatus();
        if (!activeRef.current) return;
        setProgress(current);
        const active = ["downloading", "verifying"].includes(current.status) && (current.setup === true || Boolean(current.filename));
        if (setupIsReady(current)) return;
        if (active) {
          subscribe();
          return;
        }
        setStarting(true);
        try {
          const started = await startModelSetup();
          if (!activeRef.current) return;
          setProgress(started);
          subscribe();
        } catch (e: any) {
          if (activeRef.current) setError(String(e?.message || e));
        } finally {
          if (activeRef.current) setStarting(false);
        }
      } catch (e: any) {
        if (activeRef.current) setError(String(e?.message || e));
      } finally {
        if (activeRef.current) setChecking(false);
      }
    };
    void run();
    return () => {
      activeRef.current = false;
      window.clearInterval(pollTimer);
      if (closeRef.current) {
        closeRef.current();
        closeRef.current = null;
      }
    };
  }, []);

  const totalBytes = progress?.total_bytes || 0;
  const downloadedBytes = progress?.downloaded_bytes || 0;
  const percent = progress?.status === "ready" ? 100 : (progress?.percent || 0);
  const ready = setupIsReady(progress);
  const downloading = progress?.status === "downloading" || progress?.status === "verifying";
  const failed = !checking && !ready && (progress?.status === "error" || Boolean(progress?.error) || Boolean(error));
  const busy = checking || starting || (downloading && !failed);
  const files = progress?.files || [];
  const skippedOptional = files.some((item) => item.status === "skipped");

  let statusLine = "Starting download...";
  if (checking) statusLine = "Checking setup...";
  else if (starting) statusLine = "Starting download...";
  else if (failed) statusLine = error || progress?.error || "Setup failed. Try again.";
  else if (ready) statusLine = "Everything is ready";
  else if (progress?.stage === "installing_ocr") statusLine = "Installing OCR support...";
  else if (progress?.status === "verifying" || progress?.stage?.startsWith("verifying")) statusLine = "Verifying models...";
  else if (progress?.status === "downloading") {
    if (progress?.stage === "preparing") {
      statusLine = "Preparing download...";
    } else {
      const current = files.find((item) => item.filename === progress?.filename);
      const label = current ? (ROLE_LABELS[current.role || ""] || current.model_id || current.filename) : null;
      statusLine = label ? `Downloading ${label}...` : "Downloading required models...";
    }
  } else {
    statusLine = "Starting download...";
  }

  return (
    <div className="w-full">
      <div>
        <h1 className="text-xl font-medium tracking-[-0.02em] text-ink">Set up your local AI</h1>
        <p className="mt-1.5 text-sm text-muted">A one-time download. It stays on this device.</p>
      </div>

      <div className="mt-5 rounded-2xl border border-line bg-panel p-4">
        <div className="flex items-center gap-3">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-line text-ink">
            {ready ? <CheckIcon className="h-4 w-4" /> : busy ? <LoaderIcon className="h-4 w-4 animate-spin" /> : <DownloadIcon className="h-4 w-4" />}
          </span>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm text-ink">{ready ? "Setup complete" : "Downloading Models"}</div>
            <div className="text-[11px] text-muted">{files.length > 0 ? `${files.filter((item) => item.status === "ready").length} of ${files.length} components ready` : "Preparing required components"}</div>
          </div>
          <span className="text-sm tabular-nums text-ink">{Math.round(percent)}%</span>
        </div>

        <div className="mt-3">
          <ProgressBar value={percent} />
        </div>
        <div className="mt-2 flex items-center justify-between gap-3 text-[11px] text-muted">
          <span className="truncate">{statusLine}</span>
          <span className="shrink-0 tabular-nums">{formatBytes(downloadedBytes)} / {formatBytes(totalBytes)}</span>
        </div>
        {failed && progress?.error && progress.error !== statusLine ? (
          <div className="mt-2 text-[11px] text-muted">{progress.error}</div>
        ) : null}
        {ready && skippedOptional ? (
          <div className="mt-2 text-[11px] text-muted">
            The search ranking model was not downloaded. Search still works, but results may be less precise.
          </div>
        ) : null}
      </div>

      <div className="mt-6 space-y-2">
        {ready ? (
          <Button className="w-full" onClick={() => void onContinue()}>
            Continue
            <ArrowRightIcon />
          </Button>
        ) : failed ? (
          <Button className="w-full" onClick={() => void beginSetup()} disabled={starting || checking}>
            {starting ? <LoaderIcon className="animate-spin" /> : <DownloadIcon />}
            Try again
          </Button>
        ) : (
          <Button className="w-full" disabled>
            <LoaderIcon className="animate-spin" />
            Downloading Models...
          </Button>
        )}
      </div>
    </div>
  );
}
