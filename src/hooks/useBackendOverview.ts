import { useEffect, useRef, useState } from "react";
import {
  apiBase,
  cancelIngestion,
  getAlerts,
  getFolders,
  getIngestionStatus,
  getIngestionWarnings,
  getRuntimeConfig,
  getTestCaseDomains,
  pauseIngestion,
  resumeIngestion,
  streamSse,
  type Alert,
  type Folder,
  type IngestionProgress,
  type IngestionStatus,
  type RuntimeConfig,
  type TestCaseDomain,
} from "../lib/api";

export function useBackendOverview(refreshHardware: () => Promise<void>) {
  const [backendOk, setBackendOk] = useState(false);
  const [folders, setFolders] = useState<Folder[]>([]);
  const [ingestion, setIngestion] = useState<IngestionStatus | null>(null);
  const [indexingProgress, setIndexingProgress] = useState<IngestionProgress | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [runtimeConfig, setRuntimeConfig] = useState<RuntimeConfig | null>(null);
  const [testCaseDomains, setTestCaseDomains] = useState<TestCaseDomain[]>([]);
  const ingestionEpochRef = useRef(0);

  const indexingBusy = indexingProgress?.status === "indexing" || indexingProgress?.status === "paused";
  const indexingPaused = indexingProgress?.status === "paused";

  const refreshAll = async () => {
    let ok = false;
    try { await fetch(`${apiBase()}/health`); ok = true; setBackendOk(true); } catch { setBackendOk(false); }
    if (ok) {
      void refreshHardware();
      try { setFolders((await getFolders()).folders); } catch { /* backend starting */ }
      const epoch = ingestionEpochRef.current;
      try {
        const status = await getIngestionStatus();
        if (epoch === ingestionEpochRef.current) {
          setIngestion(status);
          if (status.indexing) {
            setIndexingProgress((current) => ({
              ...(current || { total_files: 0, processed_files: 0, folders: [], current_file: null, warnings: [], percent: 0, status: "idle" }),
              ...status.indexing,
              warnings: status.warnings || current?.warnings || [],
            }));
          }
        }
      } catch { /* backend starting */ }
      try { setWarnings((await getIngestionWarnings()).warnings || []); } catch { /* backend starting */ }
      try { setAlerts((await getAlerts()).alerts || []); } catch { /* backend starting */ }
    }
  };

  useEffect(() => {
    void refreshAll();
    const timer = setInterval(refreshAll, 2500);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!backendOk || runtimeConfig) return;
    let cancelled = false;
    let timer: number | undefined;
    const load = async () => {
      try {
        const next = await getRuntimeConfig();
        if (!cancelled) setRuntimeConfig(next);
      } catch {
        if (!cancelled) timer = window.setTimeout(() => void load(), 1500);
      }
    };
    void load();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [backendOk, runtimeConfig]);

  useEffect(() => {
    if (!runtimeConfig?.test_case_selection) {
      setTestCaseDomains([]);
      return;
    }
    let cancelled = false;
    void getTestCaseDomains()
      .then((result) => { if (!cancelled) setTestCaseDomains(result.domains || []); })
      .catch(() => { if (!cancelled) setTestCaseDomains([]); });
    return () => { cancelled = true; };
  }, [runtimeConfig?.test_case_selection]);

  useEffect(() => {
    const source = new EventSource(`${apiBase()}/api/ingestion/events`);
    source.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload?.data) {
          if (payload.type === "snapshot" || payload.type === "progress") setIngestion(payload.data);
          if (payload.data.warnings) setWarnings(payload.data.warnings);
        }
      } catch {
        return;
      }
    };
    return () => source.close();
  }, []);

  useEffect(() => {
    const close = streamSse<IngestionProgress>("/api/ingestion/progress", (snapshot) => {
      setIndexingProgress((current) => ({ ...(current || {} as IngestionProgress), ...snapshot }));
      if (snapshot.warnings) setWarnings(snapshot.warnings);
    });
    return close;
  }, []);

  const applyProgress = (snapshot: Partial<IngestionProgress>) => {
    setIndexingProgress((current) => ({
      ...(current || { total_files: 0, processed_files: 0, folders: [], current_file: null, warnings: [], percent: 0, status: "idle" }),
      ...snapshot,
      warnings: snapshot.warnings ?? current?.warnings ?? [],
    }));
  };

  const handlePauseIndexing = () => {
    ingestionEpochRef.current += 1;
    void pauseIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };
  const handleResumeIndexing = () => {
    ingestionEpochRef.current += 1;
    void resumeIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };
  const handleCancelIndexing = () => {
    ingestionEpochRef.current += 1;
    void cancelIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };

  return {
    backendOk,
    folders,
    ingestion,
    indexingProgress,
    warnings,
    alerts,
    runtimeConfig,
    testCaseDomains,
    indexingBusy,
    indexingPaused,
    refreshAll,
    handlePauseIndexing,
    handleResumeIndexing,
    handleCancelIndexing,
  };
}
