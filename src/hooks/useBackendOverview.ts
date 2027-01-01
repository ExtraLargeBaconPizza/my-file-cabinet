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
  type RuntimeConfig,
  type TestCaseDomain,
} from "../lib/api";
import { isProgressActive, mergeProgressSnapshot } from "../lib/ingestionProgress";

export function useBackendOverview(refreshHardware: () => Promise<void>) {
  const [backendOk, setBackendOk] = useState(false);
  const [folders, setFolders] = useState<Folder[]>([]);
  const [indexingProgress, setIndexingProgress] = useState<IngestionProgress | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [runtimeConfig, setRuntimeConfig] = useState<RuntimeConfig | null>(null);
  const [testCaseDomains, setTestCaseDomains] = useState<TestCaseDomain[]>([]);
  const [progressStale, setProgressStale] = useState(false);
  const lastSseAtRef = useRef(Date.now());
  const devModeRef = useRef(false);

  const indexingBusy = indexingProgress?.status === "indexing" || indexingProgress?.status === "paused";
  const indexingPaused = indexingProgress?.status === "paused";

  const applyProgress = (snapshot: Partial<IngestionProgress> | null | undefined) => {
    if (!snapshot) return;
    setIndexingProgress((current) => mergeProgressSnapshot(current, snapshot));
    if (snapshot.warnings) setWarnings(snapshot.warnings);
  };

  const refreshAll = async () => {
    let ok = false;
    try { await fetch(`${apiBase()}/health`); ok = true; setBackendOk(true); } catch { setBackendOk(false); }
    if (ok) {
      void refreshHardware();
      try { setFolders((await getFolders()).folders); } catch { /* backend starting */ }
      try {
        const status = await getIngestionStatus();
        // SSE is the primary source. Only fall back to polling when it has gone quiet.
        if (Date.now() - lastSseAtRef.current > 6000 && status.indexing) {
          applyProgress({ ...status.indexing, warnings: status.indexing.warnings ?? status.warnings ?? [] });
        }
      } catch { /* backend starting */ }
      try { setWarnings((await getIngestionWarnings()).warnings || []); } catch { /* backend starting */ }
      if (devModeRef.current) {
        try { setAlerts((await getAlerts()).alerts || []); } catch { /* backend starting */ }
      } else {
        setAlerts([]);
      }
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
    devModeRef.current = runtimeConfig?.profile === "dev";
    if (!devModeRef.current) setAlerts([]);
  }, [runtimeConfig?.profile]);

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
        if (payload?.data?.warnings) setWarnings(payload.data.warnings);
      } catch {
        return;
      }
    };
    return () => source.close();
  }, []);

  useEffect(() => {
    const close = streamSse<IngestionProgress>(
      "/api/ingestion/progress",
      (snapshot) => {
        lastSseAtRef.current = Date.now();
        setProgressStale(false);
        applyProgress(snapshot);
      },
      () => setProgressStale(true),
    );
    return close;
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      const active = isProgressActive(indexingProgress);
      const stale = active && Date.now() - lastSseAtRef.current > 6500;
      setProgressStale((current) => (current === stale ? current : stale));
    }, 1500);
    return () => window.clearInterval(timer);
  }, [indexingProgress?.status]);

  const handlePauseIndexing = () => {
    void pauseIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };
  const handleResumeIndexing = () => {
    void resumeIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };
  const handleCancelIndexing = () => {
    void cancelIngestion().then((snapshot) => applyProgress(snapshot)).catch(() => undefined);
  };

  return {
    backendOk,
    folders,
    indexingProgress,
    progressStale,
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
