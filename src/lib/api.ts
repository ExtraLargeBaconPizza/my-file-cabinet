export type Settings = {
  onboarding_complete: boolean;
  user_profile: string;
  model_source_dir: string | null;
  indexing_mode?: string;
};

export type RuntimeConfig = {
  profile: "dev" | "build" | string;
  os: string;
  force_onboarding_on_launch: boolean;
  test_case_selection: boolean;
  [key: string]: unknown;
};

export type TestCase = {
  id: string;
  domain: string;
  question: string;
  answerable?: boolean | null;
  source_dataset?: string | null;
  expected_answer?: string | null;
  scoring?: string | null;
  source_docs?: string[];
};

export type TestCaseDomain = {
  id: string;
  label: string;
  description?: string;
  count: number;
  cases: TestCase[];
};

export type IndexingStatusResponse = {
  indexing_mode: string;
  workers: number;
  hash_workers: number;
  ocr: { available: boolean; backend: string; version: string };
  vlm: { available: boolean; version: string };
  embedding: {
    selected_backend: string;
    available: boolean;
    effective_backend: string;
    version: string;
    model?: string | null;
    model_name?: string | null;
    tier?: string | null;
    tier_policy?: string | null;
    expected_model?: string | null;
  };
};

export type ModelInfo = {
  name?: string;
  filename?: string;
  repo_id?: string;
  size_bytes?: number;
  quant?: string;
  ctx_default?: number;
  target?: string;
  local_path?: string | null;
  note?: string;
  params_b?: number;
};

export type HardwareResponse = {
  hardware: {
    os: string;
    cpu_name: string;
    cpu_cores_physical: number;
    cpu_cores_logical: number;
    ram_total_gb: number;
    ram_available_gb: number;
    gpus: { name: string; vendor: string; vram_total_gb: number; vram_free_gb: number; is_display_active?: boolean }[];
    selected_gpu: { name: string; vram_total_gb: number } | null;
  };
  model_selection: {
    tier: string;
    safe_vram_budget_gb: number;
    budget_basis?: string;
    selected_gpu_name?: string | null;
    llm?: ModelInfo;
    embedding?: ModelInfo;
    embedding_backend?: string;
    reranker?: ModelInfo;
    vlm?: ModelInfo;
    vlm_policy?: { on_demand?: boolean; installed_at_setup?: boolean; concurrent_with_main_llm?: boolean; note?: string };
    notes?: string[];
  };
};

export type Folder = { id: number; path: string; enabled: number; file_count?: number; indexed_count?: number; error_count?: number; warning_count?: number; last_error?: string | null; status?: string };
export type FileInventoryItem = {
  file_id: number;
  path: string;
  file_name: string;
  file_type?: string | null;
  file_size_bytes?: number | null;
  mtime_epoch?: number | null;
  folder_id?: number | null;
  folder_path?: string | null;
  chunk_count?: number | null;
  ingestion_status?: string | null;
  status?: string | null;
  error_message?: string | null;
  ocr_confidence?: number | null;
};
export type IngestionStatus = { total: number; processed: number; current_file: string | null; warnings: string[]; watched_folders: string[] | number; tracked_folders?: { folder_count: number; total_files: number; folders: { path: string; file_count: number }[] }; indexing_status?: string; indexing?: Partial<IngestionProgress> };
export type IngestionProgress = {
  phase?: string;
  total_files: number;
  processed_files: number;
  tracked_total_files?: number;
  folders: { path: string; file_count: number }[];
  current_file: string | null;
  warnings: string[];
  percent: number;
  eta_seconds?: number;
  active_folder?: string | null;
  status: string;
  event?: string;
};
export type Alert = { id: string; level: string; code: string; message: string; action_label?: string; action?: string };
export type Citation = { file_id?: number; file_path?: string; page_number?: number; chunk_id?: string; section_header?: string; snippet?: string; chunk_text?: string; bbox_json?: string; score?: number };

export type ChatSession = {
  id: number;
  title: string;
  created_at?: string;
  updated_at?: string;
};

export type ChatMessageMetadata = {
  route?: { intent?: string; domain_hint?: string; thinking_enabled?: boolean; reason?: string; filters?: Record<string, any>; meta_kind?: string };
  verification?: Record<string, any>;
  confidence?: {
    level?: string;
    score?: number;
    abstained?: boolean;
    signals?: Record<string, any>;
  };
  clarification?: {
    question?: string;
    candidates?: ClarificationCandidate[];
  };
  refused?: boolean;
};

export type ClarificationCandidate = {
  dataset_id: string;
  label: string;
  description?: string;
  dataset_root?: string;
  table_count?: number;
  row_count?: number;
  tables?: string[];
};

export type ChatSessionMessage = {
  id?: number;
  role: "user" | "assistant" | string;
  content: string;
  citations?: Citation[];
  metadata?: ChatMessageMetadata;
  created_at?: string;
};

export type SetupFileProgress = {
  filename: string;
  role?: string;
  model_id?: string | null;
  status: "pending" | "downloading" | "verifying" | "ready" | "error" | string;
  downloaded_bytes: number;
  total_bytes: number;
  size_bytes?: number;
  percent: number;
  error?: string | null;
  destination?: string | null;
  sha256?: string | null;
};

export type DownloadProgress = {
  downloaded_bytes: number;
  total_bytes: number;
  speed_mbps: number;
  eta_seconds: number;
  percent: number;
  status: "idle" | "downloading" | "verifying" | "ready" | "error" | string;
  model_id?: string | null;
  filename?: string | null;
  destination?: string | null;
  sha256?: string | null;
  expected_sha256?: string | null;
  verified?: boolean;
  error?: string | null;
  setup?: boolean;
  stage?: string | null;
  files?: SetupFileProgress[];
};

export type ActiveModel = {
  name?: string;
  filename?: string;
  path?: string;
  size_bytes?: number;
  sha256?: string;
  quant?: string;
  vram_footprint_gb?: number;
  source?: string;
  verified?: boolean;
  imported_at?: string;
};

export type ModelStatus = {
  loaded_model?: string | null;
  active_model?: ActiveModel | null;
  download?: DownloadProgress;
  server?: Record<string, any>;
  gpu_mutex?: Record<string, any>;
  [key: string]: any;
};

const BASE = ((import.meta as any).env?.VITE_API_BASE as string | undefined) || "http://127.0.0.1:8000";

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    const text = await r.text();
    let message = text || r.statusText;
    try {
      const parsed = JSON.parse(text);
      if (parsed && typeof parsed.detail === "string") message = parsed.detail;
    } catch {
      /* use raw response text */
    }
    throw new Error(message);
  }
  return r.json() as Promise<T>;
}

export const getRuntimeConfig = () => fetch(`${BASE}/api/system/config`).then(j<RuntimeConfig>);
export const getTestCaseDomains = () => fetch(`${BASE}/api/dev/test-cases`).then(j<{ enabled: boolean; domains: TestCaseDomain[] }>);
export const getSettings = (signal?: AbortSignal) => fetch(`${BASE}/api/system/settings`, { signal }).then(j<Settings>);
export const saveSettings = (payload: Partial<Settings>) => fetch(`${BASE}/api/system/settings`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }).then(j<Settings & { ok: boolean }>);
export const getHardware = () => fetch(`${BASE}/api/system/hardware`).then(j<HardwareResponse>);
export const getModelsStatus = () => fetch(`${BASE}/api/system/models/status`).then(j<ModelStatus>);
export const getModelDownloadStatus = () => fetch(`${BASE}/api/system/models/download/status`).then(j<DownloadProgress>);
export const startModelDownload = (payload: { repo_id?: string; filename?: string; url?: string; total_bytes?: number; expected_sha256?: string; model_id?: string }) =>
  fetch(`${BASE}/api/system/models/download`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }).then(j<{ ok: boolean } & DownloadProgress>);
export const startModelSetup = () =>
  fetch(`${BASE}/api/system/models/setup`, { method: "POST" }).then(j<{ ok: boolean } & DownloadProgress>);
export const getAlerts = () => fetch(`${BASE}/api/system/alerts`).then(j<{ alerts: Alert[]; metrics: any }>);
export const getIndexingStatus = () => fetch(`${BASE}/api/system/indexing/status`).then(j<IndexingStatusResponse>);
export const getDiagnostics = () => fetch(`${BASE}/api/system/diagnostics`).then(j<any>);
export const diagnosticsExportUrl = () => `${BASE}/api/system/diagnostics/export`;
export const optimizeMemory = () => fetch(`${BASE}/api/system/alerts/optimize`, { method: "POST" }).then(j<any>);
export const clearCache = () => fetch(`${BASE}/api/system/cache/clear`, { method: "POST" }).then(j<{ ok: boolean }>);
export const getFolders = () => fetch(`${BASE}/api/folders`).then(j<{ folders: Folder[] }>);
export const getFileInventory = (params: { query?: string; status?: string; folder_id?: number; limit?: number; offset?: number } = {}) => {
  const q = new URLSearchParams();
  if (params.query) q.set("query", params.query);
  if (params.status) q.set("status", params.status);
  if (params.folder_id != null) q.set("folder_id", String(params.folder_id));
  if (params.limit != null) q.set("limit", String(params.limit));
  if (params.offset != null) q.set("offset", String(params.offset));
  const suffix = q.toString();
  return fetch(`${BASE}/api/files/inventory${suffix ? `?${suffix}` : ""}`).then(j<{ files: FileInventoryItem[]; total: number; limit: number; offset: number }>);
};
export const addFolder = (path: string) => fetch(`${BASE}/api/folders`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path }) }).then(j<{ folder: Folder }>);
export const addFoldersBatch = (paths: string[]) =>
  fetch(`${BASE}/api/folders/batch`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ paths }) }).then(j<{ folders: Folder[]; progress: any }>);
export const removeFolder = (id: number) => fetch(`${BASE}/api/folders/${id}`, { method: "DELETE" }).then(j<{ ok: boolean; removed_files?: number; removed_chunks?: number }>);
export const rescanFolder = (id: number) => fetch(`${BASE}/api/folders/${id}/rescan`, { method: "POST" }).then(j<{ ok: boolean; folder?: Folder }>);
export const retryFailedFolder = (id: number) =>
  fetch(`${BASE}/api/folders/${id}/retry-failed`, { method: "POST" }).then(j<{ ok: boolean; queued_files: number }>);
export const reembedDocuments = () =>
  fetch(`${BASE}/api/ingestion/reembed`, { method: "POST" }).then(j<{ ok: boolean; queued_files: number; embedding_version?: string }>);
export const removeFolderByPath = (path: string) =>
  fetch(`${BASE}/api/folders/remove`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path }) }).then(j<{ ok: boolean; removed_files?: number; removed_chunks?: number }>);
export const getIngestionStatus = () => fetch(`${BASE}/api/ingestion/status`).then(j<IngestionStatus>);
export const pauseIngestion = () => fetch(`${BASE}/api/ingestion/pause`, { method: "POST" }).then(j<IngestionProgress & { ok: boolean }>);
export const resumeIngestion = () => fetch(`${BASE}/api/ingestion/resume`, { method: "POST" }).then(j<IngestionProgress & { ok: boolean }>);
export const cancelIngestion = () => fetch(`${BASE}/api/ingestion/cancel`, { method: "POST" }).then(j<IngestionProgress & { ok: boolean }>);
export const getIngestionWarnings = () => fetch(`${BASE}/api/ingestion/warnings`).then(j<{ warnings: string[] }>);
export const previewFile = (params: { file_id?: number; path?: string; page?: number; chunk_id?: string }) => {
  const q = new URLSearchParams();
  if (params.file_id != null) q.set("file_id", String(params.file_id));
  if (params.path) q.set("path", params.path);
  if (params.page) q.set("page", String(params.page));
  if (params.chunk_id) q.set("chunk_id", params.chunk_id);
  return fetch(`${BASE}/api/files/preview?${q.toString()}`).then(j<any>);
};
export const fileContentUrl = (params: { file_id?: number; path?: string }) => {
  const q = new URLSearchParams();
  if (params.file_id != null) q.set("file_id", String(params.file_id));
  if (params.path) q.set("path", params.path);
  return `${BASE}/api/files/content?${q.toString()}`;
};

export function streamSse<T>(path: string, onEvent: (data: T) => void, onError?: () => void): () => void {
  const source = new EventSource(`${BASE}${path}`);
  let pending: T | null = null;
  let timer: number | undefined;
  const flush = () => {
    timer = undefined;
    if (pending === null) return;
    const data = pending;
    pending = null;
    onEvent(data);
  };
  source.onmessage = (event) => {
    try {
      pending = JSON.parse(event.data) as T;
    } catch {
      return;
    }
    if (timer === undefined) timer = window.setTimeout(flush, 100);
  };
  if (onError) source.onerror = () => onError();
  return () => {
    if (timer !== undefined) window.clearTimeout(timer);
    source.close();
  };
}

export type ChatEvent = { type: string; data: any };

export async function* streamChat(body: { message: string; session_id?: number | null; filters?: Record<string, any>; request_id?: string }, signal?: AbortSignal): AsyncGenerator<ChatEvent> {
  const request = () => fetch(`${BASE}/api/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  let res: Response;
  try {
    res = await request();
  } catch (e) {
    if (signal?.aborted) throw e;
    await new Promise((resolve) => window.setTimeout(resolve, 600));
    try {
      res = await request();
    } catch {
      throw new Error("Could not reach the local assistant. Please wait a moment and try again.");
    }
  }
  if (!res.ok || !res.body) {
    const text = await res.text();
    let message = text || res.statusText;
    try {
      const parsed = JSON.parse(text);
      if (parsed && typeof parsed.detail === "string") message = parsed.detail;
    } catch {
      /* use raw response text */
    }
    throw new Error(message);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const parts = buf.split(/\r?\n\r?\n/);
    buf = parts.pop() || "";
    for (const part of parts) {
      const lines = part.split(/\r?\n/);
      let event = "message";
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) continue;
      try { yield { type: event, data: JSON.parse(dataLines.join("\n")) }; } catch { /* ignore */ }
    }
  }
}

export const cancelChat = (request_id: string) =>
  fetch(`${BASE}/api/chat/cancel`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ request_id }) }).then(j<{ ok: boolean }>);

export const getChatSessions = () =>
  fetch(`${BASE}/api/chat/sessions`).then(j<{ sessions: ChatSession[] }>);

export const getChatSession = (id: number) =>
  fetch(`${BASE}/api/chat/sessions/${id}`).then(j<{ session: ChatSession; messages: ChatSessionMessage[] }>);

export const deleteChatSession = (id: number) =>
  fetch(`${BASE}/api/chat/sessions/${id}`, { method: "DELETE" }).then(j<{ ok: boolean }>);

export function apiBase() { return BASE; }
