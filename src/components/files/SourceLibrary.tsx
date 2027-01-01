import { useEffect, useRef, useState } from "react";
import { getFileInventory, type Citation, type FileInventoryItem } from "../../lib/api";
import { baseName, formatBytes } from "../../lib/constants";
import { FileTextIcon, IconButton, LoaderIcon, XIcon, cx } from "../ui";

type Props = {
  open: boolean;
  onClose: () => void;
  onOpenFile: (citation: Citation) => void;
  embedded?: boolean;
  refreshKey?: string | number;
};

const STATUS_FILTERS: { value: string; label: string }[] = [
  { value: "", label: "All" },
  { value: "indexed", label: "Ready" },
  { value: "warning", label: "Warnings" },
  { value: "error", label: "Errors" },
];

function statusLabel(item: FileInventoryItem): string {
  const raw = String(item.ingestion_status || item.status || "indexed").toLowerCase();
  if (raw === "indexed") return "Ready";
  if (raw === "warning") return "Partly read";
  if (raw === "error") return "Error";
  if (raw === "indexing") return "Processing";
  if (raw === "pending") return "Waiting";
  return raw;
}

export function SourceLibrary({ open, onClose, onOpenFile, embedded = false, refreshKey = "" }: Props) {
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("");
  const [files, setFiles] = useState<FileInventoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    const timer = window.setTimeout(() => searchRef.current?.focus(), 30);
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open, onClose]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    const timer = window.setTimeout(() => {
      void getFileInventory({ query: query.trim() || undefined, status: status || undefined, limit: 300, offset: 0 })
        .then((result) => {
          if (cancelled) return;
          setFiles(result.files || []);
          setTotal(result.total || 0);
        })
        .catch((e: any) => {
          if (!cancelled) setError(String(e?.message || e));
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [open, query, status, refreshKey]);

  if (!open) return null;

  const controls = (
    <>
      <input
        ref={searchRef}
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        placeholder="Search by file name or path..."
        aria-label="Search connected files"
        className="w-full rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink outline-none placeholder:text-muted focus:border-subtle"
      />
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1" role="group" aria-label="Filter by file status">
          {STATUS_FILTERS.map((option) => (
            <button
              key={option.value}
              type="button"
              onClick={() => setStatus(option.value)}
              className={cx(
                "rounded-lg border px-2.5 py-1 text-xs transition-colors",
                status === option.value
                  ? "border-subtle bg-raised text-ink"
                  : "border-line text-muted hover:bg-hover hover:text-ink"
              )}
            >
              {option.label}
            </button>
          ))}
        </div>
        <span className="font-mono text-[11px] text-muted">{total} file{total === 1 ? "" : "s"}</span>
      </div>
    </>
  );

  const list = (
    <>
      {error ? <div className="px-2 py-6 text-center text-sm text-ink">{error}</div> : null}
      {!error && loading && files.length === 0 ? (
        <div className="flex items-center justify-center gap-2 px-2 py-8 text-xs text-muted">
          <LoaderIcon className="h-3.5 w-3.5 animate-spin" />
          Loading files...
        </div>
      ) : null}
      {!error && !loading && files.length === 0 ? (
        <div className="rounded-xl border border-dashed border-line px-3 py-8 text-center text-xs text-muted">
          {query || status ? "No files match this filter." : "No files are connected yet. Add a folder to get started."}
        </div>
      ) : null}
      <div className="space-y-1">
        {files.map((item) => {
          const meta = [formatBytes(item.file_size_bytes), `${item.chunk_count ?? 0} chunks`].filter(Boolean).join(" \u2022 ");
          return (
            <button
              key={item.file_id}
              type="button"
              onClick={() => {
                onOpenFile({ file_id: item.file_id, file_path: item.path, page_number: 1 });
              }}
              className="flex w-full items-start gap-2.5 rounded-xl border border-transparent px-2.5 py-2 text-left transition-colors hover:border-line hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand"
            >
              <FileTextIcon className="mt-0.5 h-4 w-4 shrink-0 text-muted" />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2">
                  <span className="truncate text-sm text-ink">{item.file_name || baseName(item.path)}</span>
                  <span className="shrink-0 rounded border border-line px-1.5 py-0.5 font-mono text-[10px] text-muted">
                    {statusLabel(item)}
                  </span>
                </span>
                <span className="mt-0.5 block truncate font-mono text-[11px] text-muted" title={item.path}>
                  {item.folder_path || item.path}
                </span>
                <span className="mt-0.5 block text-[11px] text-muted">
                  {meta}
                  {item.error_message ? ` \u2022 ${item.error_message}` : ""}
                </span>
              </span>
            </button>
          );
        })}
      </div>
    </>
  );

  if (embedded) {
    return (
      <section aria-label="Connected files">
        <div className="mb-3">
          <h2 className="text-xs font-medium text-muted">Connected files</h2>
          <p className="mt-1 text-xs text-muted">Search and open the files this assistant answers from.</p>
        </div>
        <div className="space-y-3">{controls}</div>
        <div className="scrollbar-thin mt-3 max-h-[320px] space-y-1 overflow-auto pr-1">{list}</div>
      </section>
    );
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={onClose} aria-hidden="true" />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Connected files"
        className="fade-in relative flex max-h-[86vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-line bg-panel text-ink shadow-2xl"
      >
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-line px-5 py-3.5">
          <div>
            <h1 className="text-sm font-medium">Connected files</h1>
            <p className="mt-0.5 text-xs text-muted">Search and open the files this assistant answers from.</p>
          </div>
          <IconButton size="sm" onClick={onClose} aria-label="Close connected files" title="Close">
            <XIcon className="h-4 w-4" />
          </IconButton>
        </div>

        <div className="shrink-0 space-y-3 border-b border-line px-5 py-3">{controls}</div>
        <div className="scrollbar-thin min-h-0 flex-1 overflow-auto p-3">{list}</div>
      </div>
    </div>
  );
}
