import { useEffect, useState } from "react";
import { apiBase, previewFile, type Citation } from "../../lib/api";
import { baseName } from "../../lib/constants";
import { openSourceFile } from "../../lib/openSource";
import { FileTextIcon, IconButton, XIcon } from "../ui";

const EVIDENCE_PREVIEW_CHARS = 280;

type Props = {
  citation: Citation;
  onClose: () => void;
};

export function SourceViewer({ citation, onClose }: Props) {
  const [preview, setPreview] = useState<any>(null);
  const [expandedEvidence, setExpandedEvidence] = useState(false);
  const [openError, setOpenError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setExpandedEvidence(false);
    setOpenError(null);
    const load = async () => {
      try {
        const next = await previewFile({
          file_id: citation.file_id,
          path: citation.file_path,
          page: citation.page_number || 1,
          chunk_id: citation.chunk_id,
        });
        if (!cancelled) setPreview(next);
      } catch (e: any) {
        if (!cancelled) setPreview({ kind: "error", note: String(e?.message || e) });
      }
    };
    void load();
    return () => { cancelled = true; };
  }, [citation.file_id, citation.file_path, citation.page_number, citation.chunk_id]);

  const evidenceText = citation.chunk_text || citation.snippet || preview?.chunk_text || preview?.snippet || "";
  const compactEvidence = evidenceText.length > EVIDENCE_PREVIEW_CHARS
    ? `${evidenceText.slice(0, EVIDENCE_PREVIEW_CHARS).trimEnd()}\u2026`
    : evidenceText;
  const sourcePath = citation.file_path || preview?.file_path || "";
  const page = citation.page_number && citation.page_number > 0 ? citation.page_number : (preview?.page && preview.page > 0 ? preview.page : 0);
  const encodedPath = encodeURIComponent(sourcePath);
  const handleOpenSource = async () => {
    if (!sourcePath) return;
    try {
      setOpenError(null);
      await openSourceFile(sourcePath);
    } catch (e: any) {
      setOpenError(String(e?.message || e));
    }
  };

  return (
    <aside className="flex w-[42%] min-w-[360px] max-w-[720px] flex-col border-line bg-surface">
      <div className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-line px-4">
        <div className="flex min-w-0 items-center gap-2">
          <FileTextIcon className="h-4 w-4 shrink-0 text-muted" />
          <div className="min-w-0">
            <div className="truncate text-sm font-medium text-ink">{baseName(sourcePath) || "Source"}</div>
            <div className="text-[11px] text-muted">
              {page > 0 ? `Page ${page}${citation.page_number && citation.page_number > 0 ? " (from extracted metadata)" : ""}` : "Page unknown"}
              {citation.section_header || preview?.section_header ? ` \u00b7 ${citation.section_header || preview?.section_header}` : ""}
            </div>
          </div>
        </div>
        <IconButton size="sm" onClick={onClose} aria-label="Close source" title="Close">
          <XIcon className="h-4 w-4" />
        </IconButton>
      </div>
      <div className="scrollbar-thin flex-1 overflow-auto p-4">
        <div className="mb-4 rounded-xl border border-line bg-panel p-3">
          <div className="mb-2 text-[10px] font-medium uppercase tracking-[0.08em] text-muted">Source</div>
          {sourcePath ? (
            <button
              type="button"
              onClick={handleOpenSource}
              title="Open source file"
              className="block w-full break-all rounded text-left font-mono text-[11px] leading-5 text-muted underline decoration-line underline-offset-4 transition-colors hover:text-ink hover:decoration-current focus:outline-none focus-visible:ring-1 focus-visible:ring-line"
            >
              {sourcePath}
            </button>
          ) : (
            <div className="break-all font-mono text-[11px] leading-5 text-muted">Unknown file</div>
          )}
          {openError ? <div className="mt-2 text-[11px] text-muted">{openError}</div> : null}
        </div>
        {evidenceText ? (
          <div className="mb-4 rounded-xl border border-line bg-panel p-3">
            <div className="mb-2 text-[10px] font-medium uppercase tracking-[0.08em] text-muted">Matched evidence</div>
            <div className="whitespace-pre-wrap text-sm leading-6 text-ink">{expandedEvidence ? evidenceText : compactEvidence}</div>
            {evidenceText.length > EVIDENCE_PREVIEW_CHARS ? (
              <button
                type="button"
                onClick={() => setExpandedEvidence((value) => !value)}
                className="mt-2 rounded text-[11px] font-medium text-muted underline underline-offset-4 transition-colors hover:text-ink focus:outline-none focus-visible:ring-1 focus-visible:ring-line"
              >
                {expandedEvidence ? "Show less" : "Show more"}
              </button>
            ) : null}
          </div>
        ) : null}
        {!preview ? <div className="text-xs text-muted">Opening preview...</div> : null}
        {preview?.kind === "pdf" ? (
          <div className="space-y-3">
            <iframe title="PDF preview" src={`${apiBase()}/api/files/content?path=${encodedPath}${page > 0 ? `#page=${page}&view=FitH` : ""}`} className="h-[65vh] w-full rounded-xl border border-line bg-panel" />
            {preview.text ? <div className="rounded-xl border border-line bg-panel p-3"><div className="mb-2 text-[10px] font-medium uppercase tracking-[0.08em] text-muted">Page text preview{preview.page ? ` (page ${preview.page})` : ""}</div><div className="whitespace-pre-wrap text-sm leading-6 text-ink">{preview.text}</div></div> : null}
            {!preview.text ? <div className="text-xs text-muted">{preview.note || "No extracted text preview for this page. Use the PDF view above."}</div> : null}
          </div>
        ) : null}
        {preview?.kind === "image" ? <img src={`${apiBase()}/api/files/content?path=${encodedPath}`} alt="Source" className="max-w-full rounded-xl border border-line" /> : null}
        {preview?.kind === "text" ? <pre className="scrollbar-thin whitespace-pre-wrap rounded-xl border border-line bg-panel p-3 font-mono text-[11px] leading-5 text-ink">{(preview.lines || []).join("\n") || "(No extracted text preview available.)"}</pre> : null}
        {preview?.kind === "table" ? (
          <div className="scrollbar-thin overflow-auto rounded-xl border border-line bg-panel">
            <table className="min-w-full text-xs">
              <thead>
                <tr>
                  {(preview.columns || []).map((column: any, index: number) => <th key={index} className="whitespace-nowrap border-b border-line px-2 py-2 text-left text-xs font-medium text-muted">{String(column)}</th>)}
                </tr>
              </thead>
              <tbody>
                {(preview.rows || []).map((row: any, index: number) => (
                  <tr key={index} className="odd:bg-panel even:bg-surface">
                    {(Array.isArray(row) ? row : Object.values(row)).map((value: any, colIndex: number) => <td key={colIndex} className="border-b border-line px-2 py-1.5 text-ink">{String(value ?? "")}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
        {preview?.kind === "json" ? <pre className="scrollbar-thin whitespace-pre-wrap rounded-xl border border-line bg-panel p-3 font-mono text-[11px] leading-5 text-ink">{JSON.stringify(preview.json, null, 2)}</pre> : null}
        {preview?.kind === "binary" ? <a className="text-xs text-ink underline underline-offset-4" href={`${apiBase()}/api/files/content?path=${encodedPath}`} target="_blank" rel="noreferrer">Open source file</a> : null}
        {preview?.kind === "error" ? <div className="text-sm text-ink">{preview.note}</div> : null}
        {preview?.note && preview?.kind !== "error" ? <div className="mt-3 text-xs text-muted">{preview.note}</div> : null}
      </div>
    </aside>
  );
}
