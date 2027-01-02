import { useEffect, useMemo, useState } from "react";
import { previewFile } from "../../lib/api";
import type { ActiveSource } from "../../lib/chat";
import { baseName } from "../../lib/constants";
import { buildEvidenceExcerpt } from "../../lib/evidenceHighlight";
import { openSourceFile } from "../../lib/openSource";
import { FileTextIcon, IconButton, XIcon } from "../ui";

const EVIDENCE_PREVIEW_CHARS = 280;

type Props = {
  source: ActiveSource;
  onClose: () => void;
};

export function SourceViewer({ source, onClose }: Props) {
  const { citation, context } = source;
  const [preview, setPreview] = useState<any>(null);
  const [expandedEvidence, setExpandedEvidence] = useState(false);
  const [openError, setOpenError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setExpandedEvidence(false);
    setOpenError(null);
    setPreview(null);
    if (citation.chunk_text) return () => { cancelled = true; };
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
  }, [citation.file_id, citation.file_path, citation.page_number, citation.chunk_id, citation.chunk_text]);

  const evidenceText = citation.chunk_text || preview?.chunk_text || citation.snippet || preview?.snippet || "";
  const excerpt = useMemo(() => buildEvidenceExcerpt(evidenceText, {
    question: context?.question,
    answerSentence: context?.answerSentence,
    maxChars: EVIDENCE_PREVIEW_CHARS,
    expanded: expandedEvidence,
  }), [evidenceText, context?.question, context?.answerSentence, expandedEvidence]);
  const sourcePath = citation.file_path || preview?.file_path || "";
  const page = citation.page_number && citation.page_number > 0 ? citation.page_number : (preview?.page && preview.page > 0 ? preview.page : 0);
  const canExpand = evidenceText.length > EVIDENCE_PREVIEW_CHARS || excerpt.truncated;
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
            <div className="mb-2 flex items-center justify-between gap-2">
              <div className="text-[10px] font-medium uppercase tracking-[0.08em] text-muted">Matched evidence</div>
              {excerpt.matched ? <div className="text-[10px] text-muted">Highlighted where this answer was sourced</div> : null}
            </div>
            <div className="whitespace-pre-wrap text-sm leading-6 text-ink">
              {excerpt.segments.map((segment, index) => {
                if (!segment.sentence && !segment.term) return <span key={index}>{segment.text}</span>;
                return (
                  <mark
                    key={index}
                    className={segment.term
                      ? "rounded-sm bg-brand/20 px-0.5 font-medium text-ink"
                      : "rounded-sm bg-brand/10 px-0.5 text-ink"}
                  >
                    {segment.text}
                  </mark>
                );
              })}
            </div>
            {canExpand ? (
              <button
                type="button"
                onClick={() => setExpandedEvidence((value) => !value)}
                className="mt-2 rounded text-[11px] font-medium text-muted underline underline-offset-4 transition-colors hover:text-ink focus:outline-none focus-visible:ring-1 focus-visible:ring-line"
              >
                {expandedEvidence ? "Show less" : "Show more"}
              </button>
            ) : null}
          </div>
        ) : !preview ? (
          <div className="text-xs text-muted">Loading matched evidence...</div>
        ) : (
          <div className="rounded-xl border border-line bg-panel p-3 text-xs leading-5 text-muted">
            {preview.kind === "error" ? preview.note : "No matched evidence is stored for this source. Open the file above to view it."}
          </div>
        )}
      </div>
    </aside>
  );
}
