import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { previewFile } from "../../lib/api";
import type { ActiveSource } from "../../lib/chat";
import { baseName } from "../../lib/constants";
import { buildEvidenceExcerpt, type EvidenceSegment } from "../../lib/evidenceHighlight";
import { openSourceFile } from "../../lib/openSource";
import { FileTextIcon, IconButton, XIcon, cx } from "../ui";

const EVIDENCE_PREVIEW_CHARS = 280;
const PANEL_TRANSITION_MS = 200;

type Props = {
  source: ActiveSource | null;
  onClose: () => void;
};

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
}

function renderSegments(segments: EvidenceSegment[]) {
  return segments.map((segment, index) => {
    if (!segment.sentence) return <span key={index}>{segment.text}</span>;
    return (
      <mark
        key={index}
        className={segment.term ? "bg-brand font-semibold text-onbrand box-decoration-clone" : "bg-brand text-onbrand box-decoration-clone"}
      >
        {segment.text}
      </mark>
    );
  });
}

function AnimatedEvidence({
  canExpand,
  collapsed,
  expanded,
}: {
  canExpand: boolean;
  collapsed: ReactNode;
  expanded: ReactNode;
}) {
  const frameRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const previousExpanded = useRef(false);
  const [isExpanded, setIsExpanded] = useState(false);
  const [height, setHeight] = useState<number | "auto">("auto");

  useLayoutEffect(() => {
    const frame = frameRef.current;
    const content = contentRef.current;
    if (!frame || !content || previousExpanded.current === isExpanded) return;
    previousExpanded.current = isExpanded;
    const targetHeight = Math.ceil(content.getBoundingClientRect().height);
    if (Math.abs(targetHeight - frame.getBoundingClientRect().height) < 0.5) {
      setHeight("auto");
      return;
    }
    const raf = window.requestAnimationFrame(() => setHeight(targetHeight));
    return () => window.cancelAnimationFrame(raf);
  }, [isExpanded]);

  const toggle = () => {
    if (!canExpand) return;
    const frame = frameRef.current;
    if (!frame) return;
    setHeight(frame.getBoundingClientRect().height);
    setIsExpanded((value) => !value);
  };

  return (
    <div>
      <div
        ref={frameRef}
        className="overflow-hidden transition-[height] duration-300 ease-out"
        style={{ height: height === "auto" ? "auto" : `${height}px` }}
        onTransitionEnd={(event) => {
          if (event.target === frameRef.current && event.propertyName === "height") setHeight("auto");
        }}
      >
        <div ref={contentRef}>{isExpanded ? expanded : collapsed}</div>
      </div>
      {canExpand ? (
        <button
          type="button"
          onClick={toggle}
          className="mt-2 rounded text-[11px] font-medium text-muted underline underline-offset-4 transition-colors hover:text-ink focus:outline-none focus-visible:ring-1 focus-visible:ring-line"
        >
          {isExpanded ? "Show less" : "Show more"}
        </button>
      ) : null}
    </div>
  );
}

export function SourceViewer({ source, onClose }: Props) {
  const shellRef = useRef<HTMLDivElement>(null);
  const [renderedSource, setRenderedSource] = useState<ActiveSource | null>(source);
  const [open, setOpen] = useState(Boolean(source));
  const [panelWidth, setPanelWidth] = useState<number | null>(null);

  useEffect(() => {
    if (source) {
      setRenderedSource(source);
      setOpen(true);
      return;
    }
    if (!renderedSource) return;
    setOpen(false);
    const timer = window.setTimeout(() => {
      setRenderedSource(null);
    }, prefersReducedMotion() ? 0 : PANEL_TRANSITION_MS);
    return () => window.clearTimeout(timer);
  }, [source, renderedSource]);

  useLayoutEffect(() => {
    const parent = shellRef.current?.parentElement;
    if (!parent) return;
    const update = () => {
      setPanelWidth(Math.max(360, Math.min(720, Math.round(parent.clientWidth * 0.42))));
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(update);
    observer.observe(parent);
    return () => observer.disconnect();
  }, []);

  const visible = Boolean(renderedSource && open);
  const shellWidth: number | string = visible ? (panelWidth ?? "clamp(360px, 42%, 720px)") : 0;

  return (
    <div
      ref={shellRef}
      className={cx(
        "source-panel-shell shrink-0 overflow-hidden transition-[width] duration-200 ease-out",
        !visible && "pointer-events-none",
      )}
      style={{ width: shellWidth }}
      aria-hidden={!visible}
    >
      {renderedSource ? <SourceViewerContent source={renderedSource} width={panelWidth} onClose={onClose} /> : null}
    </div>
  );
}

function SourceViewerContent({ source, width, onClose }: { source: ActiveSource; width: number | null; onClose: () => void }) {
  const { citation, context } = source;
  const [preview, setPreview] = useState<any>(null);
  const [openError, setOpenError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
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
  const collapsedExcerpt = useMemo(() => buildEvidenceExcerpt(evidenceText, {
    question: context?.question,
    answerSentence: context?.answerSentence,
    maxChars: EVIDENCE_PREVIEW_CHARS,
    expanded: false,
  }), [evidenceText, context?.question, context?.answerSentence]);
  const expandedExcerpt = useMemo(() => buildEvidenceExcerpt(evidenceText, {
    question: context?.question,
    answerSentence: context?.answerSentence,
    maxChars: EVIDENCE_PREVIEW_CHARS,
    expanded: true,
  }), [evidenceText, context?.question, context?.answerSentence]);
  const sourcePath = citation.file_path || preview?.file_path || "";
  const page = citation.page_number && citation.page_number > 0 ? citation.page_number : (preview?.page && preview.page > 0 ? preview.page : 0);
  const canExpand = evidenceText.length > EVIDENCE_PREVIEW_CHARS || collapsedExcerpt.truncated;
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
    <aside
      className="flex h-full shrink-0 flex-col border-l border-line bg-surface"
      style={{ width: width != null ? `${width}px` : "100%" }}
    >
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
      <div className="scrollbar-thin scrollbar-stable flex-1 overflow-auto p-4">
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
            <AnimatedEvidence
              key={`${citation.file_id ?? ""}:${citation.chunk_id ?? ""}:${citation.file_path ?? ""}`}
              canExpand={canExpand}
              collapsed={<div className="whitespace-pre-wrap text-sm leading-6 text-ink">{renderSegments(collapsedExcerpt.segments)}</div>}
              expanded={<div className="whitespace-pre-wrap text-sm leading-6 text-ink">{renderSegments(expandedExcerpt.segments)}</div>}
            />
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
