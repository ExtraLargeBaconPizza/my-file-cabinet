import { useMemo } from "react";
import type { Citation } from "../../lib/api";
import { resolveCitation } from "../../lib/chat";
import { baseName } from "../../lib/constants";
import { FileTextIcon } from "../ui";

type Props = {
  text: string;
  citations: Citation[];
  onOpen: (citation: Citation) => void;
};

function citationSourceKey(citation: Citation): string {
  const path = (citation.file_path || "").toLowerCase();
  const identity = path || (citation.file_id != null ? `id:${citation.file_id}` : `chunk:${citation.chunk_id || ""}`);
  return `${identity}|${citation.page_number ?? 0}`;
}

export function CitationText({ text, citations, onOpen }: Props) {
  const parts = useMemo(() => {
    const re = /\[\[cite:([^\]]+)\]\]/g;
    const out: Array<{ kind: "text"; value: string } | { kind: "cite"; value: string; citation: Citation }> = [];
    const seen = new Set<string>();
    let last = 0;
    let match: RegExpExecArray | null;
    while ((match = re.exec(text)) !== null) {
      if (match.index > last) out.push({ kind: "text", value: text.slice(last, match.index) });
      const [raw, content] = match;
      const citation = resolveCitation(content, citations);
      const key = citationSourceKey(citation);
      if (!seen.has(key)) {
        seen.add(key);
        out.push({ kind: "cite", value: raw, citation });
      }
      last = match.index + raw.length;
    }
    if (last < text.length) out.push({ kind: "text", value: text.slice(last) });
    return out;
  }, [text, citations]);

  return (
    <div className="whitespace-pre-wrap text-[0.9375rem] leading-7 text-ink">
      {parts.map((part, index) => part.kind === "text" ? <span key={index}>{part.value}</span> : (
        <button
          key={index}
          type="button"
          onClick={() => onOpen(part.citation)}
          className="mx-1 inline-flex items-center gap-1 rounded-md border border-line px-1.5 py-0.5 align-baseline text-[11px] text-muted transition-colors hover:bg-hover hover:text-ink"
        >
          <FileTextIcon className="h-3 w-3" />
          {part.citation.file_path ? baseName(part.citation.file_path) : "Source"}
          {part.citation.page_number && part.citation.page_number > 0 ? <span className="opacity-70">p.{part.citation.page_number}</span> : null}
        </button>
      ))}
    </div>
  );
}
