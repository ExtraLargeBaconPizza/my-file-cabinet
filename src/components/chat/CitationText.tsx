import { useMemo } from "react";
import type { Citation } from "../../lib/api";
import { resolveCitation, type CitationContext } from "../../lib/chat";
import { baseName } from "../../lib/constants";

type Props = {
  text: string;
  citations: Citation[];
  question?: string;
  onOpen: (citation: Citation, context?: CitationContext) => void;
};

function sentenceAroundMarker(text: string, marker: string, index: number): string {
  if (index < 0) return "";
  let start = 0;
  for (let i = index - 1; i >= 0; i--) {
    const char = text[i];
    if (char === "\n") {
      start = i + 1;
      break;
    }
    if ((char === "." || char === "!" || char === "?") && /\s/.test(text[i + 1] || "")) {
      start = i + 2;
      break;
    }
  }
  let end = text.length;
  for (let i = index + marker.length; i < text.length; i++) {
    const char = text[i];
    if (char === "\n") {
      end = i;
      break;
    }
    if ((char === "." || char === "!" || char === "?") && (i + 1 >= text.length || /\s/.test(text[i + 1] || ""))) {
      end = i + 1;
      break;
    }
  }
  return text
    .slice(start, end)
    .replace(/\[\[cite:[^\]]+\]\]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 500);
}

export function CitationText({ text, citations, question, onOpen }: Props) {
  const parts = useMemo(() => {
    const re = /\[\[cite:([^\]]+)\]\]/g;
    const out: Array<
      | { kind: "text"; value: string }
      | { kind: "cite"; value: string; citation: Citation; markerIndex: number; number: number }
    > = [];
    let last = 0;
    let number = 0;
    let match: RegExpExecArray | null;
    while ((match = re.exec(text)) !== null) {
      if (match.index > last) out.push({ kind: "text", value: text.slice(last, match.index) });
      const [raw, content] = match;
      number += 1;
      out.push({ kind: "cite", value: raw, citation: resolveCitation(content, citations), markerIndex: match.index, number });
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
          onClick={() => onOpen(part.citation, { question, answerSentence: sentenceAroundMarker(text, part.value, part.markerIndex) })}
          title={baseName(part.citation.file_path || "") || "Open source"}
          aria-label={`Open source ${part.number}`}
          className="mx-0.5 inline-flex items-center rounded px-0.5 align-baseline text-[0.875rem] leading-none text-muted transition-colors hover:bg-hover hover:text-ink"
        >
          [{part.number}]
        </button>
      ))}
    </div>
  );
}
