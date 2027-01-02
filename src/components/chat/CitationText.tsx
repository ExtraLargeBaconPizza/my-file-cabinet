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

type TextPart = { kind: "text"; value: string; bold: boolean };
type CitePart = { kind: "cite"; value: string; citation: Citation; markerIndex: number; number: number };
type Part = TextPart | CitePart;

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
    .replace(/\*\*/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 500);
}

function citationEvidenceKey(citation: Citation): string {
  const file = citation.file_path
    ? citation.file_path.toLowerCase()
    : citation.file_id != null ? `id:${citation.file_id}` : "unknown";
  const page = citation.page_number ?? 0;
  const evidence = (citation.chunk_text || citation.snippet || "").replace(/\s+/g, " ").trim().toLowerCase();
  if (evidence) return `${file}|${page}|text:${evidence}`;
  if (citation.chunk_id) return `${file}|${page}|chunk:${citation.chunk_id}`;
  return `${file}|${page}`;
}

export function CitationText({ text, citations, question, onOpen }: Props) {
  const parts = useMemo(() => {
    const re = /\[\[cite:([^\]]+)\]\]|\*\*/g;
    const rawParts: Part[] = [];
    const numbers = new Map<string, number>();
    let last = 0;
    let nextNumber = 0;
    let bold = false;
    let match: RegExpExecArray | null;
    while ((match = re.exec(text)) !== null) {
      if (match.index > last) rawParts.push({ kind: "text", value: text.slice(last, match.index), bold });
      if (match[0] === "**") {
        bold = !bold;
        last = match.index + 2;
        continue;
      }
      const [raw, content] = match;
      const citation = resolveCitation(content, citations);
      const key = citationEvidenceKey(citation);
      let number = numbers.get(key);
      if (number === undefined) {
        nextNumber += 1;
        number = nextNumber;
        numbers.set(key, number);
      }
      rawParts.push({ kind: "cite", value: raw, citation, markerIndex: match.index, number });
      last = match.index + raw.length;
    }
    if (last < text.length) rawParts.push({ kind: "text", value: text.slice(last), bold });

    const collapsed: Part[] = [];
    for (const part of rawParts) {
      if (part.kind === "cite") {
        let previousCite = -1;
        for (let index = collapsed.length - 1; index >= 0; index--) {
          const candidate = collapsed[index];
          if (candidate.kind === "text" && !/\S/.test(candidate.value)) continue;
          if (candidate.kind === "cite") previousCite = index;
          break;
        }
        if (previousCite >= 0) {
          const previous = collapsed[previousCite];
          if (previous.kind === "cite" && previous.number === part.number) {
            collapsed.splice(previousCite + 1);
            continue;
          }
        }
      }
      collapsed.push(part);
    }
    return collapsed;
  }, [text, citations]);

  return (
    <div className="whitespace-pre-wrap text-[0.9375rem] leading-7 text-ink">
      {parts.map((part, index) => {
        if (part.kind === "text") {
          return part.bold
            ? <strong key={index} className="font-semibold text-ink">{part.value}</strong>
            : <span key={index}>{part.value}</span>;
        }
        return (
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
        );
      })}
    </div>
  );
}
