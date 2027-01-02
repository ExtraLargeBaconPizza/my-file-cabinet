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

type Block = { text: string; start: number };

type CitationMatch = {
  raw: string;
  localIndex: number;
  start: number;
  citation: Citation;
  number: number;
};

const CITATION_SOURCE = "\\[\\[cite:([^\\]]+)\\]\\]";
const TOKEN_SOURCE = `${CITATION_SOURCE}|\\*\\*`;
const LIST_LINE_RE = /^\s*(?:[*+-]|\d+[.)])\s+/;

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

function splitBlocks(text: string): Block[] {
  const lines = text.split("\n");
  const blocks: Block[] = [];
  let current: string[] = [];
  let currentStart = 0;
  let offset = 0;
  const flush = () => {
    if (!current.length) return;
    blocks.push({ text: current.join("\n"), start: currentStart });
    current = [];
  };
  for (const line of lines) {
    const lineStart = offset;
    offset += line.length + 1;
    if (!line.trim()) {
      flush();
      blocks.push({ text: line, start: lineStart });
      continue;
    }
    if (LIST_LINE_RE.test(line)) {
      flush();
      blocks.push({ text: line, start: lineStart });
      continue;
    }
    if (!current.length) currentStart = lineStart;
    current.push(line);
  }
  flush();
  return blocks;
}

function collapseAdjacentCitations(parts: Part[]): Part[] {
  const collapsed: Part[] = [];
  for (const part of parts) {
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
}

export function CitationText({ text, citations, question, onOpen }: Props) {
  const parts = useMemo(() => {
    const blocks = splitBlocks(text);
    const numbers = new Map<string, number>();
    let nextNumber = 0;
    const allParts: Part[] = [];

    const parseBlock = (block: Block, matches: CitationMatch[], keepOnlyLast: boolean): Part[] => {
      let content = block.text;
      let queue = matches;
      if (keepOnlyLast && matches.length > 1) {
        for (let index = matches.length - 2; index >= 0; index--) {
          const match = matches[index];
          let start = match.localIndex;
          let end = start + match.raw.length;
          const previous = content[start - 1] ?? "";
          const next = content[end] ?? "";
          if (/[A-Za-z0-9]/.test(previous) && /[A-Za-z0-9]/.test(next)) {
            content = `${content.slice(0, start)} ${content.slice(end)}`;
          } else if ((previous === " " || previous === "\t") && (/[.,;:!?]/.test(next) || next === " " || next === "\t" || next === "")) {
            start -= 1;
            content = content.slice(0, start) + content.slice(end);
          } else if ((next === " " || next === "\t") && (start === 0 || /\s/.test(previous))) {
            end += 1;
            content = content.slice(0, start) + content.slice(end);
          } else {
            content = content.slice(0, start) + content.slice(end);
          }
        }
        queue = [matches[matches.length - 1]];
      }

      const blockParts: Part[] = [];
      const re = new RegExp(TOKEN_SOURCE, "g");
      let last = 0;
      let bold = false;
      let citeCursor = 0;
      let token: RegExpExecArray | null;
      while ((token = re.exec(content)) !== null) {
        if (token.index > last) blockParts.push({ kind: "text", value: content.slice(last, token.index), bold });
        if (token[0] === "**") {
          bold = !bold;
          last = token.index + 2;
          continue;
        }
        const info = queue[citeCursor];
        citeCursor += 1;
        if (info) {
          blockParts.push({
            kind: "cite",
            value: token[0],
            citation: info.citation,
            markerIndex: info.start,
            number: info.number,
          });
        }
        last = token.index + token[0].length;
      }
      if (last < content.length) blockParts.push({ kind: "text", value: content.slice(last), bold });
      return blockParts;
    };

    blocks.forEach((block, blockIndex) => {
      if (blockIndex > 0) allParts.push({ kind: "text", value: "\n", bold: false });
      const matches: CitationMatch[] = [];
      const citeRe = new RegExp(CITATION_SOURCE, "g");
      let match: RegExpExecArray | null;
      while ((match = citeRe.exec(block.text)) !== null) {
        const citation = resolveCitation(match[1], citations);
        const key = citationEvidenceKey(citation);
        let number = numbers.get(key);
        if (number === undefined) {
          nextNumber += 1;
          number = nextNumber;
          numbers.set(key, number);
        }
        matches.push({
          raw: match[0],
          localIndex: match.index,
          start: block.start + match.index,
          citation,
          number,
        });
      }
      const uniqueNumbers = new Set(matches.map((item) => item.number));
      const blockParts = parseBlock(block, matches, uniqueNumbers.size === 1);
      allParts.push(...collapseAdjacentCitations(blockParts));
    });

    return allParts;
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
