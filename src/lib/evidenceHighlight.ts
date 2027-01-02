const STOPWORDS = new Set([
  "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any", "are", "as", "at",
  "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
  "can", "could", "did", "do", "does", "doing", "document", "documents", "during",
  "each", "explain", "few", "file", "files", "find", "for", "from", "further",
  "give", "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
  "if", "in", "into", "is", "it", "its", "itself", "just",
  "list", "many", "me", "more", "most", "much", "my",
  "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "out", "over", "own",
  "please", "same", "she", "should", "show", "so", "some", "such",
  "tell", "than", "that", "the", "their", "theirs", "them", "then", "there", "these", "they", "this", "those", "through", "to", "too",
  "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would",
  "you", "your", "yours",
]);

const WORD_SOURCE = "[\\p{L}\\p{N}][\\p{L}\\p{N}'’\\-]*";

type WordToken = { start: number; end: number; normalized: string };
type SentenceSpan = { start: number; end: number; text: string };
type Range = { start: number; end: number };

export type EvidenceSegment = {
  text: string;
  sentence: boolean;
  term: boolean;
};

export type EvidenceExcerpt = {
  segments: EvidenceSegment[];
  truncated: boolean;
  matched: boolean;
};

function wordRegex(): RegExp {
  return new RegExp(WORD_SOURCE, "gu");
}

function normalizeToken(token: string): string {
  let value = token.toLowerCase();
  if (value.endsWith("'s") || value.endsWith("’s")) value = value.slice(0, -2);
  if (value.length > 4 && value.endsWith("ies")) value = `${value.slice(0, -3)}y`;
  else if (value.length > 5 && value.endsWith("ing")) value = value.slice(0, -3);
  else if (value.length > 4 && value.endsWith("ed")) value = value.slice(0, -2);
  else if (value.length > 4 && value.endsWith("es")) value = value.slice(0, -2);
  else if (value.length > 3 && value.endsWith("s")) value = value.slice(0, -1);
  if (value.length > 4 && value.endsWith("e")) value = value.slice(0, -1);
  return value;
}

function tokensIn(text: string): WordToken[] {
  const tokens: WordToken[] = [];
  const re = wordRegex();
  let match: RegExpExecArray | null;
  while ((match = re.exec(text)) !== null) {
    const normalized = normalizeToken(match[0]);
    if (!normalized || STOPWORDS.has(normalized)) continue;
    if (normalized.length < 2 && !/\d/.test(normalized)) continue;
    tokens.push({ start: match.index, end: match.index + match[0].length, normalized });
  }
  return tokens;
}

function weightTerms(text: string | undefined, baseWeight: number, terms: Map<string, number>): void {
  if (!text) return;
  for (const token of tokensIn(text)) {
    const weight = /\d/.test(token.normalized) ? baseWeight * 1.6 : baseWeight;
    terms.set(token.normalized, Math.max(terms.get(token.normalized) || 0, weight));
  }
}

function sentenceSpans(text: string): SentenceSpan[] {
  const spans: SentenceSpan[] = [];
  let start = 0;
  const push = (end: number) => {
    let spanStart = start;
    let spanEnd = end;
    while (spanStart < spanEnd && /\s/.test(text[spanStart])) spanStart += 1;
    while (spanEnd > spanStart && /\s/.test(text[spanEnd - 1])) spanEnd -= 1;
    if (spanEnd > spanStart) spans.push({ start: spanStart, end: spanEnd, text: text.slice(spanStart, spanEnd) });
    start = end;
  };
  for (let index = 0; index < text.length; index++) {
    const char = text[index];
    let boundary = char === "\n" || char === "\r";
    if (!boundary && (char === "." || char === "!" || char === "?")) {
      const prev = text[index - 1] || "";
      const next = text[index + 1] || "";
      if (char === "." && /\d/.test(prev) && /\d/.test(next)) boundary = false;
      else boundary = index + 1 >= text.length || /\s/.test(next);
    }
    if (boundary) push(index + 1);
  }
  if (start < text.length) push(text.length);
  return spans;
}

function isHeadingSpan(span: SentenceSpan): boolean {
  const value = span.text.trim();
  if (/^(?:title|subject|from|to|cc|bcc|date|author|source|document|file)\s*:/i.test(value)) return true;
  if (/^#{1,6}\s/.test(value)) return true;
  return !/[.!?]/.test(value) && value.split(/\s+/).length <= 6;
}

function scoreSentence(text: string, terms: Map<string, number>): number {
  let score = 0;
  const seen = new Set<string>();
  for (const token of tokensIn(text)) {
    if (seen.has(token.normalized)) continue;
    seen.add(token.normalized);
    score += terms.get(token.normalized) || 0;
  }
  return score;
}

function chooseWindow(
  text: string,
  selected: SentenceSpan[],
  maxChars: number,
  expanded: boolean,
): { start: number; end: number } {
  if (expanded || text.length <= maxChars) return { start: 0, end: text.length };
  if (!selected.length) return { start: 0, end: maxChars };
  const first = selected[0];
  const last = selected[selected.length - 1];
  const matchedLength = last.end - first.start;
  if (matchedLength >= maxChars) {
    return { start: first.start, end: Math.min(text.length, first.start + maxChars) };
  }
  const padding = maxChars - matchedLength;
  let start = Math.max(0, first.start - Math.floor(padding / 2));
  let end = Math.min(text.length, start + maxChars);
  if (end < last.end) {
    end = Math.min(text.length, last.end);
    start = Math.max(0, end - maxChars);
  }
  if (start === 0) end = Math.min(text.length, maxChars);
  return { start, end };
}

function clampRange(range: Range, start: number, end: number): Range | null {
  const clippedStart = Math.max(range.start, start);
  const clippedEnd = Math.min(range.end, end);
  return clippedEnd > clippedStart ? { start: clippedStart, end: clippedEnd } : null;
}

export function buildEvidenceExcerpt(
  evidence: string,
  options: { question?: string; answerSentence?: string; maxChars?: number; expanded?: boolean },
): EvidenceExcerpt {
  const text = String(evidence || "");
  const maxChars = Math.max(80, options.maxChars ?? 280);
  const expanded = Boolean(options.expanded);
  if (!text) return { segments: [], truncated: false, matched: false };

  const terms = new Map<string, number>();
  weightTerms(options.question, 2, terms);
  weightTerms(options.answerSentence, 2.4, terms);

  const selected = terms.size
    ? sentenceSpans(text)
        .filter((span) => !isHeadingSpan(span))
        .map((span) => ({ span, score: scoreSentence(span.text, terms) }))
        .filter((item) => item.score > 0)
        .sort((a, b) => b.score - a.score || a.span.start - b.span.start)
        .filter((item, index, items) => index === 0 || item.score >= items[0].score * 0.75)
        .slice(0, 2)
        .map((item) => item.span)
        .sort((a, b) => a.start - b.start)
    : [];

  if (!expanded) {
    if (!selected.length) {
      const end = Math.min(text.length, maxChars);
      return {
        segments: [{ text: text.slice(0, end), sentence: false, term: false }],
        truncated: end < text.length,
        matched: false,
      };
    }
    const hasOmitted = (from: number, to: number) => to > from && /\S/.test(text.slice(from, to));
    const parts = selected.map((span, index) => {
      const previousEnd = index === 0 ? 0 : selected[index - 1].end;
      const nextStart = index === selected.length - 1 ? text.length : selected[index + 1].start;
      const prefix = hasOmitted(previousEnd, span.start) ? "... " : "";
      const suffix = hasOmitted(span.end, nextStart) ? " ..." : "";
      return `${prefix}${text.slice(span.start, span.end).trim()}${suffix}`;
    }).filter(Boolean);
    const preview = parts.join("\n\n");
    return {
      segments: [{ text: preview, sentence: false, term: false }],
      truncated: preview !== text,
      matched: true,
    };
  }

  const { start, end } = chooseWindow(text, selected, maxChars, expanded);
  const sentenceRanges: Range[] = [];
  const termRanges: Range[] = [];
  for (const span of selected) {
    const clippedSpan = clampRange(span, start, end);
    if (!clippedSpan) continue;
    sentenceRanges.push(clippedSpan);
    for (const token of tokensIn(text.slice(span.start, span.end))) {
      if (!terms.has(token.normalized)) continue;
      const range = clampRange(
        { start: span.start + token.start, end: span.start + token.end },
        start,
        end,
      );
      if (range) termRanges.push(range);
    }
  }

  const points = new Set<number>([start, end]);
  for (const range of sentenceRanges) {
    points.add(range.start);
    points.add(range.end);
  }
  for (const range of termRanges) {
    points.add(range.start);
    points.add(range.end);
  }
  const ordered = [...points].sort((a, b) => a - b);
  const segments: EvidenceSegment[] = [];
  const append = (segment: EvidenceSegment) => {
    const last = segments[segments.length - 1];
    if (last && last.sentence === segment.sentence && last.term === segment.term) {
      last.text += segment.text;
    } else {
      segments.push(segment);
    }
  };
  const contains = (ranges: Range[], position: number) => ranges.some((range) => position >= range.start && position < range.end);
  for (let index = 0; index < ordered.length - 1; index++) {
    const segmentStart = ordered[index];
    const segmentEnd = ordered[index + 1];
    if (segmentEnd <= segmentStart) continue;
    const midpoint = (segmentStart + segmentEnd) / 2;
    append({
      text: text.slice(segmentStart, segmentEnd),
      sentence: contains(sentenceRanges, midpoint),
      term: contains(termRanges, midpoint),
    });
  }

  if (start > 0) segments.unshift({ text: "… ", sentence: false, term: false });
  if (end < text.length) segments.push({ text: " …", sentence: false, term: false });

  return {
    segments,
    truncated: start > 0 || end < text.length,
    matched: sentenceRanges.length > 0,
  };
}
