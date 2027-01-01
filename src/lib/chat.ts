import type { Citation } from "./api";

export type RouteMeta = {
  intent?: string;
  domain_hint?: string;
  thinking_enabled?: boolean;
  thinking_level?: string;
  reason?: string;
};

export type ConfidenceSignals = {
  route?: string;
  supporting_citations?: number;
  total_citations?: number;
  verification?: string;
  verification_mode?: string;
  abstained?: boolean;
  reasons?: string[];
  rerank_score?: number;
  rerank_threshold?: number;
  sql_rows?: number;
};

export type ConfidenceInfo = {
  level?: string;
  score?: number;
  abstained?: boolean;
  signals?: ConfidenceSignals;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  text: string;
  question?: string;
  citations?: Citation[];
  thinking?: string;
  streaming?: boolean;
  confidence?: ConfidenceInfo;
  devExpectedAnswer?: string | null;
  route?: RouteMeta;
  durationSeconds?: number;
  failed?: boolean;
  error?: string;
};

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  if (seconds < 10) return `${seconds.toFixed(1)}s`;
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return `${minutes}m ${String(rest).padStart(2, "0")}s`;
}

const DEEPER_SEARCH_VERDICTS = new Set(["fail", "escalated", "llm_unsupported", "llm_uncertain"]);

export function needsDeeperSearch(confidence?: ConfidenceInfo): boolean {
  if (!confidence) return false;
  const level = String(confidence.level || "").toLowerCase();
  if (level === "low" || confidence.abstained) return true;
  const verdict = String(confidence.signals?.verification || "").toLowerCase();
  return DEEPER_SEARCH_VERDICTS.has(verdict);
}

export function confidenceLabel(confidence: ConfidenceInfo): string {
  if (confidence.abstained) return "Insufficient Evidence";
  const level = String(confidence.level || "low").toLowerCase();
  return `${level.charAt(0).toUpperCase()}${level.slice(1)} confidence`;
}

export function friendlyStatus(message: string): string {
  const lower = message.toLowerCase();
  if (lower.includes("starting local model")) return "Starting the AI...";
  if (lower.includes("searching local documents")) return "Searching your files...";
  if (lower.includes("decomposing") || lower.includes("multihop")) return "Looking across your documents...";
  if (lower.includes("sub-question")) return "Checking related details...";
  if (lower.includes("synthesizing")) return "Writing your answer...";
  if (lower.includes("synthesis complete")) return "Finishing up...";
  if (lower.includes("selecting relevant tables") || lower.includes("sql")) return "Looking at your spreadsheets...";
  if (lower.includes("case brief")) return "Keeping track of this conversation...";
  if (lower.includes("evidence was compacted")) return "Shortening long excerpts...";
  if (lower.includes("thinking control fallback")) return "Finishing up...";
  return message;
}

const THOUGHT_FILLER = /^(?:(?:okay|ok|alright|so|now|well|hmm+|uh|let me|let's|i(?:'ll| will| need to| should| want to| am going to)|we(?:'ll| will| need to| should| want to| are going to)|the user is (?:asking|questioning|inquiring)(?: about)?|the (?:question|task) is about|this (?:question|task) is about)\b[\s,:;-]*)+/i;
const TOPIC_VERBS: Record<string, string> = {
  analyze: "analyzing",
  calculate: "calculating",
  check: "checking",
  compare: "comparing",
  compute: "computing",
  confirm: "confirming",
  consider: "considering",
  decide: "deciding",
  determine: "determining",
  examine: "examining",
  extract: "extracting",
  find: "finding",
  identify: "identifying",
  inspect: "inspecting",
  look: "looking",
  match: "matching",
  read: "reading",
  review: "reviewing",
  search: "searching",
  see: "seeing",
  trace: "tracing",
  verify: "verifying",
};

function compactLine(value: string, limit = 90): string {
  const clean = value.replace(/\s+/g, " ").trim();
  if (clean.length <= limit) return clean;
  return `${clean.slice(0, limit - 3).trimEnd()}...`;
}

export function thoughtLine(thinking: string, fallback: string): string {
  let raw = String(thinking || "").slice(0, 4000);
  raw = raw.replace(/```[\s\S]*?```/g, "\n");
  const openFence = raw.lastIndexOf("```");
  if (openFence >= 0) raw = raw.slice(0, openFence);
  raw = raw.replace(/\[\[cite:[^\]]+\]\]/g, " ");

  const lines = raw.split(/\r?\n/);
  const chunks: string[] = [];
  lines.forEach((line, index) => {
    const cleaned = line.replace(/^\s*(?:[-*+>]+|\d+[.)])\s*/, "").replace(/[`*_#]/g, "").trim();
    if (!cleaned) return;
    const sentences = cleaned.match(/.*?[.!?](?=\s|$)|.+$/g) || [cleaned];
    sentences.forEach((sentence) => {
      const complete = index < lines.length - 1 || /[.!?]$/.test(sentence.trim());
      if (complete && sentence.trim()) chunks.push(sentence);
    });
  });

  for (const chunk of chunks) {
    let candidate = chunk.trim().replace(THOUGHT_FILLER, "").trim();
    candidate = candidate.replace(/^(?:thinking|thought)\s*:\s*/i, "").trim();
    if (candidate.length < 24) continue;
    const firstWord = candidate.match(/^([a-z]+)\b/i)?.[1]?.toLowerCase() || "";
    if (TOPIC_VERBS[firstWord]) {
      candidate = `${TOPIC_VERBS[firstWord]}${candidate.slice(firstWord.length)}`;
    }
    return `Thinking about: ${compactLine(candidate, 72)}`;
  }
  return fallback || "Thinking...";
}

export function spreadsheetScopeLine(data: any): string {
  const tables = Array.isArray(data?.tables)
    ? data.tables.map((table: unknown) => String(table || "").trim()).filter(Boolean)
    : [];
  if (tables.length) {
    const shown = tables.slice(0, 2).join(", ");
    const extra = tables.length > 2 ? ` +${tables.length - 2} more` : "";
    return `Checking tables: ${compactLine(shown, 68)}${extra}`;
  }
  const label = String(data?.dataset_label || "").trim();
  if (label) return `Checking ${compactLine(label, 68)}...`;
  return "Selecting tables...";
}

export function resolveCitation(content: string, citations: Citation[]): Citation {
  const value = content.trim();
  const direct = citations.find((item) => String(item.chunk_id || "") === value);
  if (direct) return direct;
  const canonical = citations.find((item) => `${item.file_id}:${item.page_number ?? 0}:${item.chunk_id ?? ""}` === value);
  if (canonical) return canonical;

  const firstColon = value.indexOf(":");
  const fileIdRaw = firstColon >= 0 ? value.slice(0, firstColon) : value;
  const rest = firstColon >= 0 ? value.slice(firstColon + 1) : "";
  const fileId = Number(fileIdRaw);
  const hasFileId = Number.isFinite(fileId);
  if (rest) {
    const restDirect = citations.find(
      (item) => String(item.chunk_id || "") === rest
        || (hasFileId && Number(item.file_id) === fileId && String(item.chunk_id || "") === rest),
    );
    if (restDirect) return restDirect;

    const secondColon = rest.indexOf(":");
    const pageRaw = secondColon >= 0 ? rest.slice(0, secondColon) : rest;
    const chunk = secondColon >= 0 ? rest.slice(secondColon + 1) : "";
    const page = Number(pageRaw);
    const hasPage = Number.isFinite(page);
    if (chunk) {
      const byChunk = citations.find((item) => String(item.chunk_id || "") === chunk)
        || citations.find((item) => hasFileId && Number(item.file_id) === fileId && String(item.chunk_id || "") === chunk)
        || citations.find((item) => hasFileId && Number(item.file_id) === fileId && hasPage && Number(item.page_number || 0) === page);
      if (byChunk) return byChunk;
    }
    if (!chunk) {
      const byPage = citations.find(
        (item) => hasFileId && Number(item.file_id) === fileId && (!hasPage || Number(item.page_number || 0) === page),
      );
      if (byPage) return byPage;
    }
    return {
      file_id: hasFileId ? fileId : undefined,
      page_number: hasPage && page > 0 ? page : undefined,
      chunk_id: chunk || rest,
    };
  }
  return { chunk_id: value };
}
