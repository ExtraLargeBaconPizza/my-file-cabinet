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
  route?: RouteMeta;
  durationSeconds?: number;
  failed?: boolean;
  error?: string;
};

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return `${minutes} m ${String(rest).padStart(2, "0")} s`;
}

const DEEPER_SEARCH_VERDICTS = new Set(["fail", "escalated", "llm_unsupported", "llm_uncertain"]);

export function needsDeeperSearch(confidence?: ConfidenceInfo): boolean {
  const verdict = String(confidence?.signals?.verification || "").toLowerCase();
  return DEEPER_SEARCH_VERDICTS.has(verdict);
}

export function confidenceLabel(confidence: ConfidenceInfo): string {
  if (confidence.abstained) return "Insufficient evidence";
  const level = String(confidence.level || "low").toLowerCase();
  return `${level.charAt(0).toUpperCase()}${level.slice(1)} confidence`;
}

export function confidenceTooltip(confidence: ConfidenceInfo): string {
  const score = typeof confidence.score === "number" ? `${Math.round(confidence.score)}/100` : "n/a";
  const level = confidence.abstained ? "insufficient evidence" : String(confidence.level || "low");
  const lines = [`Confidence: ${score} (${level})`];
  const signals = confidence.signals || {};
  if (signals.route === "sql") {
    if (typeof signals.sql_rows === "number") lines.push(`SQL rows: ${signals.sql_rows}`);
  } else {
    if (typeof signals.rerank_score === "number") {
      const threshold = typeof signals.rerank_threshold === "number" ? ` (threshold ${signals.rerank_threshold})` : "";
      lines.push(`Retrieval score: ${signals.rerank_score}${threshold}`);
    }
    if (typeof signals.supporting_citations === "number" || typeof signals.total_citations === "number") {
      const citationLabel = confidence.abstained ? "Sources checked" : "Supporting citations";
      lines.push(`${citationLabel}: ${signals.supporting_citations ?? 0} of ${signals.total_citations ?? 0}`);
    }
  }
  if (signals.verification) {
    const mode = signals.verification_mode ? ` (${signals.verification_mode})` : "";
    lines.push(`Verification: ${signals.verification}${mode}`);
  }
  if (Array.isArray(signals.reasons) && signals.reasons.length) lines.push(`Reasons: ${signals.reasons.join("; ")}`);
  return lines.join("\n");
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

export function thoughtLine(_thinking: string, _fallback: string): string {
  return "Thinking...";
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
