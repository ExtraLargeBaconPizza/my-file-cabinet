import type { ModelInfo } from "./api";

export const DOMAIN_OPTIONS = [
  { key: "legal_compliance", label: "Legal & Compliance", desc: "Contracts, policies, and clause review" },
  { key: "healthcare", label: "Healthcare", desc: "Clinical notes, labs, and care records" },
  { key: "accounting_finance", label: "Accounting & Finance", desc: "Invoices, spreadsheets, and totals" },
  { key: "real_estate_trades", label: "Real Estate & Trades", desc: "Leases, inspections, permits, and jobs" },
  { key: "other", label: "Other", desc: "General business documents, emails, and more" },
] as const;

export function domainLabel(key?: string | null): string {
  if (!key || key === "general_business") return "Other";
  return DOMAIN_OPTIONS.find((item) => item.key === key)?.label || "Other";
}

export function prettyTier(tier?: string): string {
  if (!tier) return "Checking...";
  if (tier.includes("1")) return "Quick";
  if (tier.includes("2")) return "Balanced";
  if (tier.includes("3")) return "Most detailed";
  return tier;
}

export function tierDescription(tier?: string): string {
  if (!tier) return "Checking your computer and getting everything ready...";
  return "The ideal model settings have been selected for your device";
}

export function shortModelName(rawName?: string | null): string {
  const raw = String(rawName || "local-model").split(/[\\/]/).pop() || "local-model";
  const cleaned = raw.replace(/\.gguf$/i, "");
  const base = cleaned.split(":")[0];
  const parts = base.split(/[-_]/).filter(Boolean);
  const sizeIndex = parts.findIndex((part) => /^\d+(?:\.\d+)?b$/i.test(part));
  const quantIndex = parts.findIndex((part) => /^(iq\d|q\d|f16|fp16|bf16|q8)/i.test(part));
  let end = parts.length;
  if (sizeIndex > 0) end = sizeIndex;
  if (quantIndex > 0) end = Math.min(end, quantIndex);
  const family = parts.slice(0, end).map((part) => (/^[a-z]/.test(part) ? part.charAt(0).toUpperCase() + part.slice(1) : part)).join("-");
  return family || parts[0] || base || "local-model";
}

export function modelDisplayName(llm?: ModelInfo | null): string {
  return shortModelName(llm?.name || llm?.filename || "local-model");
}

export function formatBytes(bytes?: number | null): string {
  const value = Number(bytes || 0);
  if (!Number.isFinite(value) || value <= 0) return "0 B";
  if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(2)} GB`;
  if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MB`;
  if (value >= 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${Math.round(value)} B`;
}

export function formatGigabytes(bytes?: number | null): string {
  const value = Number(bytes || 0);
  return `${(Math.max(0, value) / 1024 ** 3).toFixed(2)} GB`;
}

export function formatEta(seconds?: number | null): string {
  const total = Math.max(0, Math.floor(Number(seconds || 0)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) return `${String(hours).padStart(2, "0")}h ${String(minutes).padStart(2, "0")}m`;
  return `${String(minutes).padStart(2, "0")}m ${String(secs).padStart(2, "0")}s`;
}

export function parserLabel(path?: string | null): string {
  const name = (path || "").toLowerCase();
  const ext = name.includes(".") ? name.slice(name.lastIndexOf(".") + 1) : "";
  if (["xlsx", "xls", "ods", "csv", "tsv", "parquet"].includes(ext)) return "DuckDB";
  if (ext === "pdf") return "PDF";
  if (["docx", "doc", "pptx", "ppt", "odt", "rtf", "html", "htm", "mht"].includes(ext)) return "Docling";
  if (["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"].includes(ext)) return "Image";
  if (["eml", "msg", "mbox"].includes(ext)) return "Email";
  if (["zip", "7z", "tar", "gz", "tgz"].includes(ext)) return "Archive";
  if (["mp3", "wav", "m4a", "mp4"].includes(ext)) return "Audio";
  return "Parser";
}

export function baseName(path?: string | null): string {
  if (!path) return "";
  const parts = path.split(/[/\\]/);
  return parts[parts.length - 1] || path;
}

export function folderLabel(path?: string | null): { name: string; parent: string } {
  if (!path) return { name: "", parent: "" };
  const parts = path.replace(/[\\/]+$/, "").split(/[/\\]/).filter(Boolean);
  const name = parts[parts.length - 1] || path;
  const parent = parts.length > 1 ? parts[parts.length - 2] : "";
  return { name, parent };
}

export function healthLabel(alerts: { level?: string }[], backendOk: boolean): string {
  if (!backendOk) return "Starting";
  if (alerts.some((alert) => alert.level === "critical")) return "Needs attention";
  if (alerts.length) return "Busy";
  return "Ready";
}
