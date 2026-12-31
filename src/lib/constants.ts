import type { HardwarePlan } from "./api";

export function planDescription(plan?: HardwarePlan | null): string {
  const llm = plan?.llm;
  if (!plan || !llm) return "Checking your computer and getting everything ready...";
  const model = llm.name || "Qwen";
  const quant = llm.quant ? ` (${llm.quant})` : "";
  const context = llm.n_ctx ? `${Math.round(llm.n_ctx / 1024)}K context` : "";
  const device = plan.device?.name || "your device";
  if (llm.target === "hybrid") {
    return `${model}${quant} with ${context} — optimized for ${device} with part of the model in system RAM`;
  }
  return `${model}${quant}${context ? ` with ${context}` : ""} — optimized for ${device}`;
}

export function formatBytes(bytes?: number | null): string {
  const value = Number(bytes || 0);
  if (!Number.isFinite(value) || value <= 0) return "0 B";
  if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(2)} GB`;
  if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MB`;
  if (value >= 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${Math.round(value)} B`;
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
