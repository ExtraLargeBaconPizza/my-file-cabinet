export function tierDescription(tier?: string): string {
  if (!tier) return "Checking your computer and getting everything ready...";
  return "The ideal model settings have been selected for your device";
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
