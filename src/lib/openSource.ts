import { apiBase } from "./api";

function isTauriRuntime(): boolean {
  const w = window as any;
  return Boolean(w.__TAURI__ || w.__TAURI_INTERNALS__);
}

export async function openSourceFile(path: string): Promise<void> {
  const normalized = path.trim();
  if (!normalized) throw new Error("No source file path available.");

  if (isTauriRuntime()) {
    try {
      const { open } = await import("@tauri-apps/plugin-shell");
      await open(normalized);
      return;
    } catch {
      // Fall through to the local content endpoint.
    }
  }

  const url = `${apiBase()}/api/files/content?path=${encodeURIComponent(normalized)}`;
  const link = document.createElement("a");
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  document.body.appendChild(link);
  link.click();
  link.remove();
}
