function isTauriRuntime(): boolean {
  const w = window as any;
  return Boolean(w.__TAURI__ || w.__TAURI_INTERNALS__);
}

export async function pickFolders(): Promise<string[]> {
  try {
    if (isTauriRuntime()) {
      const mod = await import("@tauri-apps/plugin-dialog");
      const selected = await mod.open({ directory: true, multiple: true, title: "Choose folders" });
      if (Array.isArray(selected)) return selected.filter((value): value is string => typeof value === "string");
      if (typeof selected === "string") return [selected];
      return [];
    }
  } catch {
    return [];
  }
  const value = window.prompt("Enter folder path(s), separated by ; (example: C:\\Users\\Name\\Documents):");
  if (!value) return [];
  return value.split(/[;\n]+/).map((part) => part.trim()).filter(Boolean);
}
