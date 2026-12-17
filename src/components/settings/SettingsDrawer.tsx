import { useEffect, useState, type ReactNode } from "react";
import {
  addFoldersBatch, clearCache, getFolders, removeFolder,
  rescanFolder, retryFailedFolder, saveSettings,
  type Alert, type Folder, type IngestionProgress, type IngestionStatus,
} from "../../lib/api";
import { DOMAIN_OPTIONS } from "../../lib/constants";
import { useApp, type ThemePreference } from "../../store";
import { FolderList } from "../folders/FolderList";
import {
  Button, ChevronDownIcon, ConfirmDialog, IconButton, LoaderIcon, MonitorIcon, MoonIcon,
  SunIcon, TrashIcon, XIcon, cx,
} from "../ui";

type Props = {
  open: boolean;
  onClose: () => void;
  onChanged: () => void | Promise<void>;
  onClearChat: () => void | Promise<void>;
  backendOk: boolean;
  alerts: Alert[];
  ingestion: IngestionStatus | null;
  indexingProgress?: IngestionProgress | null;
  onPauseIndexing?: () => void | Promise<void>;
  onResumeIndexing?: () => void | Promise<void>;
  onCancelIndexing?: () => void | Promise<void>;
};

const THEME_OPTIONS: Array<{ key: ThemePreference; label: string; icon: ReactNode }> = [
  { key: "system", label: "System", icon: <MonitorIcon className="h-3.5 w-3.5" /> },
  { key: "light", label: "Light", icon: <SunIcon className="h-3.5 w-3.5" /> },
  { key: "dark", label: "Dark", icon: <MoonIcon className="h-3.5 w-3.5" /> },
];

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="mb-2 text-xs font-medium text-muted">{title}</h2>
      {children}
    </section>
  );
}

export function SettingsDrawer({ open, onClose, onChanged, onClearChat, backendOk, alerts, ingestion, indexingProgress = null, onPauseIndexing, onResumeIndexing, onCancelIndexing }: Props) {
  const { settings, theme, setTheme, setSettingsLocal } = useApp();
  const [folders, setFolders] = useState<Folder[]>([]);
  const [folderBusy, setFolderBusy] = useState(false);
  const [retryingId, setRetryingId] = useState<number | null>(null);
  const [folderError, setFolderError] = useState<string | null>(null);
  const [clearing, setClearing] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

  const refreshFolders = async () => {
    try { setFolders((await getFolders()).folders); } catch { return; }
  };

  useEffect(() => {
    if (!open) return;
    setFolderError(null);
    void refreshFolders();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    void refreshFolders();
    const timer = window.setInterval(() => { void refreshFolders(); }, 2000);
    return () => window.clearInterval(timer);
  }, [open, indexingProgress?.status, indexingProgress?.active_folder]);

  const workspaceValue = DOMAIN_OPTIONS.some((option) => option.key === settings?.domain_profile) ? String(settings?.domain_profile) : "other";

  const handleAddFolders = async (paths: string[]) => {
    if (!paths.length) return;
    setFolderError(null);
    setFolderBusy(true);
    try {
      await addFoldersBatch(paths);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setFolderBusy(false);
    }
  };

  const handleRemoveFolder = async (id: number) => {
    setFolderError(null);
    setFolderBusy(true);
    try {
      await removeFolder(id);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setFolderBusy(false);
    }
  };

  const handleRetryFolder = async (id: number) => {
    setFolderError(null);
    setRetryingId(id);
    try {
      await rescanFolder(id);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setRetryingId(null);
    }
  };

  const handleRetryFailed = async (id: number) => {
    setFolderError(null);
    setRetryingId(id);
    try {
      await retryFailedFolder(id);
      await refreshFolders();
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    } finally {
      setRetryingId(null);
    }
  };

  const handleDomainChange = async (value: string) => {
    try {
      const next = await saveSettings({ domain_profile: value });
      if (settings) setSettingsLocal({ ...settings, ...next });
      await onChanged();
    } catch (e: any) {
      setFolderError(String(e?.message || e));
    }
  };

  const handleClearCache = async () => {
    setClearing(true);
    try {
      await clearCache();
      await onClearChat();
      await onChanged();
    } finally {
      setClearing(false);
      setConfirmClearOpen(false);
    }
  };

  if (!open) return null;

  return (
    <>
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={onClose} aria-hidden="true" />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Settings"
        className="fade-in relative flex max-h-[86vh] w-full max-w-lg flex-col overflow-hidden rounded-2xl border border-line bg-panel text-ink shadow-2xl"
      >
        <div className="flex shrink-0 items-center justify-between border-b border-line px-5 py-3.5">
          <h1 className="text-sm font-medium">Settings</h1>
          <IconButton size="sm" onClick={onClose} aria-label="Close settings" title="Close">
            <XIcon className="h-4 w-4" />
          </IconButton>
        </div>

        <div className="scrollbar-thin flex-1 space-y-6 overflow-auto p-5">
          <Section title="Appearance">
            <div className="grid grid-cols-3 gap-1 rounded-xl border border-line bg-surface p-1" role="radiogroup" aria-label="Theme">
              {THEME_OPTIONS.map((option) => {
                const selected = theme === option.key;
                return (
                  <button
                    key={option.key}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    onClick={() => setTheme(option.key)}
                    className={cx(
                      "inline-flex items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs transition-colors",
                      selected ? "bg-raised text-ink" : "text-muted hover:text-ink"
                    )}
                  >
                    {option.icon}
                    {option.label}
                  </button>
                );
              })}
            </div>
          </Section>

          <Section title="Folders">
            <FolderList
              folders={folders}
              onAdd={handleAddFolders}
              onRemove={handleRemoveFolder}
              onRetry={handleRetryFolder}
              onRetryFailed={handleRetryFailed}
              busy={folderBusy}
              retryingId={retryingId}
              error={folderError}
              activeFolder={indexingProgress?.active_folder || null}
              indexingStatus={indexingProgress?.status || null}
              progress={indexingProgress}
              onPause={onPauseIndexing}
              onResume={onResumeIndexing}
              onCancel={onCancelIndexing}
            />
          </Section>

          <Section title="Workspace">
            <div className="relative">
              <select
                aria-label="Workspace"
                value={workspaceValue}
                onChange={(event) => void handleDomainChange(event.target.value)}
                className="w-full appearance-none rounded-xl border border-line bg-surface py-2 pl-3 pr-10 text-sm text-ink"
              >
                {DOMAIN_OPTIONS.map((option) => (
                  <option key={option.key} value={option.key} className="bg-panel text-ink">{option.label}</option>
                ))}
              </select>
              <ChevronDownIcon className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
            </div>
          </Section>

          <Section title="Conversations">
            <Button variant="secondary" size="sm" className="w-full" onClick={() => setConfirmClearOpen(true)} disabled={clearing}>
              {clearing ? <LoaderIcon className="animate-spin" /> : <TrashIcon />}
              {clearing ? "Deleting..." : "Delete All Conversations"}
            </Button>
          </Section>
        </div>
      </div>
    </div>
    <ConfirmDialog
      open={confirmClearOpen}
      title="Delete All Conversations"
      message="Delete all conversations? This cannot be undone."
      confirmLabel={clearing ? "Deleting..." : "Delete All"}
      busy={clearing}
      onConfirm={handleClearCache}
      onCancel={() => setConfirmClearOpen(false)}
    />
    </>
  );
}
