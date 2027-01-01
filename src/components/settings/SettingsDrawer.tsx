import { useState, type ReactNode } from "react";
import { clearCache } from "../../lib/api";
import { useApp, type FontSizePreference, type ThemePreference } from "../../store";
import {
  Button, ConfirmDialog, IconButton, LoaderIcon, MonitorIcon, MoonIcon,
  SunIcon, TrashIcon, XIcon, cx,
} from "../ui";

type Props = {
  open: boolean;
  onClose: () => void;
  onChanged: () => void | Promise<void>;
  onClearChat: () => void | Promise<void>;
};

const THEME_OPTIONS: Array<{ key: ThemePreference; label: string; icon: ReactNode }> = [
  { key: "system", label: "System", icon: <MonitorIcon className="h-3.5 w-3.5" /> },
  { key: "light", label: "Light", icon: <SunIcon className="h-3.5 w-3.5" /> },
  { key: "dark", label: "Dark", icon: <MoonIcon className="h-3.5 w-3.5" /> },
];

const FONT_SIZE_OPTIONS: Array<{ key: FontSizePreference; label: string }> = [
  { key: "small", label: "Small" },
  { key: "medium", label: "Medium" },
  { key: "large", label: "Large" },
  { key: "xlarge", label: "Extra Large" },
];

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="mb-2 text-xs font-medium text-muted">{title}</h2>
      {children}
    </section>
  );
}

export function SettingsDrawer({ open, onClose, onChanged, onClearChat }: Props) {
  const { theme, setTheme, fontSize, setFontSize } = useApp();
  const [clearing, setClearing] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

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

          <Section title="Text size">
            <div className="grid grid-cols-4 gap-1 rounded-xl border border-line bg-surface p-1" role="radiogroup" aria-label="Text size">
              {FONT_SIZE_OPTIONS.map((option) => {
                const selected = fontSize === option.key;
                return (
                  <button
                    key={option.key}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    onClick={() => setFontSize(option.key)}
                    className={cx(
                      "inline-flex items-center justify-center rounded-lg px-2 py-1.5 text-xs transition-colors",
                      selected ? "bg-raised text-ink" : "text-muted hover:text-ink"
                    )}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>
          </Section>

          <Section title="Conversations">
            <Button variant="secondary" className="w-full" onClick={() => setConfirmClearOpen(true)} disabled={clearing}>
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
