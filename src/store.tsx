import React, { createContext, useContext, useEffect, useMemo, useState } from "react";
import { getHardware, getSettings, type HardwareResponse, type Settings } from "./lib/api";

export type ThemePreference = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";
export type FontSizePreference = "small" | "medium" | "large" | "xlarge";

const THEME_STORAGE_KEY = "myfilecabinet_theme";
const FONT_SIZE_STORAGE_KEY = "myfilecabinet_font_size";

function resolveTheme(preference: ThemePreference): ResolvedTheme {
  if (preference === "light" || preference === "dark") return preference;
  if (typeof window === "undefined") return "dark";
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function readThemePreference(): ThemePreference {
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === "light" || stored === "dark" || stored === "system") return stored;
  } catch {
    /* storage unavailable */
  }
  return "system";
}

function readFontSizePreference(): FontSizePreference {
  try {
    const stored = window.localStorage.getItem(FONT_SIZE_STORAGE_KEY);
    if (stored === "small" || stored === "medium" || stored === "large" || stored === "xlarge") return stored;
  } catch {
    /* storage unavailable */
  }
  return "medium";
}

type AppState = {
  settings: Settings | null;
  hardware: HardwareResponse | null;
  theme: ThemePreference;
  resolvedTheme: ResolvedTheme;
  fontSize: FontSizePreference;
  startupError: string | null;
  setTheme: (theme: ThemePreference) => void;
  setFontSize: (size: FontSizePreference) => void;
  refreshSettings: () => Promise<void>;
  refreshHardware: () => Promise<void>;
  retryStartup: () => Promise<void>;
  setSettingsLocal: (s: Settings) => void;
};

function startupErrorMessage(error: unknown): string {
  const err = error as { name?: string; message?: string } | null;
  const detail = err?.name === "AbortError"
    ? "The local backend did not respond in time."
    : String(err?.message || error || "The local backend is unavailable.");
  return `Could not connect to the local backend. ${detail} Make sure the app is fully started, then try again.`;
}

const Ctx = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [startupError, setStartupError] = useState<string | null>(null);
  const [hardware, setHardware] = useState<HardwareResponse | null>(null);
  const [theme, setThemeState] = useState<ThemePreference>(() => readThemePreference());
  const [resolvedTheme, setResolvedTheme] = useState<ResolvedTheme>(() => resolveTheme(readThemePreference()));
  const [fontSize, setFontSizeState] = useState<FontSizePreference>(() => readFontSizePreference());

  const setTheme = (next: ThemePreference) => {
    setThemeState(next);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      /* storage unavailable */
    }
  };

  const setFontSize = (next: FontSizePreference) => {
    setFontSizeState(next);
    try {
      window.localStorage.setItem(FONT_SIZE_STORAGE_KEY, next);
    } catch {
      /* storage unavailable */
    }
  };

  useEffect(() => {
    const apply = () => setResolvedTheme(resolveTheme(theme));
    apply();
    const media = window.matchMedia("(prefers-color-scheme: light)");
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, [theme]);

  useEffect(() => {
    document.documentElement.dataset.theme = resolvedTheme;
  }, [resolvedTheme]);

  useEffect(() => {
    document.documentElement.dataset.fontSize = fontSize;
  }, [fontSize]);

  const refreshSettings = async () => {
    setStartupError(null);
    try {
      setSettings(await getSettings());
    } catch (error) {
      setStartupError(startupErrorMessage(error));
      throw error;
    }
  };
  const refreshHardware = async () => {
    try { setHardware(await getHardware()); } catch { /* backend may be starting */ }
  };
  const retryStartup = async () => {
    setStartupError(null);
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 8000);
    try {
      setSettings(await getSettings(controller.signal));
    } catch (error) {
      setStartupError(startupErrorMessage(error));
    } finally {
      window.clearTimeout(timeout);
    }
  };

  useEffect(() => {
    let cancelled = false;
    let retryTimer: number | undefined;
    const startedAt = Date.now();
    const loadSettings = async () => {
      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 8000);
      try {
        const next = await getSettings(controller.signal);
        if (!cancelled) {
          setSettings(next);
          setStartupError(null);
        }
      } catch (error) {
        if (!cancelled) {
          if (Date.now() - startedAt > 8000) setStartupError(startupErrorMessage(error));
          retryTimer = window.setTimeout(() => void loadSettings(), 750);
        }
      } finally {
        window.clearTimeout(timeout);
      }
    };
    void loadSettings();
    void refreshHardware();
    return () => {
      cancelled = true;
      if (retryTimer !== undefined) window.clearTimeout(retryTimer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const value = useMemo(
    () => ({ settings, hardware, theme, resolvedTheme, fontSize, startupError, setTheme, setFontSize, refreshSettings, refreshHardware, retryStartup, setSettingsLocal: setSettings }),
    [settings, hardware, theme, resolvedTheme, fontSize, startupError],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside provider");
  return v;
}
