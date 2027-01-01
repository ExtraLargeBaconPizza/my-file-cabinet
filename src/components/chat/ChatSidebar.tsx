import type { Alert, ChatSession } from "../../lib/api";
import { AlertIcon, Button, FolderIcon, IconButton, PanelLeftCloseIcon, PanelLeftOpenIcon, PlusIcon, SettingsIcon, TrashIcon, cx } from "../ui";

type Props = {
  sessions: ChatSession[];
  activeSessionId: number | null;
  alerts: Alert[];
  showMemoryWarning: boolean;
  onNewChat: () => void;
  onOpenFolders: () => void;
  onOpenSession: (id: number) => void | Promise<void>;
  onDeleteSession: (id: number) => void;
  onOpenSettings: () => void;
  onOptimizeMemory: () => void | Promise<void>;
  collapsed?: boolean;
  onToggleCollapsed?: () => void;
};

const labelClass = (collapsed: boolean) =>
  cx(
    "overflow-hidden whitespace-nowrap transition-all duration-200 ease-out",
    collapsed ? "max-w-0 opacity-0" : "max-w-[160px] opacity-100"
  );

export function ChatSidebar({
  sessions,
  activeSessionId,
  alerts,
  showMemoryWarning,
  onNewChat,
  onOpenFolders,
  onOpenSession,
  onDeleteSession,
  onOpenSettings,
  onOptimizeMemory,
  collapsed = false,
  onToggleCollapsed,
}: Props) {
  return (
    <aside
      className={cx(
        "flex shrink-0 flex-col overflow-hidden border-r border-line bg-panel transition-[width] duration-200 ease-out",
        collapsed ? "w-[3.25rem]" : "w-60"
      )}
    >
      <div className="flex h-12 shrink-0 items-center justify-end border-b border-line px-2">
        {onToggleCollapsed ? (
          <IconButton
            variant="secondary"
            size="sm"
            className="h-9 w-9"
            onClick={onToggleCollapsed}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <PanelLeftOpenIcon className="h-4 w-4" /> : <PanelLeftCloseIcon className="h-4 w-4" />}
          </IconButton>
        ) : null}
      </div>

      <div className="shrink-0 px-2 py-4">
        <button
          type="button"
          onClick={onNewChat}
          aria-label="New chat"
          title="New chat"
          className={cx(
            "inline-flex h-9 items-center justify-start gap-2 overflow-hidden rounded-xl border border-brand bg-brand pl-[calc(0.625rem-1px)] pr-2 text-sm font-medium text-onbrand transition-[width] duration-200 ease-out hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-2 focus-visible:ring-offset-surface",
            collapsed ? "w-9" : "w-full"
          )}
        >
          <PlusIcon className="h-4 w-4 shrink-0" />
          <span className={labelClass(collapsed)}>New chat</span>
        </button>
      </div>

      {collapsed ? (
        <div className="flex-1" />
      ) : (
        <div className="scrollbar-thin flex-1 overflow-auto px-3">
          <div className="space-y-0.5">
            {sessions.map((session) => (
              <div
                key={session.id}
                className={cx(
                  "group flex w-full items-center rounded-lg transition-colors",
                  activeSessionId === session.id ? "bg-raised text-ink" : "text-muted hover:bg-hover hover:text-ink"
                )}
              >
                <button
                  type="button"
                  onClick={() => void onOpenSession(session.id)}
                  title={session.title}
                  className="min-w-0 flex-1 px-2.5 py-2 text-left text-xs"
                >
                  <span className="block truncate">{session.title || "New chat"}</span>
                </button>
                <IconButton
                  size="sm"
                  onClick={() => onDeleteSession(session.id)}
                  aria-label={`Delete ${session.title || "conversation"}`}
                  title="Delete conversation"
                  className="mr-1 h-6 w-6 opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
                >
                  <TrashIcon className="h-3.5 w-3.5" />
                </IconButton>
              </div>
            ))}
            {sessions.length === 0 ? <div className="px-2.5 py-2 text-xs text-muted">No chats yet</div> : null}
          </div>

          {showMemoryWarning && alerts.length > 0 ? (
            <div className="mt-3 rounded-xl border border-line bg-surface p-3">
              <div className="flex items-start gap-2 text-xs text-ink">
                <AlertIcon className="mt-0.5 h-3.5 w-3.5 text-muted" />
                <span className="leading-5">Your computer is busy. Responses may be slower.</span>
              </div>
              <Button variant="secondary" size="sm" className="mt-2.5 w-full" onClick={() => void onOptimizeMemory()}>
                Free up memory
              </Button>
            </div>
          ) : null}
        </div>
      )}

      <div className="shrink-0 space-y-1 border-t border-line p-2">
        <button
          type="button"
          onClick={onOpenFolders}
          aria-label="Folders"
          title="Folders"
          className={cx(
            "flex h-9 items-center justify-start gap-2.5 overflow-hidden rounded-xl pl-2.5 pr-2 text-sm text-muted transition-[width] duration-200 ease-out hover:bg-hover hover:text-ink",
            collapsed ? "w-9" : "w-full"
          )}
        >
          <FolderIcon className="h-4 w-4 shrink-0" />
          <span className={labelClass(collapsed)}>Folders</span>
        </button>
        <button
          type="button"
          onClick={onOpenSettings}
          aria-label="Settings"
          title="Settings"
          className={cx(
            "flex h-9 items-center justify-start gap-2.5 overflow-hidden rounded-xl pl-2.5 pr-2 text-sm text-muted transition-[width] duration-200 ease-out hover:bg-hover hover:text-ink",
            collapsed ? "w-9" : "w-full"
          )}
        >
          <SettingsIcon className="h-4 w-4 shrink-0" />
          <span className={labelClass(collapsed)}>Settings</span>
        </button>
      </div>
    </aside>
  );
}
