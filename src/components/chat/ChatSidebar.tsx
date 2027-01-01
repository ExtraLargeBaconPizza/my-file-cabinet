import type { Alert, ChatSession } from "../../lib/api";
import { AlertIcon, Button, FolderIcon, IconButton, PanelLeftCloseIcon, PanelLeftOpenIcon, PlusIcon, SettingsIcon, TrashIcon, cx } from "../ui";

type Props = {
  sessions: ChatSession[];
  activeSessionId: number | null;
  alerts: Alert[];
  onNewChat: () => void;
  onOpenFolders: () => void;
  onOpenSession: (id: number) => void | Promise<void>;
  onDeleteSession: (id: number) => void;
  onOpenSettings: () => void;
  onOptimizeMemory: () => void | Promise<void>;
  collapsed?: boolean;
  onToggleCollapsed?: () => void;
};

export function ChatSidebar({
  sessions,
  activeSessionId,
  alerts,
  onNewChat,
  onOpenFolders,
  onOpenSession,
  onDeleteSession,
  onOpenSettings,
  onOptimizeMemory,
  collapsed = false,
  onToggleCollapsed,
}: Props) {
  if (collapsed) {
    return (
      <aside className="flex w-12 shrink-0 flex-col border-r border-line bg-panel">
        <div className="flex h-12 shrink-0 items-center justify-center border-b border-line">
          {onToggleCollapsed ? (
            <IconButton
              variant="secondary"
              size="sm"
              className="h-8 w-8"
              onClick={onToggleCollapsed}
              aria-label="Expand sidebar"
              title="Expand sidebar"
            >
              <PanelLeftOpenIcon className="h-4 w-4" />
            </IconButton>
          ) : null}
        </div>
        <div className="flex flex-1 flex-col items-center gap-1 px-1.5 py-3">
          <IconButton
            variant="primary"
            size="sm"
            className="h-8 w-8"
            onClick={onNewChat}
            aria-label="New chat"
            title="New chat"
          >
            <PlusIcon className="h-4 w-4" />
          </IconButton>
          <div className="flex-1" />
          <IconButton
            variant="secondary"
            size="sm"
            className="h-8 w-8"
            onClick={onOpenFolders}
            aria-label="Folders"
            title="Folders"
          >
            <FolderIcon className="h-4 w-4" />
          </IconButton>
          <IconButton
            variant="secondary"
            size="sm"
            className="h-8 w-8"
            onClick={onOpenSettings}
            aria-label="Settings"
            title="Settings"
          >
            <SettingsIcon className="h-4 w-4" />
          </IconButton>
        </div>
      </aside>
    );
  }

  return (
    <aside className="flex w-60 shrink-0 flex-col border-r border-line bg-panel">
      <div className="flex h-12 shrink-0 items-center justify-end border-b border-line px-3">
        {onToggleCollapsed ? (
          <IconButton
            variant="secondary"
            size="sm"
            className="h-8 w-8"
            onClick={onToggleCollapsed}
            aria-label="Collapse sidebar"
            title="Collapse sidebar"
          >
            <PanelLeftCloseIcon className="h-4 w-4" />
          </IconButton>
        ) : null}
      </div>
      <div className="px-3 py-4">
        <Button className="w-full" onClick={onNewChat}>
          <PlusIcon />
          New chat
        </Button>
      </div>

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

        {alerts.length > 0 ? (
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

      <div className="border-t border-line p-2">
        <button
          type="button"
          onClick={onOpenFolders}
          className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-sm text-muted transition-colors hover:bg-hover hover:text-ink"
        >
          <FolderIcon />
          Folders
        </button>
        <button
          type="button"
          onClick={onOpenSettings}
          className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-sm text-muted transition-colors hover:bg-hover hover:text-ink"
        >
          <SettingsIcon />
          Settings
        </button>
      </div>
    </aside>
  );
}
