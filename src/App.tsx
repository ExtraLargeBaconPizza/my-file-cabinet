import { useState } from "react";
import { AppProvider, useApp } from "./store";
import { OnboardingFlow } from "./components/onboarding/OnboardingFlow";
import { SettingsDrawer } from "./components/settings/SettingsDrawer";
import { FolderManager } from "./components/folders/FolderManager";
import { TestCasePicker } from "./components/dev/TestCasePicker";
import { ChatComposer } from "./components/chat/ChatComposer";
import { ChatHeader } from "./components/chat/ChatHeader";
import { ChatMessageList } from "./components/chat/ChatMessageList";
import { ProcessingNotice, WarningsBanner } from "./components/chat/ChatNotices";
import { ChatSidebar } from "./components/chat/ChatSidebar";
import { SourceViewer } from "./components/chat/SourceViewer";
import { Button, ConfirmDialog, MyFileCabiNetMark } from "./components/ui";
import { useBackendOverview } from "./hooks/useBackendOverview";
import { useChatController } from "./hooks/useChatController";
import { optimizeMemory } from "./lib/api";

function AppInner() {
  const { settings, hardware, refreshHardware, startupError, retryStartup } = useApp();
  const {
    backendOk,
    folders,
    indexingProgress,
    progressStale,
    warnings,
    alerts,
    runtimeConfig,
    testCaseDomains,
    indexingBusy,
    indexingPaused,
    refreshAll,
    handlePauseIndexing,
    handleResumeIndexing,
    handleCancelIndexing,
  } = useBackendOverview(refreshHardware);
  const chat = useChatController(backendOk);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [foldersOpen, setFoldersOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const devMode = runtimeConfig?.profile === "dev";
  const chatDuringIndexing = hardware?.hardware_plan?.residency?.chat_during_indexing;
  const blockChatForIndexing = Boolean(indexingBusy && chatDuringIndexing === false);

  if (!settings) {
    return (
      <div className="flex h-full items-center justify-center bg-surface px-6 text-center text-sm text-muted">
        {startupError ? (
          <div className="max-w-md">
            <div className="text-base font-medium text-ink">MyFileCabiNet could not start</div>
            <p className="mt-2 break-words leading-6">{startupError}</p>
            <Button className="mt-4" variant="secondary" onClick={() => void retryStartup()}>Try again</Button>
          </div>
        ) : (
          <div className="loading-screen-enter flex flex-col items-center gap-4">
            <MyFileCabiNetMark className="loading-mark h-10 w-10" />
            <div className="flex items-center gap-1.5">
              <span>Starting MyFileCabiNet</span>
              <span className="inline-flex items-center gap-0.5" aria-hidden="true">
                <span className="loading-dot h-1 w-1 rounded-full bg-subtle" />
                <span className="loading-dot h-1 w-1 rounded-full bg-subtle" />
                <span className="loading-dot h-1 w-1 rounded-full bg-subtle" />
              </span>
            </div>
          </div>
        )}
      </div>
    );
  }

  if (!settings.onboarding_complete) {
    return (
      <OnboardingFlow
        folders={folders}
        progress={indexingProgress}
        progressStale={progressStale}
        onRefresh={refreshAll}
        onPause={handlePauseIndexing}
        onResume={handleResumeIndexing}
        onCancel={handleCancelIndexing}
      />
    );
  }

  const lastDevAnswer = [...chat.messages].reverse().find((message) => message.role === "assistant" && message.devCaseId);
  const devCaseResult = lastDevAnswer ? {
    expectedAnswer: lastDevAnswer.devExpectedAnswer,
    correct: lastDevAnswer.devGrade?.correct,
    reason: lastDevAnswer.devGrade?.reason,
  } : null;
  const testCasePicker = runtimeConfig?.test_case_selection && testCaseDomains.length > 0 ? (
    <TestCasePicker
      domains={testCaseDomains}
      disabled={chat.busy || blockChatForIndexing}
      result={devCaseResult}
      onSelect={chat.handleTestCaseSelect}
    />
  ) : null;

  const composer = (
    <ChatComposer
      input={chat.input}
      onInputChange={chat.setInput}
      onSend={chat.onSend}
      busy={chat.busy}
      onStop={chat.stopChat}
      disabled={blockChatForIndexing}
      disabledReason="Indexing is using the graphics memory. Chat will be available when it finishes."
      textareaRef={chat.composerRef}
    />
  );

  const warningsBanner = <WarningsBanner warnings={warnings} />;
  const processingNotice = (
    <ProcessingNotice indexingBusy={indexingBusy} indexingPaused={indexingPaused} chatBlocked={blockChatForIndexing} />
  );

  const handleOptimizeMemory = async () => {
    await optimizeMemory();
    await refreshAll();
  };

  return (
    <>
      <div className="flex h-full bg-surface text-ink">
        <ChatSidebar
          sessions={chat.sessions}
          activeSessionId={chat.sessionId}
          alerts={alerts}
          showMemoryWarning={devMode}
          onNewChat={chat.startNewChat}
          onOpenFolders={() => setFoldersOpen(true)}
          onOpenSession={chat.openChat}
          onDeleteSession={chat.setDeleteSessionId}
          onOpenSettings={() => setDrawerOpen(true)}
          onOptimizeMemory={handleOptimizeMemory}
          collapsed={sidebarCollapsed}
          onToggleCollapsed={() => setSidebarCollapsed((collapsed) => !collapsed)}
        />

        <main className="flex min-w-0 flex-1 flex-col">
          <ChatHeader
            chatTitle={chat.chatTitle}
            indexingProgress={indexingProgress}
            onPauseIndexing={handlePauseIndexing}
            onResumeIndexing={handleResumeIndexing}
          />

          <div className="flex min-h-0 flex-1">
            <section className="flex min-w-0 flex-1 flex-col">
              {chat.messages.length === 0 ? (
                <div className="fade-in flex min-h-0 flex-1 flex-col items-center justify-center px-6 pb-24 pt-6">
                  <div className="w-full max-w-2xl">
                    <div className="mb-8 flex flex-col items-center text-center">
                      <MyFileCabiNetMark className="h-14 w-14" />
                      <h1 className="mt-5 text-2xl font-medium tracking-[-0.02em] text-ink">What can I help you find?</h1>
                      <p className="mt-2 text-sm text-muted">Everything runs and stays on this computer.</p>
                    </div>
                    {warningsBanner}
                    {processingNotice}
                    {testCasePicker}
                    {composer}
                  </div>
                </div>
              ) : (
                <>
                  <ChatMessageList
                    messages={chat.messages}
                    busy={chat.busy}
                    statusLine={chat.statusLine}
                    onOpenCitation={chat.openCitation}
                    onDeeperSearch={chat.onDeeperSearch}
                  />

                  <div className="bg-surface px-6 pb-6 pt-2">
                    <div className="mx-auto max-w-3xl">
                      {warningsBanner}
                      {processingNotice}
                      {testCasePicker}
                      {composer}
                    </div>
                  </div>
                </>
              )}
            </section>

            <SourceViewer source={chat.activeCitation} onClose={chat.closeCitation} />
          </div>
        </main>
      </div>

      <FolderManager
        open={foldersOpen}
        onClose={() => setFoldersOpen(false)}
        onChanged={refreshAll}
        onOpenFile={(citation) => {
          chat.openCitation(citation);
          setFoldersOpen(false);
        }}
        indexingProgress={indexingProgress}
        progressStale={progressStale}
        onPauseIndexing={handlePauseIndexing}
        onResumeIndexing={handleResumeIndexing}
        onCancelIndexing={handleCancelIndexing}
      />

      <SettingsDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        onChanged={refreshAll}
        onClearChat={chat.handleClearChat}
      />

      <ConfirmDialog
        open={chat.deleteSessionId !== null}
        title="Delete conversation"
        message={`Delete "${chat.sessions.find((session) => session.id === chat.deleteSessionId)?.title || "New chat"}"? This cannot be undone.`}
        confirmLabel={chat.deletingSession ? "Deleting..." : "Delete"}
        busy={chat.deletingSession}
        onConfirm={chat.handleDeleteSession}
        onCancel={() => chat.setDeleteSessionId(null)}
      />
    </>
  );
}

export default function App() {
  return <AppProvider><AppInner /></AppProvider>;
}
