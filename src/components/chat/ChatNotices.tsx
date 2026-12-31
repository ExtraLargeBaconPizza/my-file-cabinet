import { AlertIcon, LoaderIcon } from "../ui";

type WarningsBannerProps = {
  warnings: string[];
};

export function WarningsBanner({ warnings }: WarningsBannerProps) {
  if (warnings.length === 0) return null;
  return (
    <div className="mb-2 rounded-xl border border-line bg-panel px-3 py-2 text-xs text-muted">
      <div className="flex items-start gap-2">
        <AlertIcon className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        <div className="min-w-0 flex-1">
          <div className="text-ink">Some files could not be fully read.</div>
          <ul className="mt-1 space-y-1">
            {warnings.slice(-3).reverse().map((warning, index) => (
              <li key={index} className="break-words leading-5">{warning}</li>
            ))}
          </ul>
          {warnings.length > 3 ? <div className="mt-1">+{warnings.length - 3} more warnings. Open the status overview for details.</div> : null}
        </div>
      </div>
    </div>
  );
}

type ProcessingNoticeProps = {
  indexingBusy: boolean;
  indexingPaused: boolean;
  chatBlocked?: boolean;
};

export function ProcessingNotice({ indexingBusy, indexingPaused, chatBlocked = false }: ProcessingNoticeProps) {
  if (!indexingBusy) return null;
  const message = chatBlocked
    ? "File processing is using the graphics memory. You can ask questions as soon as it finishes."
    : indexingPaused
      ? "File processing is paused. You can still ask about files that are already indexed."
      : "Processing your files in the background. You can keep chatting.";
  return (
    <div className="mb-2 flex items-center gap-2 text-xs text-muted" aria-live="polite">
      <LoaderIcon className="h-3.5 w-3.5 shrink-0 animate-spin" />
      <span>{message}</span>
    </div>
  );
}
