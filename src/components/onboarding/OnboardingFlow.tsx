import { useState } from "react";
import { saveSettings, type Folder, type IngestionProgress } from "../../lib/api";
import { useApp } from "../../store";
import { cx } from "../ui";
import { FoldersStep } from "./FoldersStep";
import { ModelDownloadStep } from "./ModelDownloadStep";
import { WelcomeStep } from "./WelcomeStep";

type Step = 1 | 2 | 3;

type Props = {
  folders: Folder[];
  progress: IngestionProgress | null;
  progressStale?: boolean;
  onRefresh: () => void | Promise<void>;
  onPause: () => void | Promise<void>;
  onResume: () => void | Promise<void>;
  onCancel: () => void | Promise<void>;
};

export function OnboardingFlow({ folders, progress, progressStale = false, onRefresh, onPause, onResume, onCancel }: Props) {
  const { settings, setSettingsLocal } = useApp();
  const [step, setStep] = useState<Step>(1);

  const complete = async () => {
    if (settings) setSettingsLocal({ ...settings, onboarding_complete: true });
    try {
      const next = await saveSettings({ onboarding_complete: true });
      if (settings) setSettingsLocal({ ...settings, ...next });
    } catch {
      /* keep the local transition even if the backend is briefly busy */
    }
  };

  return (
    <main className="flex min-h-full items-center justify-center bg-surface px-6 py-12 text-ink">
      <div className="w-full max-w-md">
        <div className="mb-8 flex items-center justify-center gap-1.5" aria-label={`Step ${step} of 3`}>
          {[1, 2, 3].map((index) => (
            <span
              key={index}
              className={cx("h-1 rounded-full transition-colors", index === step ? "w-6 bg-brand" : "w-4 bg-line")}
            />
          ))}
        </div>
        <div key={step} className="fade-in">
          {step === 1 ? <WelcomeStep onNext={() => setStep(2)} /> : null}
          {step === 2 ? <ModelDownloadStep onContinue={() => setStep(3)} /> : null}
          {step === 3 ? (
            <FoldersStep
              folders={folders}
              progress={progress}
              progressStale={progressStale}
              onRefresh={onRefresh}
              onPause={onPause}
              onResume={onResume}
              onCancel={onCancel}
              onFinish={complete}
              onSkip={complete}
            />
          ) : null}
        </div>
      </div>
    </main>
  );
}
