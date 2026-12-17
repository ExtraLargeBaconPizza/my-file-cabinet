import { useState } from "react";
import { saveSettings } from "../../lib/api";
import { DOMAIN_OPTIONS } from "../../lib/constants";
import { useApp } from "../../store";
import { cx } from "../ui";
import { DomainStep } from "./DomainStep";
import { FoldersStep } from "./FoldersStep";
import { ModelDownloadStep } from "./ModelDownloadStep";
import { WelcomeStep } from "./WelcomeStep";

type Step = 1 | 2 | 3 | 4;

export function OnboardingFlow() {
  const { settings, setSettingsLocal } = useApp();
  const initialDomain = DOMAIN_OPTIONS.some((option) => option.key === settings?.domain_profile) ? String(settings?.domain_profile) : "other";
  const [step, setStep] = useState<Step>(1);
  const [domain, setDomain] = useState(initialDomain);
  const [domainBusy, setDomainBusy] = useState(false);
  const [domainError, setDomainError] = useState<string | null>(null);

  const saveDomainSelection = async (selectedDomain: string) => {
    if (domainBusy) return;
    setDomain(selectedDomain);
    setDomainError(null);
    setDomainBusy(true);
    try {
      const next = await saveSettings({ domain_profile: selectedDomain });
      if (settings) setSettingsLocal({ ...settings, ...next });
      setStep(3);
    } catch (e: any) {
      setDomainError(String(e?.message || e || "Could not save your selection. Please try again."));
    } finally {
      setDomainBusy(false);
    }
  };

  const complete = async () => {
    if (settings) setSettingsLocal({ ...settings, onboarding_complete: true, domain_profile: domain });
    try {
      const next = await saveSettings({ onboarding_complete: true, domain_profile: domain });
      if (settings) setSettingsLocal({ ...settings, ...next });
    } catch {
      /* keep the local transition even if the backend is briefly busy */
    }
  };

  return (
    <main className="flex min-h-full items-center justify-center bg-surface px-6 py-12 text-ink">
      <div className="w-full max-w-md">
        <div className="mb-8 flex items-center justify-center gap-1.5" aria-label={`Step ${step} of 4`}>
          {[1, 2, 3, 4].map((index) => (
            <span
              key={index}
              className={cx("h-1 rounded-full transition-colors", index === step ? "w-6 bg-brand" : "w-4 bg-line")}
            />
          ))}
        </div>
        <div key={step} className="fade-in">
          {step === 1 ? <WelcomeStep onNext={() => setStep(2)} /> : null}
          {step === 2 ? (
            <DomainStep initialDomain={domain} onContinue={saveDomainSelection} busy={domainBusy} error={domainError} />
          ) : null}
          {step === 3 ? <ModelDownloadStep onContinue={() => setStep(4)} /> : null}
          {step === 4 ? <FoldersStep onFinish={complete} onSkip={complete} /> : null}
        </div>
      </div>
    </main>
  );
}
