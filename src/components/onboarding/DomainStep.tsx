import { useState } from "react";
import { DOMAIN_OPTIONS } from "../../lib/constants";
import { ArrowRightIcon, Button, CheckIcon, LoaderIcon, cx } from "../ui";

type Props = {
  initialDomain: string;
  onContinue: (domain: string) => void | Promise<void>;
  busy?: boolean;
  error?: string | null;
};

export function DomainStep({ initialDomain, onContinue, busy = false, error = null }: Props) {
  const [domain, setDomain] = useState(initialDomain);

  return (
    <div className="w-full">
      <div>
        <h1 className="text-xl font-medium tracking-[-0.02em] text-ink">What's your line of work?</h1>
        <p className="mt-1.5 text-sm text-muted">We'll use this to optimize your AI experience for the way you work.</p>
      </div>

      <div className="mt-5 space-y-1.5" role="radiogroup" aria-label="Workspace">
        {DOMAIN_OPTIONS.map((option) => {
          const selected = domain === option.key;
          return (
            <button
              key={option.key}
              type="button"
              role="radio"
              aria-checked={selected}
              onClick={() => setDomain(option.key)}
              className={cx(
                "flex w-full items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors",
                selected ? "border-brand bg-raised" : "border-line bg-panel hover:bg-hover"
              )}
            >
              <span className="min-w-0 flex-1">
                <span className="block text-sm text-ink">{option.label}</span>
              </span>
              {selected ? <CheckIcon className="h-4 w-4 text-ink" /> : null}
            </button>
          );
        })}
      </div>

      {error ? <div className="mt-4 break-words text-xs leading-5 text-ink" role="alert">{error}</div> : null}

      <div className="mt-6 flex items-center justify-end gap-2">
        <Button onClick={() => void onContinue(domain)} disabled={busy}>
          {busy ? <LoaderIcon className="animate-spin" /> : null}
          {busy ? "Saving..." : "Continue"}
          {busy ? null : <ArrowRightIcon />}
        </Button>
      </div>
    </div>
  );
}
