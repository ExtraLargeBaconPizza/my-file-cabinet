import { useEffect } from "react";
import { useApp } from "../../store";
import { tierDescription } from "../../lib/constants";
import { ArrowRightIcon, Button, CheckIcon, LoaderIcon, MyFileCabiNetMark } from "../ui";

export function WelcomeStep({ onNext }: { onNext: () => void | Promise<void> }) {
  const { hardware, refreshHardware } = useApp();

  useEffect(() => {
    if (!hardware) void refreshHardware();
  }, [hardware, refreshHardware]);

  const tier = hardware?.model_selection;
  const ready = Boolean(hardware);

  return (
    <div className="w-full">
      <div className="flex flex-col items-center text-center">
        <MyFileCabiNetMark className="h-12 w-12" />
        <h1 className="mt-5 text-2xl font-medium tracking-[-0.02em] text-ink">MyFileCabiNet</h1>
        <p className="mt-2 text-sm leading-6 text-muted">The private filing cabinet that thinks</p>
      </div>

      <div className="mt-8 flex items-center gap-3 rounded-2xl border border-line bg-panel p-4">
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-line text-ink">
          {ready ? <CheckIcon className="h-4 w-4" /> : <LoaderIcon className="h-4 w-4 animate-spin" />}
        </span>
        <div className="min-w-0">
          <div className="text-sm font-medium text-ink">{ready ? "Hardware Evaluated" : "Checking your computer..."}</div>
          <div className="mt-0.5 text-xs leading-5 text-muted">{tierDescription(tier?.tier)}</div>
        </div>
      </div>

      <Button className="mt-8 w-full" onClick={() => void onNext()}>
        Get started
        <ArrowRightIcon />
      </Button>
    </div>
  );
}
