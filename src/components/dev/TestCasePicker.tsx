import { useEffect, useState } from "react";
import type { TestCase, TestCaseDomain } from "../../lib/api";
import { CheckIcon, XIcon } from "../ui";

export type DevCaseResult = {
  expectedAnswer?: string | null;
  correct?: boolean;
  reason?: string;
};

type Props = {
  domains: TestCaseDomain[];
  disabled?: boolean;
  result?: DevCaseResult | null;
  onSelect: (testCase: TestCase) => void;
};

function truncate(text: string, limit: number): string {
  const value = String(text || "").replace(/\s+/g, " ").trim();
  return value.length > limit ? `${value.slice(0, limit - 1)}…` : value;
}

export function TestCasePicker({ domains, disabled = false, result, onSelect }: Props) {
  const [domainId, setDomainId] = useState(domains[0]?.id || "");
  const [caseId, setCaseId] = useState("");

  useEffect(() => {
    if (!domains.some((domain) => domain.id === domainId)) {
      setDomainId(domains[0]?.id || "");
      setCaseId("");
    }
  }, [domains, domainId]);

  if (!domains.length) return null;
  const domain = domains.find((item) => item.id === domainId) || domains[0];
  const selectClass = "min-w-0 rounded-lg border border-line bg-surface px-2 py-1.5 text-xs text-ink outline-none disabled:cursor-not-allowed";
  const expectedAnswer = result?.expectedAnswer || "";
  const gradeTitle = `Expected: ${expectedAnswer}${result?.reason ? `\n${result.reason}` : ""}`;

  return (
    <div className="mb-2 flex flex-col gap-1.5 rounded-2xl border border-line bg-panel px-3 py-2 sm:flex-row sm:flex-wrap sm:items-center">
      <span className="shrink-0 font-mono text-[10px] uppercase tracking-[0.08em] text-muted">Dev · Test case</span>
      <select
        aria-label="Test case domain"
        value={domain?.id || ""}
        disabled={disabled}
        onChange={(event) => {
          setDomainId(event.target.value);
          setCaseId("");
        }}
        className={`${selectClass} sm:w-44`}
      >
        {domains.map((item) => (
          <option key={item.id} value={item.id}>
            {item.label} ({item.count})
          </option>
        ))}
      </select>
      <select
        aria-label="Test case"
        value={caseId}
        disabled={disabled}
        onChange={(event) => {
          const nextId = event.target.value;
          setCaseId(nextId);
          const found = domain?.cases.find((item) => item.id === nextId);
          if (found) onSelect(found);
        }}
        className={`${selectClass} flex-1`}
      >
        <option value="">Pick a question…</option>
        {(domain?.cases || []).map((item) => (
          <option key={item.id} value={item.id} title={item.expected_answer ? `Expected: ${item.expected_answer}` : undefined}>
            {item.id} — {truncate(item.question, 90)}
          </option>
        ))}
      </select>
      {expectedAnswer ? (
        <span
          className="inline-flex min-w-0 shrink items-center gap-1.5 font-mono text-[10px] leading-none text-muted sm:max-w-[22rem]"
          title={gradeTitle}
        >
          <span className="truncate">Expected: {expectedAnswer}</span>
          {typeof result?.correct === "boolean" ? (
            result.correct ? (
              <CheckIcon className="h-3.5 w-3.5 shrink-0 text-emerald-500" aria-label="Answer correct" />
            ) : (
              <XIcon className="h-3.5 w-3.5 shrink-0 text-red-500" aria-label="Answer incorrect" />
            )
          ) : null}
        </span>
      ) : null}
    </div>
  );
}
