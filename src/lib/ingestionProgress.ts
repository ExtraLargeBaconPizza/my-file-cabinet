import { baseName } from "./constants";
import type { IngestionProgress } from "./api";

export const EMPTY_INGESTION_PROGRESS: IngestionProgress = {
  status: "idle",
  phase: "idle",
  total_files: 0,
  processed_files: 0,
  folders: [],
  current_file: null,
  active_files: [],
  warnings: [],
  percent: 0,
};

export function progressRevision(progress: Partial<IngestionProgress> | null | undefined): number {
  const value = Number(progress?.revision);
  return Number.isFinite(value) ? value : -1;
}

export function mergeProgressSnapshot(
  current: IngestionProgress | null,
  incoming: Partial<IngestionProgress> | null | undefined,
): IngestionProgress | null {
  if (!incoming) return current;
  const currentRevision = progressRevision(current);
  const incomingRevision = progressRevision(incoming);
  if (current && incomingRevision >= 0 && incomingRevision < currentRevision) {
    return current;
  }
  return {
    ...(current || EMPTY_INGESTION_PROGRESS),
    ...incoming,
    folders: incoming.folders ?? current?.folders ?? [],
    warnings: incoming.warnings ?? current?.warnings ?? [],
  } as IngestionProgress;
}

export function isProgressActive(progress: IngestionProgress | null | undefined): boolean {
  return ["indexing", "paused", "error"].includes(progress?.status || "");
}

function phaseLabel(phase?: string | null): string {
  switch (phase) {
    case "discovering":
      return "Finding files";
    case "scanning":
      return "Checking library";
    case "processing":
      return "Updating files";
    case "finalizing":
      return "Finishing up";
    default:
      return "Updating files";
  }
}

function phaseDetail(progress: IngestionProgress): string {
  const total = Math.max(0, Number(progress.total_files || 0));
  const processed = Math.max(0, Number(progress.processed_files || 0));
  const discovered = Math.max(0, Number(progress.discovered_files || 0));
  switch (progress.phase) {
    case "discovering":
      return discovered > 0 ? `${discovered} ${discovered === 1 ? "file" : "files"} found so far` : "Looking through your folders";
    case "scanning":
      return total > 0 ? `${processed} of ${total} ${total === 1 ? "file" : "files"} checked` : "Preparing to check files";
    case "finalizing":
      return "Saving changes and refreshing search";
    case "processing":
    default:
      return total > 0 ? `${processed} of ${total} ${total === 1 ? "file" : "files"} updated` : "Preparing files to update";
  }
}

export type ProgressDescription = {
  status: string;
  label: string;
  detail: string;
  activeFile: string | null;
  activeStage: string | null;
  meta: string;
  percent: number | null;
  indeterminate: boolean;
  compact: string;
};

export function describeProgress(progress: IngestionProgress | null | undefined): ProgressDescription {
  const status = progress?.status || "idle";
  const phase = progress?.phase || "idle";
  const total = Math.max(0, Number(progress?.total_files || 0));
  const processed = Math.max(0, Number(progress?.processed_files || 0));
  const reportedPercent = Number(progress?.percent);
  const phasePercent = total > 0
    ? phase === "processing" && Number.isFinite(reportedPercent)
      ? Math.min(100, Math.max(0, reportedPercent))
      : Math.min(100, Math.max(0, (processed / total) * 100))
    : null;
  const activeList = Array.isArray(progress?.active_files) ? progress!.active_files : [];
  const activeFile = activeList.length > 0
    ? `${baseName(activeList[0].path)}${activeList.length > 1 ? ` and ${activeList.length - 1} more` : ""}`
    : progress?.current_file && phase === "processing"
      ? baseName(progress.current_file)
      : null;
  const activeStage = activeList.length > 0 && activeList[0].stage ? String(activeList[0].stage) : null;

  if (status === "error") {
    const warning = progress?.warnings?.length ? progress.warnings[progress.warnings.length - 1] : null;
    return {
      status,
      label: "Needs attention",
      detail: warning || "Some files could not be processed",
      activeFile: null,
      activeStage: null,
      meta: "Stopped",
      percent: null,
      indeterminate: false,
      compact: "Needs attention",
    };
  }

  if (status === "paused") {
    const detail = phase === "discovering"
      ? "Paused while finding files"
      : phaseDetail(progress!);
    return {
      status,
      label: "Paused",
      detail,
      activeFile,
      activeStage,
      meta: phasePercent !== null ? `${Math.round(phasePercent)}%` : "Paused",
      percent: phase === "discovering" || phase === "finalizing" ? null : phasePercent,
      indeterminate: false,
      compact: `Paused \u2022 ${phaseLabel(phase)}`,
    };
  }

  if (status !== "indexing") {
    return {
      status,
      label: "Ready",
      detail: "",
      activeFile: null,
      activeStage: null,
      meta: "",
      percent: null,
      indeterminate: false,
      compact: "Ready",
    };
  }

  const label = phaseLabel(phase);
  const determined = (phase === "scanning" || phase === "processing") && phasePercent !== null;
  const indeterminate = !determined;
  const detail = phaseDetail(progress!);
  const compact = determined
    ? `${label} \u2022 ${Math.round(phasePercent!)}%`
    : label;
  return {
    status,
    label,
    detail,
    activeFile: phase === "processing" ? activeFile : null,
    activeStage: phase === "processing" ? activeStage : null,
    meta: determined ? `${Math.round(phasePercent!)}%` : "",
    percent: determined ? phasePercent : null,
    indeterminate,
    compact,
  };
}
