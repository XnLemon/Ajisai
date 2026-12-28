import { useCallback, useRef, useState } from "react";
import { AjisaiApiClient, subscribeRunEvents } from "../lib/api.ts";
import { runDemoResearch } from "../lib/demoData.ts";
import type {
  ChatTurn,
  DraftDocument,
  PaperRecord,
  ResearchRunResult,
  RewriteEdit,
  WorkflowAction,
} from "../types/ajisai.ts";

interface UseResearchRunsOptions {
  api: AjisaiApiClient;
  apiBaseUrl: string;
  demoMode: boolean;
  activeProjectId: string | null;
  activeDraft: DraftDocument | null;
  focusedSection: string | null;
  ensureProject: (fallbackTitle?: string) => Promise<string>;
  onPapersUpdated: (papers: PaperRecord[]) => void;
  onCloseInspector: () => void;
}

export function useResearchRuns({
  api,
  apiBaseUrl,
  demoMode,
  activeProjectId,
  activeDraft,
  focusedSection,
  ensureProject,
  onPapersUpdated,
  onCloseInspector,
}: UseResearchRunsOptions) {
  const [runs, setRuns] = useState<ResearchRunResult[]>([]);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [question, setQuestion] = useState("");
  const [selectedActions, setSelectedActions] = useState<WorkflowAction[]>([
    "rewrite",
    "augment",
    "compare",
  ]);
  const [extractEvidence, setExtractEvidence] = useState(false);
  const [acceptedEdits, setAcceptedEdits] = useState<Record<string, RewriteEdit>>({});
  const [isRunning, setIsRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  const streamCleanupRef = useRef<(() => void) | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const demoCancelRef = useRef(false);
  const cancelledTurnIdsRef = useRef<Set<string>>(new Set());

  const stopActiveStream = useCallback(() => {
    demoCancelRef.current = true;
    if (streamCleanupRef.current) {
      streamCleanupRef.current();
      streamCleanupRef.current = null;
    }
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const startRunPolling = useCallback(
    (projectId: string, runId: string, turnId: string) => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
      }
      setIsRunning(true);
      const tick = async () => {
        try {
          const [freshRun, freshEvents] = await Promise.all([
            api.getRun(runId),
            api.getRunTrace(runId),
          ]);
          setTurns((prev) =>
            prev.map((t) =>
              t.turn_id === turnId
                ? {
                    ...t,
                    run: freshRun,
                    events: freshEvents,
                    status: freshRun.status,
                    error: freshRun.error,
                  }
                : t,
            ),
          );
          setRuns((prev) => prev.map((r) => (r.run_id === freshRun.run_id ? freshRun : r)));
          if (freshRun.status !== "running") {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
            }
            setIsRunning(false);
            void api
              .listPapers(projectId)
              .then((updatedPapers) => onPapersUpdated(updatedPapers))
              .catch(() => {});
          }
        } catch {
          // keep polling softly on transient network blips
        }
      };
      void tick();
      pollTimerRef.current = window.setInterval(() => void tick(), 3000);
    },
    [api, onPapersUpdated],
  );

  const resetForProject = useCallback((nextRuns: ResearchRunResult[]) => {
    setRuns(nextRuns);
    setTurns([]);
    setAcceptedEdits({});
    setRunError(null);
    setIsRunning(false);
  }, []);

  const handleNewChat = useCallback(() => {
    stopActiveStream();
    setTurns([]);
    setQuestion("");
    setRunError(null);
    setIsRunning(false);
    onCloseInspector();
  }, [onCloseInspector, stopActiveStream]);

  const handleSelectRun = useCallback(
    async (run: ResearchRunResult) => {
      stopActiveStream();
      setIsRunning(run.status === "running");
      setRunError(null);
      onCloseInspector();
      const turn: ChatTurn = {
        turn_id: run.run_id,
        task: run.task,
        focused_section: null,
        run,
        events: [],
        status: run.status,
        error: run.error,
      };
      setTurns([turn]);
      if (demoMode) return;
      try {
        const [freshRun, events] = await Promise.all([
          api.getRun(run.run_id),
          api.getRunTrace(run.run_id),
        ]);
        setTurns([
          {
            turn_id: freshRun.run_id,
            task: freshRun.task,
            focused_section: null,
            run: freshRun,
            events,
            status: freshRun.status,
            error: freshRun.error,
          },
        ]);
        if (freshRun.status === "running") {
          startRunPolling(freshRun.project_id, freshRun.run_id, freshRun.run_id);
        }
      } catch {
        // keep initial run snapshot
      }
    },
    [api, demoMode, onCloseInspector, startRunPolling, stopActiveStream],
  );

  const toggleAction = useCallback((action: WorkflowAction) => {
    setSelectedActions((prev) => {
      if (prev.includes(action)) {
        return prev.length === 1 ? prev : prev.filter((a) => a !== action);
      }
      return [...prev, action];
    });
  }, []);

  const handleCancelRun = useCallback(async () => {
    const activeTurn = [...turns].reverse().find((t) => t.status === "running");
    stopActiveStream();
    setIsRunning(false);
    if (!activeTurn) return;
    cancelledTurnIdsRef.current.add(activeTurn.turn_id);

    if (!demoMode && activeTurn.run?.run_id) {
      try {
        const cancelled = await api.cancelRun(activeTurn.run.run_id);
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === activeTurn.turn_id
              ? { ...t, run: cancelled, status: "cancelled" }
              : t,
          ),
        );
        setRuns((prev) => prev.map((r) => (r.run_id === cancelled.run_id ? cancelled : r)));
        return;
      } catch {
        // fall through to local cancelled state update
      }
    }
    setTurns((prev) =>
      prev.map((t) => (t.turn_id === activeTurn.turn_id ? { ...t, status: "cancelled" } : t)),
    );
  }, [api, demoMode, stopActiveStream, turns]);

  const handleSubmit = useCallback(
    async (promptOverride?: string) => {
      const task = (promptOverride ?? question).trim();
      if (!task || isRunning) return;

      const turnId = `turn_${Date.now().toString(36)}`;
      const turnFocus = focusedSection;

      setQuestion("");
      setRunError(null);
      stopActiveStream();
      setIsRunning(true);

      setTurns((prev) => [
        ...prev,
        {
          turn_id: turnId,
          task,
          focused_section: turnFocus,
          run: null,
          events: [],
          status: "running",
        },
      ]);

      if (demoMode) {
        demoCancelRef.current = false;
        const result = await runDemoResearch(
          task,
          activeDraft,
          selectedActions,
          turnFocus,
          (evt) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.turn_id === turnId ? { ...t, events: [...t.events, evt] } : t,
              ),
            );
          },
          () => demoCancelRef.current,
        );
        if (result) {
          setTurns((prev) =>
            prev.map((t) =>
              t.turn_id === turnId ? { ...t, run: result, status: "completed" } : t,
            ),
          );
          setRuns((prev) => [result, ...prev]);
        }
        setIsRunning(false);
        return;
      }

      try {
        const projectId = activeProjectId ?? (await ensureProject("默认工作区"));
        const initialRun = await api.startRun(projectId, {
          task,
          actions: selectedActions,
          draft_id: activeDraft?.draft_id ?? null,
          target_section: turnFocus,
          max_papers: 5,
          max_replan_rounds: 2,
          locale: "zh-CN",
          extract_evidence: extractEvidence,
        });

        if (cancelledTurnIdsRef.current.has(turnId)) {
          cancelledTurnIdsRef.current.delete(turnId);
          try {
            const cancelled = await api.cancelRun(initialRun.run_id);
            setTurns((prev) =>
              prev.map((t) =>
                t.turn_id === turnId ? { ...t, run: cancelled, status: "cancelled" } : t,
              ),
            );
            setRuns((prev) => [cancelled, ...prev.filter((r) => r.run_id !== cancelled.run_id)]);
          } catch {
            setTurns((prev) =>
              prev.map((t) =>
                t.turn_id === turnId ? { ...t, run: initialRun, status: "cancelled" } : t,
              ),
            );
          }
          setIsRunning(false);
          return;
        }

        setTurns((prev) =>
          prev.map((t) => (t.turn_id === turnId ? { ...t, run: initialRun } : t)),
        );
        setRuns((prev) => [initialRun, ...prev.filter((r) => r.run_id !== initialRun.run_id)]);

        streamCleanupRef.current = subscribeRunEvents(
          apiBaseUrl,
          initialRun.run_id,
          (evt) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.turn_id === turnId
                  ? {
                      ...t,
                      events: t.events.some((e) => e.seq === evt.seq)
                        ? t.events
                        : [...t.events, evt],
                    }
                  : t,
              ),
            );
            if (
              evt.event_type === "run_completed" ||
              evt.event_type === "run_failed" ||
              evt.event_type === "run_cancelled"
            ) {
              void Promise.all([api.getRun(initialRun.run_id), api.listPapers(projectId)])
                .then(([finalRun, updatedPapers]) => {
                  setTurns((prev) =>
                    prev.map((t) =>
                      t.turn_id === turnId
                        ? {
                            ...t,
                            run: finalRun,
                            status: finalRun.status,
                            error: finalRun.error,
                          }
                        : t,
                    ),
                  );
                  setRuns((prev) =>
                    prev.map((r) => (r.run_id === finalRun.run_id ? finalRun : r)),
                  );
                  onPapersUpdated(updatedPapers);
                })
                .finally(() => setIsRunning(false));
            }
          },
          () => {
            // Seamless fallback to polling on transient SSE disconnect (e.g. long-running runs)
            if (streamCleanupRef.current) {
              streamCleanupRef.current();
              streamCleanupRef.current = null;
            }
            startRunPolling(projectId, initialRun.run_id, turnId);
          },
        );
      } catch (err) {
        const message = err instanceof Error ? err.message : "启动任务失败";
        setIsRunning(false);
        setRunError(message);
        setTurns((prev) =>
          prev.map((t) =>
            t.turn_id === turnId ? { ...t, status: "failed", error: message } : t,
          ),
        );
      }
    },
    [
      activeDraft,
      activeProjectId,
      api,
      apiBaseUrl,
      demoMode,
      ensureProject,
      extractEvidence,
      focusedSection,
      isRunning,
      onPapersUpdated,
      question,
      selectedActions,
      startRunPolling,
      stopActiveStream,
    ],
  );

  const handleAcceptEdit = useCallback((edit: RewriteEdit) => {
    setAcceptedEdits((prev) => ({
      ...prev,
      [edit.target_section]: edit,
    }));
  }, []);

  const handleUndoAcceptedEdit = useCallback((sectionTitle: string) => {
    setAcceptedEdits((prev) => {
      const copy = { ...prev };
      delete copy[sectionTitle];
      return copy;
    });
  }, []);

  return {
    runs,
    turns,
    question,
    setQuestion,
    selectedActions,
    extractEvidence,
    toggleExtractEvidence: () => setExtractEvidence((v) => !v),
    acceptedEdits,
    setAcceptedEdits,
    isRunning,
    runError,
    stopActiveStream,
    resetForProject,
    toggleAction,
    handleNewChat,
    handleSelectRun,
    handleCancelRun,
    handleSubmit,
    handleAcceptEdit,
    handleUndoAcceptedEdit,
  };
}
