import { create } from "zustand";
import { eventBus, EVENTS } from "../system/eventBus";

export const usePipelineStore = create<any>((set) => {
    eventBus.subscribe(EVENTS.PIPELINE_PROGRESS, (d) =>
        set({
            stage: d.stage,
            progress: d.progress,
            status: d.status,
            qualityScore: d.quality_score ?? 0,
        })
    );
    eventBus.subscribe(EVENTS.PIPELINE_LOG, (log) =>
        set((s: any) => ({ logs: [...s.logs, log] }))
    );
    eventBus.subscribe(EVENTS.AGENT_STATUS, (agent) =>
        set({ agentActivity: agent })
    );
    eventBus.subscribe(EVENTS.PIPELINE_COMPLETE, (d) =>
        set({
            status: "complete",
            progress: 100,
            qualityScore: d.quality_score ?? 0,
        })
    );

    return {
        pipelineId: null,
        stage: "",
        progress: 0,
        logs: [],
        status: "idle",
        qualityScore: 0,
        agentActivity: "",
        setPipeline: (data: any) => set((s: any) => ({ ...s, ...data })),
        appendLog: (log: string) => set((s: any) => ({ logs: [...s.logs, log] })),
        reset: () =>
            set({
                pipelineId: null,
                stage: "",
                progress: 0,
                logs: [],
                status: "idle",
                qualityScore: 0,
            }),
    };
});
