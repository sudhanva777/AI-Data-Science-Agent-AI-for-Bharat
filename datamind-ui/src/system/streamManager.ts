import { eventBus, EVENTS } from "./eventBus";

function openStream(path: string, mapper: (data: any) => void): EventSource {
    const source = new EventSource(path);
    source.onmessage = (e) => {
        try {
            mapper(JSON.parse(e.data));
        } catch {
            console.warn("[StreamManager] Parse failed:", e.data);
        }
    };
    source.onerror = () => {
        console.error("[StreamManager] Error:", path);
        source.close();
    };
    return source;
}

export const streamManager = {
    openPipelineStream(pipelineId: string): EventSource {
        return openStream(`/stream/pipeline?pipeline_id=${pipelineId}`, (data) => {
            if (data.progress !== undefined)
                eventBus.emit(EVENTS.PIPELINE_PROGRESS, data);
            if (data.log) eventBus.emit(EVENTS.PIPELINE_LOG, data.log);
            if (data.agent) eventBus.emit(EVENTS.AGENT_STATUS, data.agent);
            if (data.status === "complete")
                eventBus.emit(EVENTS.PIPELINE_COMPLETE, data);
        });
    },
    openAssistantStream(message: string): EventSource {
        return openStream(
            `/stream/assistant?message=${encodeURIComponent(message)}`,
            (data) => {
                if (data.token) eventBus.emit(EVENTS.ASSISTANT_TOKEN, data);
                if (data.agent) eventBus.emit(EVENTS.AGENT_STATUS, data.agent);
                if (data.done) eventBus.emit(EVENTS.ASSISTANT_DONE, data);
            }
        );
    },
    openMonitoringStream(): EventSource {
        return openStream("/stream/monitoring", (data) => {
            eventBus.emit(EVENTS.MONITOR_ALERT, data);
        });
    },
};
