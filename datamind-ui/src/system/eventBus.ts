type Handler = (payload: any) => void;

class EventBus {
    private listeners: Map<string, Set<Handler>> = new Map();

    emit(event: string, payload?: any) {
        this.listeners.get(event)?.forEach((fn) => fn(payload));
    }
    subscribe(event: string, handler: Handler) {
        if (!this.listeners.has(event)) this.listeners.set(event, new Set());
        this.listeners.get(event)!.add(handler);
        return () => this.unsubscribe(event, handler);
    }
    unsubscribe(event: string, handler: Handler) {
        this.listeners.get(event)?.delete(handler);
    }
}

export const eventBus = new EventBus();

export const EVENTS = {
    PIPELINE_STARTED: "PIPELINE_STARTED",
    PIPELINE_PROGRESS: "PIPELINE_PROGRESS",
    PIPELINE_LOG: "PIPELINE_LOG",
    PIPELINE_COMPLETE: "PIPELINE_COMPLETE",
    AGENT_STATUS: "AGENT_STATUS",
    MODEL_UPDATED: "MODEL_UPDATED",
    MONITOR_ALERT: "MONITOR_ALERT",
    ASSISTANT_TOKEN: "ASSISTANT_TOKEN",
    ASSISTANT_DONE: "ASSISTANT_DONE",
} as const;
