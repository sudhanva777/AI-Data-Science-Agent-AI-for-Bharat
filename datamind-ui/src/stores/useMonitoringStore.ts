import { create } from "zustand";
import { eventBus, EVENTS } from "../system/eventBus";

export const useMonitoringStore = create<any>((set) => {
    eventBus.subscribe(EVENTS.MONITOR_ALERT, (data) =>
        set((s: any) => ({ driftAlerts: [data, ...s.driftAlerts].slice(0, 50) }))
    );
    return {
        driftAlerts: [],
        predictionRate: 0,
        latency: 0,
        accuracy: 0,
        uptime: "N/A",
        setMonitoring: (m: any) => set(m),
    };
});
