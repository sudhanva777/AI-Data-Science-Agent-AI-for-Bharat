import axios from "axios";

export const axiosClient = axios.create({
    baseURL: "/api/v1",
    withCredentials: true,
    headers: { "Content-Type": "application/json" },
});

axiosClient.interceptors.request.use((config) => {
    const token = localStorage.getItem("token");
    if (token) config.headers.Authorization = `Bearer ${token}`;
    return config;
});

axiosClient.interceptors.response.use(
    (res) => res,
    (error) => {
        const message =
            error?.response?.data?.detail ||
            error?.response?.data?.message ||
            error.message || "Unexpected error";
        console.error("[API Error]", message);
        return Promise.reject(new Error(message));
    }
);

// snake_case → camelCase adapters — fixes backend/frontend mismatch silently
export const adapters = {
    pipeline: (raw: any) => ({
        id: raw.id,
        stage: raw.stage,
        progress: raw.progress,
        logs: raw.logs ?? [],
        qualityScore: raw.quality_score ?? raw.qualityScore ?? 0,
        status: raw.status,
        agentActivity: raw.agent_activity ?? [],
    }),
    model: (raw: any) => ({
        id: raw.id,
        name: raw.name,
        type: raw.type,
        algorithm: raw.algorithm ?? raw.type,
        status: raw.status,
        metrics: raw.metrics ?? {},
        f1: raw.metrics?.f1,
        accuracy: raw.metrics?.accuracy,
        rmse: raw.metrics?.rmse,
        r2: raw.metrics?.r2,
        dataset_name: raw.dataset_name,
        trained_at: raw.trained_at,
    }),
    monitoring: (raw: any) => ({
        driftAlerts: raw.drift_alerts ?? [],
        predictionRate: raw.prediction_rate ?? 0,
        latency: raw.latency ?? 0,
        accuracy: raw.accuracy ?? 0,
        uptime: raw.uptime ?? "N/A",
    }),
};
