import axios from 'axios';

const API_BASE = '/api';

const api = axios.create({
    baseURL: API_BASE,
    timeout: 300000, // 5 min for pipeline runs
});

// ── Request interceptor ─────────────────────────
api.interceptors.request.use(
    (config) => {
        console.log(`[API] ${config.method?.toUpperCase()} ${config.url}`);
        return config;
    },
    (error) => {
        console.error('[API] Request error:', error);
        return Promise.reject(error);
    }
);

// ── Response interceptor ────────────────────────
api.interceptors.response.use(
    (response) => response,
    (error) => {
        const msg = error.response?.data?.detail || error.message || 'Unknown error';
        console.error(`[API] Error ${error.response?.status}: ${msg}`);
        return Promise.reject(error);
    }
);

// ── Health ──────────────────────────────────────
export const checkHealth = () => api.get('/health');

// ── Pipeline Execution ─────────────────────────
export const runPipeline = async (file, targetColumn, mode = 'v1') => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('target_column', targetColumn);
    formData.append('mode', mode);

    return api.post('/run-pipeline', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
    });
};

// ── Training ───────────────────────────────────
export const trainModel = async (file, targetColumn, useRl = true) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('target_column', targetColumn);
    formData.append('use_rl', useRl);

    return api.post('/train', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
    });
};

export const getJobStatus = (jobId) => api.get(`/jobs/${jobId}/status`);

// ── Models ─────────────────────────────────────
export const getModels = () => api.get('/models');
export const getModelReport = (jobId) => api.get(`/models/${jobId}/report`);
export const downloadModel = (jobId) =>
    api.get(`/models/${jobId}/download`, { responseType: 'blob' });

// ── Predictions ────────────────────────────────
export const predict = (features) => api.post('/predict', { features });
export const batchPredict = (instances) => api.post('/predict/batch', { instances });

// ── Telemetry / Metrics ────────────────────────
export const getMetrics = () => api.get('/metrics');

// ── File Download ──────────────────────────────
export const downloadFile = (path) =>
    api.get(`/download?path=${encodeURIComponent(path)}`, { responseType: 'blob' });

export default api;
