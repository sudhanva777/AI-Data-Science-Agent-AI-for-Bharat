import { axiosClient as apiClient } from './client'
import type {
    AuthResponse, User, Dataset, DatasetSchema, Pipeline,
    DashboardStats, Insight, Alert, Model, MonitoringStats,
    DriftReport, QueryResult,
} from '@/types'

/* ── Auth ── */
export const authApi = {
    login: (email: string, password: string) =>
        apiClient.post<AuthResponse>('/auth/login', { email, password }).then(r => r.data),
    register: (name: string, email: string, password: string) =>
        apiClient.post<AuthResponse>('/auth/register', { name, email, password }).then(r => r.data),
    forgotPassword: (email: string) =>
        apiClient.post('/auth/forgot-password', { email }).then(r => r.data),
}

/* ── Datasets ── */
export const datasetApi = {
    list: () => apiClient.get<Dataset[]>('/datasets').then(r => r.data),
    get: (id: string) => apiClient.get<Dataset>(`/datasets/${id}`).then(r => r.data),
    upload: (file: File) => {
        const form = new FormData()
        form.append('file', file)
        return apiClient.post<Dataset>('/datasets/upload', form, {
            headers: { 'Content-Type': 'multipart/form-data' },
        }).then(r => r.data)
    },
    delete: (id: string) => apiClient.delete(`/datasets/${id}`).then(r => r.data),
    schema: (id: string) => apiClient.get<DatasetSchema>(`/datasets/${id}/schema`).then(r => r.data),
}

/* ── Pipelines ── */
export const pipelineApi = {
    list: (limit?: number) =>
        apiClient.get<Pipeline[]>('/pipelines', { params: { limit, sort: 'recent' } }).then(r => r.data),
    get: (id: string) => apiClient.get<Pipeline>(`/pipelines/${id}`).then(r => r.data),
    create: (datasetId: string) =>
        apiClient.post<Pipeline>('/pipelines', { dataset_id: datasetId }).then(r => r.data),
    pause: (id: string) => apiClient.post(`/pipelines/${id}/pause`).then(r => r.data),
    retryStage: (id: string, stageName: string) =>
        apiClient.post<Pipeline>(`/pipelines/${id}/retry-stage`, { stage_name: stageName }).then(r => r.data),
    restart: (id: string) => apiClient.post<Pipeline>(`/pipelines/${id}/restart`).then(r => r.data),
    cancel: (id: string) => apiClient.delete(`/pipelines/${id}`).then(r => r.data),
    downloadReport: (id: string) =>
        apiClient.get(`/pipelines/${id}/report`, { responseType: 'blob' }).then(r => r.data),
}

/* ── Dashboard ── */
export const dashboardApi = {
    stats: () => apiClient.get<DashboardStats>('/dashboard/stats').then(r => r.data),
    insights: (limit = 3) =>
        apiClient.get<Insight[]>('/insights', { params: { limit } }).then(r => r.data),
    alerts: (status = 'active') =>
        apiClient.get<Alert[]>('/monitoring/alerts', { params: { status } }).then(r => r.data),
    dismissAlert: (id: string) => apiClient.delete(`/monitoring/alerts/${id}`).then(r => r.data),
}

/* ── AI Assistant ── */
export const assistantApi = {
    status: () => apiClient.get('/assistant/status').then(r => r.data),
    sessions: () => apiClient.get('/assistant/sessions').then(r => r.data),
    sessionMessages: (sessionId: string) =>
        apiClient.get(`/assistant/sessions/${sessionId}/messages`).then(r => r.data),
}

/* ── SQL ── */
export const sqlApi = {
    execute: (query: string, datasetId: string) =>
        apiClient.post<QueryResult>('/sql/execute', { query, dataset_id: datasetId }).then(r => r.data),
    generate: (prompt: string, datasetId: string) =>
        apiClient.post<{ sql: string; explanation: string }>('/sql/generate', {
            prompt, dataset_id: datasetId,
        }).then(r => r.data),
    analyzeResults: (query: string, resultsSample: unknown[], datasetId: string) =>
        apiClient.post<{ insight: string; confidence: number; suggested_action: string }>(
            '/sql/analyze-results', { query, results_sample: resultsSample, dataset_id: datasetId }
        ).then(r => r.data),
}

/* ── Models ── */
export const modelApi = {
    list: () => apiClient.get<Model[]>('/models').then(r => r.data),
    deploy: (id: string) => apiClient.post<Model>(`/models/${id}/deploy`).then(r => r.data),
    retrain: (id: string) =>
        apiClient.post<{ pipeline_id: string }>(`/models/${id}/retrain`).then(r => r.data),
    delete: (id: string) => apiClient.delete(`/models/${id}`).then(r => r.data),
}

/* ── Monitoring ── */
export const monitoringApi = {
    overview: () => apiClient.get<MonitoringStats>('/monitoring/overview').then(r => r.data),
    drift: () => apiClient.get<DriftReport[]>('/monitoring/drift').then(r => r.data),
    predictions: () => apiClient.get('/monitoring/predictions').then(r => r.data),
    alerts: (limit = 20) =>
        apiClient.get<Alert[]>('/monitoring/alerts', { params: { limit } }).then(r => r.data),
    dismissAlert: (id: string) =>
        apiClient.post(`/monitoring/alerts/${id}/dismiss`).then(r => r.data),
    triggerRetrain: (modelId: string) =>
        apiClient.post(`/monitoring/${modelId}/trigger-retrain`).then(r => r.data),
}
