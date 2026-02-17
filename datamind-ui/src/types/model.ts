export type ModelType = 'regressor' | 'classifier' | 'clusterer'
export type ModelStatus = 'trained' | 'deployed' | 'drift' | 'archived'

export interface ModelMetrics {
    f1?: number
    accuracy?: number
    rmse?: number
    r2?: number
    auc?: number
}

export interface Model {
    id: string
    name: string
    type: ModelType
    dataset_name: string
    algorithm: string
    metrics: ModelMetrics
    status: ModelStatus
    trained_at: string
    size_mb: number
    feature_count: number
}

export interface DashboardStats {
    datasets_count: number
    jobs_run: number
    best_model_f1: number
    drift_alerts: number
    trends: {
        datasets_delta: number
        jobs_delta_pct: number
    }
}

export interface Insight {
    id: string
    type: 'finding' | 'warning' | 'anomaly'
    title: string
    body: string
    confidence: number
    dataset_name: string
    model_name: string
    created_at: string
}

export interface Alert {
    id: string
    severity: 'low' | 'medium' | 'high'
    message: string
    model_id: string
    created_at: string
}

export interface DriftReport {
    model_id: string
    model_name: string
    psi_score: number
    feature_drifts: FeatureDrift[]
    recommendation: string
    severity: 'low' | 'medium' | 'high'
}

export interface FeatureDrift {
    feature_name: string
    psi: number
    status: 'stable' | 'warning' | 'critical'
}

export interface MonitoringStats {
    models_live: number
    drift_alerts: number
    predictions_per_hour: number
    avg_latency_ms: number
}

export interface QueryResult {
    rows: Record<string, unknown>[]
    columns: string[]
    execution_ms: number
    row_count: number
}
