export type StageStatus = 'pending' | 'running' | 'done' | 'failed' | 'skipped'
export type PipelineStatus = 'pending' | 'running' | 'done' | 'failed'
export type StageName = 'profiler' | 'quality' | 'cleaner' | 'eda' | 'automl' | 'monitoring'

export interface PipelineStage {
    name: StageName
    status: StageStatus
    started_at: string | null
    completed_at: string | null
    duration_seconds: number | null
    output_summary: Record<string, unknown> | null
    error: string | null
}

export interface Pipeline {
    id: string
    dataset_id: string
    dataset_name: string
    status: PipelineStatus
    current_stage: string
    stages: PipelineStage[]
    created_at: string
    started_at: string
    duration_seconds: number
    estimated_seconds: number
}

export interface LogLine {
    id: string
    timestamp: string
    level: 'info' | 'ok' | 'warn' | 'error'
    message: string
}
