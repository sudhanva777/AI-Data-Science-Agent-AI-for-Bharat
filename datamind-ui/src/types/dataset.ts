export interface Dataset {
    id: string
    name: string
    filename: string
    rows: number
    columns: number
    size_mb: number
    missing_pct: number
    quality_score: number
    uploaded_at: string
    status: 'uploaded' | 'profiled' | 'cleaned' | 'ready'
}

export interface Column {
    name: string
    type: string
    nullable: boolean
    unique_count: number
    null_pct: number
    min: string | number | null
    max: string | number | null
    sample_values: string[]
}

export interface DatasetSchema {
    columns: Column[]
}
