import { useEffect } from 'react'
import { motion } from 'framer-motion'
import { useUIStore } from '@/store/uiStore'
import StatCard from '@/components/ui/StatCard'
import InsightCard from '@/components/ui/InsightCard'
import { useNavigate } from 'react-router-dom'
import {
    Upload, GitBranch, Bot, TerminalSquare, Boxes, Clock,
    Database, Zap, Brain, AlertTriangle,
} from 'lucide-react'

// Demo data — will be replaced by React Query calls
const demoStats = { datasets_count: 12, jobs_run: 47, best_model_f1: 0.94, drift_alerts: 2, trends: { datasets_delta: 3, jobs_delta_pct: 12 } }
const demoPipelines = [
    { id: '1', dataset_name: 'sales_2024.csv', current_stage: 'AutoML', status: 'running' as const, started_at: '2m ago', duration_seconds: 120 },
    { id: '2', dataset_name: 'customers.parquet', current_stage: 'Done', status: 'done' as const, started_at: '1h ago', duration_seconds: 340 },
    { id: '3', dataset_name: 'churn_data.csv', current_stage: 'EDA', status: 'failed' as const, started_at: '3h ago', duration_seconds: 45 },
]
const demoInsights = [
    { id: '1', type: 'finding' as const, title: 'High feature correlation', body: 'Revenue and units_sold have 0.92 correlation — consider dropping one.', confidence: 0.88, dataset_name: 'sales_2024.csv' },
    { id: '2', type: 'warning' as const, title: 'Data drift detected', body: 'Feature "customer_age" distribution shifted 15% from baseline.', confidence: 0.76, dataset_name: 'customers.parquet' },
    { id: '3', type: 'anomaly' as const, title: 'Outlier cluster found', body: '23 records in "transaction_amount" exceed 4σ from mean.', confidence: 0.91, dataset_name: 'sales_2024.csv' },
]

const stagger = { hidden: { opacity: 0 }, show: { opacity: 1, transition: { staggerChildren: 0.08 } } }
const fadeUp = { hidden: { opacity: 0, y: 12 }, show: { opacity: 1, y: 0 } }

const statusBadge = (status: string) => {
    const colors: Record<string, { bg: string; text: string; dot?: string }> = {
        running: { bg: 'rgba(99,102,241,0.12)', text: '#a5b4fc', dot: '#818cf8' },
        done: { bg: 'rgba(52,211,153,0.12)', text: '#6ee7b7' },
        failed: { bg: 'rgba(248,113,113,0.12)', text: '#fca5a5' },
        pending: { bg: 'rgba(255,255,255,0.05)', text: 'rgba(255,255,255,0.4)' },
    }
    const c = colors[status] || colors.pending
    return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium" style={{ backgroundColor: c.bg, color: c.text }}>
            {c.dot && <span className="w-1.5 h-1.5 rounded-full animate-pulse-ring" style={{ backgroundColor: c.dot }} />}
            {status}
        </span>
    )
}

export default function Dashboard() {
    const setTitle = useUIStore((s) => s.setPageTitle)
    const navigate = useNavigate()
    useEffect(() => { setTitle('Dashboard') }, [setTitle])

    const quickActions = [
        { label: 'Upload Dataset', icon: Upload, path: '/datasets' },
        { label: 'Run Pipeline', icon: GitBranch, path: '/pipeline/latest' },
        { label: 'Ask AI Assistant', icon: Bot, path: '/assistant' },
        { label: 'Open SQL Analyst', icon: TerminalSquare, path: '/sql' },
        { label: 'View Models', icon: Boxes, path: '/models' },
        { label: 'Monitoring', icon: Clock, path: '/monitoring' },
    ]

    return (
        <motion.div variants={stagger} initial="hidden" animate="show" className="flex flex-col gap-8">
            {/* ROW 1: Stat Cards */}
            <div className="grid grid-cols-4 gap-5">
                <StatCard value={demoStats.datasets_count} label="Datasets" trend={demoStats.trends.datasets_delta} trendDirection="up" accentColor="var(--color-accent)" />
                <StatCard value={demoStats.jobs_run} label="Jobs Run" trend={demoStats.trends.jobs_delta_pct} trendDirection="up" accentColor="var(--color-accent-sky)" />
                <StatCard value={demoStats.best_model_f1.toFixed(2)} label="Best F1 Score" trendDirection="neutral" accentColor="var(--color-success)" />
                <StatCard value={demoStats.drift_alerts} label="Drift Alerts" trendDirection={demoStats.drift_alerts > 0 ? 'up' : 'neutral'} accentColor="var(--color-warning)" />
            </div>

            {/* ROW 2: Pipelines + Insights */}
            <div className="grid grid-cols-2 gap-5">
                {/* Recent Pipelines */}
                <motion.div
                    variants={fadeUp}
                    className="rounded-2xl p-6"
                    style={{
                        background: 'rgba(255, 255, 255, 0.03)',
                        backdropFilter: 'blur(12px)',
                        border: '1px solid rgba(255, 255, 255, 0.08)',
                    }}
                >
                    <div className="flex items-center justify-between mb-5">
                        <h2 className="text-section-title flex items-center gap-2 text-white">
                            <GitBranch size={16} className="text-indigo-400" /> Recent Pipelines
                        </h2>
                    </div>
                    <table className="w-full text-sm">
                        <thead>
                            <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.06)' }}>
                                {['Dataset', 'Stage', 'Status', 'Time'].map((h) => (
                                    <th key={h} className="text-label text-left pb-3 font-medium" style={{ color: 'rgba(255,255,255,0.3)', fontSize: 10 }}>{h}</th>
                                ))}
                            </tr>
                        </thead>
                        <tbody>
                            {demoPipelines.map((p) => (
                                <tr
                                    key={p.id}
                                    onClick={() => navigate(`/pipeline/${p.id}`)}
                                    className="cursor-pointer"
                                    style={{ borderBottom: '1px solid rgba(255,255,255,0.04)', transition: 'background 200ms' }}
                                    onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = 'rgba(255,255,255,0.03)')}
                                    onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = 'transparent')}
                                >
                                    <td className="py-3 text-white">
                                        <div className="flex items-center gap-2"><Database size={14} className="text-neutral-500" />{p.dataset_name}</div>
                                    </td>
                                    <td className="text-mono-data text-neutral-400">{p.current_stage}</td>
                                    <td>{statusBadge(p.status)}</td>
                                    <td className="text-mono-data text-neutral-500">{p.started_at}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </motion.div>

                {/* AI Insights */}
                <motion.div
                    variants={fadeUp}
                    className="rounded-2xl p-6"
                    style={{
                        background: 'rgba(255, 255, 255, 0.03)',
                        backdropFilter: 'blur(12px)',
                        border: '1px solid rgba(255, 255, 255, 0.08)',
                    }}
                >
                    <h2 className="text-section-title flex items-center gap-2 mb-5 text-white">
                        <Brain size={16} className="text-indigo-400" /> Latest AI Insights
                    </h2>
                    <div className="flex flex-col gap-3">
                        {demoInsights.map((insight) => (
                            <InsightCard key={insight.id} insight={insight} />
                        ))}
                    </div>
                </motion.div>
            </div>

            {/* ROW 3: Monitoring Alert Banner */}
            <motion.div
                variants={fadeUp}
                className="rounded-2xl p-5 flex items-start gap-3"
                style={{
                    background: 'rgba(251,146,60,0.06)',
                    borderLeft: '3px solid var(--color-warning)',
                    border: '1px solid rgba(251,146,60,0.15)',
                    backdropFilter: 'blur(8px)',
                }}
            >
                <AlertTriangle size={18} style={{ color: 'var(--color-warning)', marginTop: 2 }} />
                <div>
                    <div className="text-sm font-medium" style={{ color: '#fbbf24' }}>2 Active Drift Alerts</div>
                    <p className="text-xs mt-1 text-neutral-400">
                        Models "churn_predictor" and "revenue_forecast" show PSI {'>'} 0.2. Consider retraining.
                    </p>
                </div>
            </motion.div>

            {/* ROW 4: Quick Actions */}
            <motion.div variants={fadeUp} className="flex flex-wrap gap-3">
                {quickActions.map(({ label, icon: Icon, path }) => (
                    <button
                        key={label}
                        onClick={() => navigate(path)}
                        className="flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium"
                        style={{
                            background: 'rgba(255,255,255,0.04)',
                            border: '1px solid rgba(255,255,255,0.08)',
                            color: 'rgba(255,255,255,0.5)',
                            cursor: 'pointer',
                            transition: 'all 200ms ease-out',
                        }}
                        onMouseEnter={(e) => { e.currentTarget.style.borderColor = '#818cf8'; e.currentTarget.style.color = '#e0e7ff'; e.currentTarget.style.background = 'rgba(99,102,241,0.08)' }}
                        onMouseLeave={(e) => { e.currentTarget.style.borderColor = 'rgba(255,255,255,0.08)'; e.currentTarget.style.color = 'rgba(255,255,255,0.5)'; e.currentTarget.style.background = 'rgba(255,255,255,0.04)' }}
                    >
                        <Icon size={16} /> {label}
                    </button>
                ))}
            </motion.div>
        </motion.div>
    )
}
