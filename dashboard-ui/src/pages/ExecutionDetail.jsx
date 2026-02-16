import { useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import {
    ArrowLeft, Database, Cpu, Target, Trophy, Clock, BarChart3,
    Download, FileDown, FileText, Activity, Sparkles,
    CheckCircle, AlertTriangle, Info, Lightbulb,
} from 'lucide-react';
import {
    BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
    PieChart, Pie, Cell, RadarChart, PolarGrid, PolarAngleAxis, Radar,
} from 'recharts';
import PageContainer from '../components/layout/PageContainer';
import Card, { CardHeader } from '../components/common/Card';
import Badge from '../components/common/Badge';
import Button from '../components/common/Button';
import { useExecutionStore } from '../store/executionStore';
import { formatScore, formatElapsed } from '../utils/formatters';
import { CHART_COLORS } from '../utils/constants';

export default function ExecutionDetail() {
    const { id } = useParams();
    const navigate = useNavigate();
    const { currentExecution, viewExecution } = useExecutionStore();

    useEffect(() => {
        if (id) viewExecution(id);
    }, [id, viewExecution]);

    const exec = currentExecution;

    if (!exec) {
        return (
            <PageContainer title="Execution Not Found">
                <Card>
                    <p className="text-text-tertiary py-8 text-center">
                        Execution not found. It may have been cleared from history.
                    </p>
                    <div className="text-center">
                        <Button variant="secondary" onClick={() => navigate('/executions')}>
                            Back to Executions
                        </Button>
                    </div>
                </Card>
            </PageContainer>
        );
    }

    // ── Normalize data from nested backend response ──
    const inner = exec.result || {};
    const deep = inner.result || {};

    const dataset = exec.dataset || inner.data_path || '—';
    const bestModel = exec.best_model || inner.best_model || deep.best_model || '—';
    const taskType = exec.task_type || inner.problem_type || deep.problem_type || '—';
    const metricsObj = exec.metrics || inner.metrics || deep.metrics || {};
    const primaryScore = metricsObj.accuracy ?? metricsObj.f1 ?? inner.score ?? deep.score ?? null;
    const elapsed = exec.elapsed_seconds;
    const mode = (exec.mode || '').toUpperCase();
    const status = exec.status || 'unknown';

    // Charts data
    const featureImportance = (
        exec.feature_importance || inner.feature_importance || deep.feature_importance || []
    ).map((d) => ({ name: d.feature || d.name, value: d.value ?? d.importance ?? 0 }));

    const modelScores = (
        exec.model_scores || inner.model_scores || deep.model_scores || []
    ).map((d) => ({ name: d.model || d.name, score: d.score ?? d.value ?? 0 }));

    const targetDist = exec.target_distribution || inner.target_distribution || deep.target_distribution || [];

    const radarData = Object.entries(metricsObj).map(([key, val]) => ({
        metric: key.charAt(0).toUpperCase() + key.slice(1),
        value: Math.round((val ?? 0) * 100),
    }));

    // Insights
    const rawInsights = exec.insights || inner.insights || deep.insights || [];
    const insights = rawInsights.map((item) => {
        if (typeof item === 'string') {
            const lower = item.toLowerCase();
            let type = 'info';
            if (lower.includes('warning') || lower.includes('imbalance') || lower.includes('caution')) type = 'warning';
            else if (lower.includes('high') || lower.includes('completed') || lower.includes('success') || lower.includes('good')) type = 'success';
            return { text: item, type };
        }
        return { text: item.text || String(item), type: item.type || 'info' };
    });

    // Downloads
    const downloads = exec.downloads || inner.downloads || {};
    const outputDir = exec.output_dir || inner.output_dir || '';

    return (
        <PageContainer
            title={dataset}
            subtitle={`Mode: ${mode} · ${status}`}
            action={
                <Button
                    variant="secondary"
                    icon={ArrowLeft}
                    onClick={() => navigate('/executions')}
                >
                    Back
                </Button>
            }
        >
            {/* Summary Grid */}
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4 mb-8">
                <MetricTile icon={Database} label="Dataset" value={dataset} />
                <MetricTile icon={Cpu} label="Best Model" value={bestModel} />
                <MetricTile icon={Target} label="Task Type" value={taskType} />
                <MetricTile icon={Trophy} label="Score" value={formatScore(primaryScore)} />
                <MetricTile icon={Clock} label="Elapsed" value={formatElapsed(elapsed)} />
                <MetricTile icon={BarChart3} label="Mode" value={mode || '—'} />
            </div>

            {/* Charts */}
            {(featureImportance.length > 0 || modelScores.length > 0 || radarData.length > 0 || targetDist.length > 0) && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-8">
                    {featureImportance.length > 0 && (
                        <Card>
                            <CardHeader icon={BarChart3} title="Feature Importance" />
                            <ResponsiveContainer width="100%" height={220}>
                                <BarChart data={featureImportance} layout="vertical" margin={{ left: 20 }}>
                                    <XAxis type="number" hide />
                                    <YAxis type="category" dataKey="name" tick={{ fill: '#6B7280', fontSize: 11 }} width={70} />
                                    <Tooltip
                                        contentStyle={{ background: '#fff', border: '1px solid #E5E7EB', borderRadius: 8, fontSize: 12 }}
                                    />
                                    <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                                        {featureImportance.map((_, i) => (
                                            <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                                        ))}
                                    </Bar>
                                </BarChart>
                            </ResponsiveContainer>
                        </Card>
                    )}

                    {modelScores.length > 0 && (
                        <Card>
                            <CardHeader icon={Trophy} title="Model Comparison" />
                            <ResponsiveContainer width="100%" height={220}>
                                <BarChart data={modelScores}>
                                    <XAxis dataKey="name" tick={{ fill: '#6B7280', fontSize: 11 }} />
                                    <YAxis domain={[0, 1]} tick={{ fill: '#9CA3AF', fontSize: 10 }} />
                                    <Tooltip
                                        contentStyle={{ background: '#fff', border: '1px solid #E5E7EB', borderRadius: 8, fontSize: 12 }}
                                    />
                                    <Bar dataKey="score" radius={[6, 6, 0, 0]}>
                                        {modelScores.map((_, i) => (
                                            <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                                        ))}
                                    </Bar>
                                </BarChart>
                            </ResponsiveContainer>
                        </Card>
                    )}

                    {targetDist.length > 0 && (
                        <Card>
                            <CardHeader icon={Target} title="Target Distribution" />
                            <ResponsiveContainer width="100%" height={220}>
                                <PieChart>
                                    <Pie data={targetDist} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={50} outerRadius={85} strokeWidth={0}>
                                        {targetDist.map((_, i) => (
                                            <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                                        ))}
                                    </Pie>
                                    <Tooltip contentStyle={{ background: '#fff', border: '1px solid #E5E7EB', borderRadius: 8, fontSize: 12 }} />
                                </PieChart>
                            </ResponsiveContainer>
                        </Card>
                    )}

                    {radarData.length > 0 && (
                        <Card>
                            <CardHeader icon={Activity} title="Metrics Radar" />
                            <ResponsiveContainer width="100%" height={220}>
                                <RadarChart data={radarData}>
                                    <PolarGrid stroke="#E5E7EB" />
                                    <PolarAngleAxis dataKey="metric" tick={{ fill: '#6B7280', fontSize: 10 }} />
                                    <Radar dataKey="value" stroke="#2563EB" fill="#2563EB" fillOpacity={0.12} />
                                </RadarChart>
                            </ResponsiveContainer>
                        </Card>
                    )}
                </div>
            )}

            {/* Insights */}
            {insights.length > 0 && (
                <Card className="mb-8">
                    <CardHeader icon={Sparkles} title="AI Insights" />
                    <div className="space-y-2">
                        {insights.map((item, i) => {
                            const iconMap = { success: CheckCircle, warning: AlertTriangle, info: Lightbulb };
                            const Icon = iconMap[item.type] || Info;
                            const bgMap = { success: 'bg-success-bg', warning: 'bg-warning-bg', info: 'bg-accent-bg' };
                            const colorMap = { success: 'text-success', warning: 'text-warning', info: 'text-accent' };

                            return (
                                <div
                                    key={i}
                                    className={`flex items-start gap-3 px-4 py-3 rounded-lg border border-border-light ${bgMap[item.type] || 'bg-bg-tertiary'}`}
                                >
                                    <Icon className={`w-4 h-4 mt-0.5 shrink-0 ${colorMap[item.type] || 'text-text-tertiary'}`} />
                                    <p className="text-sm text-text-secondary">{item.text}</p>
                                </div>
                            );
                        })}
                    </div>
                </Card>
            )}

            {/* Downloads */}
            {(outputDir || Object.keys(downloads).length > 0) && (
                <Card>
                    <CardHeader icon={Download} title="Export Artifacts" />
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                        <DownloadButton
                            icon={FileDown}
                            label="Model"
                            desc="Trained .pkl bundle"
                            url={downloads.model || (outputDir ? `/api/download?path=${encodeURIComponent(outputDir + '/best_model.pkl')}` : null)}
                        />
                        <DownloadButton
                            icon={FileText}
                            label="Report"
                            desc="Evaluation report"
                            url={downloads.report || (outputDir ? `/api/download?path=${encodeURIComponent(outputDir + '/evaluation_report.json')}` : null)}
                        />
                        <DownloadButton
                            icon={Activity}
                            label="Telemetry"
                            desc="Execution metrics"
                            url={downloads.telemetry || (outputDir ? `/api/download?path=${encodeURIComponent(outputDir + '/telemetry.json')}` : null)}
                        />
                    </div>
                </Card>
            )}
        </PageContainer>
    );
}

function MetricTile({ icon: Icon, label, value }) {
    return (
        <Card>
            <div className="flex items-center gap-2 mb-2">
                <Icon className="w-3.5 h-3.5 text-text-disabled" />
                <span className="text-xs text-text-tertiary">{label}</span>
            </div>
            <p className="text-sm font-semibold text-text-primary truncate" title={value}>
                {value}
            </p>
        </Card>
    );
}

function DownloadButton({ icon: Icon, label, desc, url }) {
    return (
        <button
            onClick={() => url && window.open(url, '_blank')}
            disabled={!url}
            className="flex items-center gap-3 px-4 py-3 rounded-lg border border-border-light
                hover:bg-bg-tertiary hover:border-border-medium transition-all cursor-pointer
                disabled:opacity-40 disabled:cursor-not-allowed text-left"
        >
            <Icon className="w-5 h-5 text-accent" />
            <div>
                <p className="text-sm font-medium text-text-primary">{label}</p>
                <p className="text-xs text-text-tertiary">{desc}</p>
            </div>
        </button>
    );
}
