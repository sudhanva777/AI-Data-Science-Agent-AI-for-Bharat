import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Play, History, Box, Activity, TrendingUp, Database } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import Card, { CardHeader } from '../components/common/Card';
import Badge from '../components/common/Badge';
import Button from '../components/common/Button';
import { useExecutionStore } from '../store/executionStore';
import { checkHealth } from '../services/api';
import { formatScore, formatElapsed, formatDate } from '../utils/formatters';

export default function Dashboard() {
    const navigate = useNavigate();
    const executions = useExecutionStore((s) => s.executions);
    const [health, setHealth] = useState(null);

    useEffect(() => {
        checkHealth()
            .then((res) => setHealth(res.data))
            .catch(() => setHealth(null));
    }, []);

    const recentExecutions = executions.slice(0, 5);
    const completedCount = executions.filter(
        (e) => e.status === 'completed' || e.status === 'COMPLETED'
    ).length;
    const failedCount = executions.filter(
        (e) => e.status === 'error' || e.status === 'failed'
    ).length;

    return (
        <PageContainer
            title="Dashboard"
            subtitle="Overview of your AI Data Science platform"
            action={
                <Button icon={Play} onClick={() => navigate('/run')}>
                    New Execution
                </Button>
            }
        >
            {/* Stats Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
                <StatCard
                    icon={History}
                    label="Total Executions"
                    value={executions.length}
                    color="text-accent"
                />
                <StatCard
                    icon={TrendingUp}
                    label="Completed"
                    value={completedCount}
                    color="text-success"
                />
                <StatCard
                    icon={Activity}
                    label="Failed"
                    value={failedCount}
                    color="text-error"
                />
                <StatCard
                    icon={Database}
                    label="API Status"
                    value={health ? 'Online' : 'Offline'}
                    color={health ? 'text-success' : 'text-error'}
                />
            </div>

            {/* Recent Executions */}
            <Card>
                <CardHeader
                    icon={History}
                    title="Recent Executions"
                    subtitle="Last 5 pipeline runs"
                    action={
                        executions.length > 0 && (
                            <Button
                                variant="ghost"
                                onClick={() => navigate('/executions')}
                            >
                                View All
                            </Button>
                        )
                    }
                />

                {recentExecutions.length === 0 ? (
                    <div className="text-center py-12">
                        <Database className="w-10 h-10 text-text-disabled mx-auto mb-3" />
                        <p className="text-sm text-text-tertiary mb-4">
                            No executions yet. Upload a dataset to get started.
                        </p>
                        <Button icon={Play} onClick={() => navigate('/run')}>
                            Run Pipeline
                        </Button>
                    </div>
                ) : (
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                            <thead>
                                <tr className="border-b border-border-light">
                                    <th className="text-left py-2 px-3 text-text-tertiary font-medium">Dataset</th>
                                    <th className="text-left py-2 px-3 text-text-tertiary font-medium">Mode</th>
                                    <th className="text-left py-2 px-3 text-text-tertiary font-medium">Status</th>
                                    <th className="text-left py-2 px-3 text-text-tertiary font-medium">Model</th>
                                    <th className="text-left py-2 px-3 text-text-tertiary font-medium">Score</th>
                                    <th className="text-left py-2 px-3 text-text-tertiary font-medium">Time</th>
                                    <th className="text-left py-2 px-3 text-text-tertiary font-medium">Date</th>
                                </tr>
                            </thead>
                            <tbody>
                                {recentExecutions.map((exec) => (
                                    <tr
                                        key={exec.id}
                                        className="border-b border-border-light hover:bg-bg-tertiary cursor-pointer transition-colors"
                                        onClick={() => navigate(`/executions/${exec.id}`)}
                                    >
                                        <td className="py-3 px-3 font-medium text-text-primary">
                                            {exec.dataset || '—'}
                                        </td>
                                        <td className="py-3 px-3">
                                            <Badge variant="neutral">
                                                {(exec.mode || '—').toUpperCase()}
                                            </Badge>
                                        </td>
                                        <td className="py-3 px-3">
                                            <StatusBadge status={exec.status} />
                                        </td>
                                        <td className="py-3 px-3 text-text-secondary">
                                            {exec.best_model || exec.result?.best_model || '—'}
                                        </td>
                                        <td className="py-3 px-3 text-text-secondary">
                                            {formatScore(
                                                exec.metrics?.accuracy ??
                                                exec.result?.score ??
                                                exec.result?.result?.score
                                            )}
                                        </td>
                                        <td className="py-3 px-3 text-text-tertiary">
                                            {formatElapsed(exec.elapsed_seconds)}
                                        </td>
                                        <td className="py-3 px-3 text-text-tertiary text-xs">
                                            {formatDate(exec.timestamp)}
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </Card>
        </PageContainer>
    );
}

function StatCard({ icon: Icon, label, value, color }) {
    return (
        <Card>
            <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-lg bg-bg-tertiary flex items-center justify-center">
                    <Icon className={`w-5 h-5 ${color}`} />
                </div>
                <div>
                    <p className="text-xs text-text-tertiary">{label}</p>
                    <p className="text-xl font-semibold text-text-primary">{value}</p>
                </div>
            </div>
        </Card>
    );
}

function StatusBadge({ status }) {
    const s = (status || '').toLowerCase();
    if (s === 'completed') return <Badge variant="success" dot>Completed</Badge>;
    if (s === 'error' || s === 'failed') return <Badge variant="error" dot>Failed</Badge>;
    if (s === 'running') return <Badge variant="info" dot>Running</Badge>;
    return <Badge variant="neutral" dot>{status || 'Unknown'}</Badge>;
}
