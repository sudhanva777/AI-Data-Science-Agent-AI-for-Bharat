import { useNavigate } from 'react-router-dom';
import { History, Database, Play } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import Card, { CardHeader } from '../components/common/Card';
import Badge from '../components/common/Badge';
import Button from '../components/common/Button';
import { useExecutionStore } from '../store/executionStore';
import { formatScore, formatElapsed, formatDate } from '../utils/formatters';

export default function Executions() {
    const navigate = useNavigate();
    const executions = useExecutionStore((s) => s.executions);

    return (
        <PageContainer
            title="Executions"
            subtitle={`${executions.length} pipeline runs`}
            action={
                <Button icon={Play} onClick={() => navigate('/run')}>
                    New Execution
                </Button>
            }
        >
            <Card>
                {executions.length === 0 ? (
                    <div className="text-center py-16">
                        <Database className="w-12 h-12 text-text-disabled mx-auto mb-4" />
                        <p className="text-text-tertiary mb-4">No executions yet</p>
                        <Button icon={Play} onClick={() => navigate('/run')}>
                            Run Pipeline
                        </Button>
                    </div>
                ) : (
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                            <thead>
                                <tr className="border-b border-border-light">
                                    <th className="text-left py-3 px-4 text-text-tertiary font-medium">Dataset</th>
                                    <th className="text-left py-3 px-4 text-text-tertiary font-medium">Mode</th>
                                    <th className="text-left py-3 px-4 text-text-tertiary font-medium">Status</th>
                                    <th className="text-left py-3 px-4 text-text-tertiary font-medium">Best Model</th>
                                    <th className="text-left py-3 px-4 text-text-tertiary font-medium">Score</th>
                                    <th className="text-left py-3 px-4 text-text-tertiary font-medium">Elapsed</th>
                                    <th className="text-left py-3 px-4 text-text-tertiary font-medium">Date</th>
                                </tr>
                            </thead>
                            <tbody>
                                {executions.map((exec) => {
                                    const score =
                                        exec.metrics?.accuracy ??
                                        exec.result?.score ??
                                        exec.result?.result?.score ??
                                        null;

                                    return (
                                        <tr
                                            key={exec.id}
                                            className="border-b border-border-light hover:bg-bg-tertiary cursor-pointer transition-colors"
                                            onClick={() => navigate(`/executions/${exec.id}`)}
                                        >
                                            <td className="py-3 px-4 font-medium text-text-primary">
                                                {exec.dataset || '—'}
                                            </td>
                                            <td className="py-3 px-4">
                                                <Badge variant="neutral">
                                                    {(exec.mode || '—').toUpperCase()}
                                                </Badge>
                                            </td>
                                            <td className="py-3 px-4">
                                                <StatusBadge status={exec.status} />
                                            </td>
                                            <td className="py-3 px-4 text-text-secondary">
                                                {exec.best_model || exec.result?.best_model || exec.result?.result?.best_model || '—'}
                                            </td>
                                            <td className="py-3 px-4 text-text-secondary">
                                                {formatScore(score)}
                                            </td>
                                            <td className="py-3 px-4 text-text-tertiary">
                                                {formatElapsed(exec.elapsed_seconds)}
                                            </td>
                                            <td className="py-3 px-4 text-text-tertiary text-xs">
                                                {formatDate(exec.timestamp)}
                                            </td>
                                        </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                )}
            </Card>
        </PageContainer>
    );
}

function StatusBadge({ status }) {
    const s = (status || '').toLowerCase();
    if (s === 'completed') return <Badge variant="success" dot>Completed</Badge>;
    if (s === 'error' || s === 'failed') return <Badge variant="error" dot>Failed</Badge>;
    if (s === 'running') return <Badge variant="info" dot>Running</Badge>;
    return <Badge variant="neutral" dot>{status || 'Unknown'}</Badge>;
}
