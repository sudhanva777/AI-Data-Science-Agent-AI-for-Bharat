import { useState, useEffect } from 'react';
import { Activity, Server, Clock, AlertCircle, Wifi, WifiOff } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import Card, { CardHeader } from '../components/common/Card';
import Badge from '../components/common/Badge';
import { checkHealth, getMetrics } from '../services/api';

export default function Telemetry() {
    const [health, setHealth] = useState(null);
    const [metrics, setMetrics] = useState(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        const fetch = async () => {
            try {
                const [healthRes, metricsRes] = await Promise.allSettled([
                    checkHealth(),
                    getMetrics(),
                ]);
                if (healthRes.status === 'fulfilled') setHealth(healthRes.value.data);
                if (metricsRes.status === 'fulfilled') setMetrics(metricsRes.value.data);
            } catch {
                // ignore
            } finally {
                setLoading(false);
            }
        };
        fetch();
        const id = setInterval(fetch, 10000);
        return () => clearInterval(id);
    }, []);

    const isOnline = health !== null;

    return (
        <PageContainer
            title="Telemetry"
            subtitle="System health and performance metrics"
        >
            {/* Status Row */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-8">
                <Card>
                    <div className="flex items-center gap-3">
                        <div className={`w-10 h-10 rounded-lg flex items-center justify-center ${isOnline ? 'bg-success-bg' : 'bg-error-bg'}`}>
                            {isOnline ? (
                                <Wifi className="w-5 h-5 text-success" />
                            ) : (
                                <WifiOff className="w-5 h-5 text-error" />
                            )}
                        </div>
                        <div>
                            <p className="text-xs text-text-tertiary">API Status</p>
                            <p className="text-lg font-semibold text-text-primary">
                                {isOnline ? 'Online' : 'Offline'}
                            </p>
                        </div>
                    </div>
                </Card>

                <Card>
                    <div className="flex items-center gap-3">
                        <div className="w-10 h-10 rounded-lg bg-accent-bg flex items-center justify-center">
                            <Server className="w-5 h-5 text-accent" />
                        </div>
                        <div>
                            <p className="text-xs text-text-tertiary">Version</p>
                            <p className="text-lg font-semibold text-text-primary">
                                {health?.version || '—'}
                            </p>
                        </div>
                    </div>
                </Card>

                <Card>
                    <div className="flex items-center gap-3">
                        <div className={`w-10 h-10 rounded-lg flex items-center justify-center ${health?.model_loaded ? 'bg-success-bg' : 'bg-warning-bg'}`}>
                            <Activity className={`w-5 h-5 ${health?.model_loaded ? 'text-success' : 'text-warning'}`} />
                        </div>
                        <div>
                            <p className="text-xs text-text-tertiary">Model Status</p>
                            <p className="text-lg font-semibold text-text-primary">
                                {health?.model_loaded ? 'Loaded' : 'Not Loaded'}
                            </p>
                        </div>
                    </div>
                </Card>
            </div>

            {/* Health Details */}
            {health && (
                <Card className="mb-8">
                    <CardHeader icon={Server} title="System Health" subtitle="Live API response data" />
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                            <tbody>
                                {Object.entries(health).map(([key, value]) => (
                                    <tr key={key} className="border-b border-border-light last:border-0">
                                        <td className="py-2 px-3 text-text-tertiary font-mono text-xs w-48">{key}</td>
                                        <td className="py-2 px-3 text-text-primary text-xs font-mono">
                                            {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </Card>
            )}

            {/* API Metrics */}
            {metrics && (
                <Card>
                    <CardHeader icon={Activity} title="API Metrics" subtitle="Request statistics" />
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                            <tbody>
                                {Object.entries(metrics).map(([key, value]) => (
                                    <tr key={key} className="border-b border-border-light last:border-0">
                                        <td className="py-2 px-3 text-text-tertiary font-mono text-xs w-48">{key}</td>
                                        <td className="py-2 px-3 text-text-primary text-xs font-mono">
                                            {typeof value === 'object' ? JSON.stringify(value, null, 2) : String(value)}
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </Card>
            )}

            {loading && (
                <div className="space-y-4">
                    {[1, 2].map((i) => (
                        <div key={i} className="card p-5">
                            <div className="skeleton h-4 w-40 mb-3" />
                            <div className="skeleton h-3 w-full mb-2" />
                            <div className="skeleton h-3 w-3/4" />
                        </div>
                    ))}
                </div>
            )}
        </PageContainer>
    );
}
