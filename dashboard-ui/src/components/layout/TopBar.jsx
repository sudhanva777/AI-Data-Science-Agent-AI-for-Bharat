import { useState, useEffect } from 'react';
import { Activity, Cpu, Wifi, WifiOff } from 'lucide-react';
import { checkHealth } from '../../services/api';
import { HEALTH_POLL_MS } from '../../utils/constants';

export default function TopBar() {
    const [health, setHealth] = useState(null);

    useEffect(() => {
        const poll = async () => {
            try {
                const res = await checkHealth();
                setHealth(res.data);
            } catch {
                setHealth(null);
            }
        };
        poll();
        const id = setInterval(poll, HEALTH_POLL_MS);
        return () => clearInterval(id);
    }, []);

    const isOnline = health !== null;

    return (
        <header className="h-16 bg-bg-primary border-b border-border-light flex items-center px-6 shrink-0">
            {/* Logo */}
            <div className="flex items-center gap-3">
                <div className="w-8 h-8 rounded-lg bg-accent flex items-center justify-center">
                    <Cpu className="w-4 h-4 text-white" />
                </div>
                <div>
                    <h1 className="text-sm font-semibold text-text-primary leading-tight">
                        AI Data Science Employee
                    </h1>
                    <p className="text-xs text-text-tertiary leading-tight">AutoML Platform</p>
                </div>
            </div>

            {/* Spacer */}
            <div className="flex-1" />

            {/* Health Badges */}
            <div className="flex items-center gap-3">
                <div className={`badge ${isOnline ? 'badge-success' : 'badge-error'}`}>
                    {isOnline ? (
                        <Wifi className="w-3 h-3" />
                    ) : (
                        <WifiOff className="w-3 h-3" />
                    )}
                    <span>API {isOnline ? 'Online' : 'Offline'}</span>
                </div>

                {health?.model_loaded && (
                    <div className="badge badge-info">
                        <Activity className="w-3 h-3" />
                        <span>Model Ready</span>
                    </div>
                )}

                {health && (
                    <div className="badge badge-neutral">
                        <span>v{health.version || '0.8'}</span>
                    </div>
                )}
            </div>
        </header>
    );
}
