import { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { Activity, Shield, Cpu } from 'lucide-react';
import { checkHealth, checkV2Health } from '../services/api';

export default function Header() {
    const [status, setStatus] = useState({ v1: null, v2: null });

    useEffect(() => {
        const poll = async () => {
            try {
                const [h1, h2] = await Promise.allSettled([checkHealth(), checkV2Health()]);
                setStatus({
                    v1: h1.status === 'fulfilled' ? 'healthy' : 'offline',
                    v2: h2.status === 'fulfilled' ? 'healthy' : 'offline',
                });
            } catch {
                setStatus({ v1: 'offline', v2: 'offline' });
            }
        };
        poll();
        const id = setInterval(poll, 15000);
        return () => clearInterval(id);
    }, []);

    const StatusDot = ({ state, label }) => (
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-full glass text-xs font-medium">
            <span
                className={`w-2 h-2 rounded-full ${state === 'healthy'
                        ? 'bg-success shadow-[0_0_8px_rgba(34,197,94,0.6)]'
                        : state === 'offline'
                            ? 'bg-danger shadow-[0_0_8px_rgba(239,68,68,0.6)]'
                            : 'bg-text-muted animate-pulse'
                    }`}
            />
            <span className="text-text-secondary">{label}</span>
        </div>
    );

    return (
        <motion.header
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, ease: 'easeOut' }}
            className="relative"
        >
            <div className="flex items-center justify-between py-8">
                {/* Logo + Title */}
                <div className="flex items-center gap-4">
                    <div className="w-10 h-10 rounded-xl bg-accent/10 border border-accent/20 flex items-center justify-center">
                        <Cpu className="w-5 h-5 text-accent-light" />
                    </div>
                    <div>
                        <h1 className="text-2xl font-semibold tracking-tight text-text-primary">
                            AI Data Science Employee
                        </h1>
                        <p className="text-sm text-text-muted mt-0.5">
                            Autonomous ML Pipeline — v2.0 Production
                        </p>
                    </div>
                </div>

                {/* Status Badges */}
                <div className="flex items-center gap-3">
                    <StatusDot state={status.v1} label="v1 Engine" />
                    <StatusDot state={status.v2} label="v2 Supervisor" />
                </div>
            </div>

            {/* Animated gradient line */}
            <div className="glow-line w-full rounded-full" />
        </motion.header>
    );
}
