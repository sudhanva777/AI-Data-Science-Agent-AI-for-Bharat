import { motion } from 'framer-motion';
import {
    Database,
    Cpu,
    Target,
    Trophy,
    Clock,
    BarChart3,
} from 'lucide-react';

const metrics = [
    { key: 'dataset', icon: Database, label: 'Dataset', color: 'text-blue-400' },
    { key: 'model', icon: Cpu, label: 'Best Model', color: 'text-purple-400' },
    { key: 'task_type', icon: Target, label: 'Task Type', color: 'text-amber-400' },
    { key: 'score', icon: Trophy, label: 'Performance', color: 'text-emerald-400' },
    { key: 'time', icon: Clock, label: 'Elapsed', color: 'text-sky-400' },
    { key: 'mode', icon: BarChart3, label: 'Mode', color: 'text-rose-400' },
];

/**
 * Extract display values from the backend result.
 * The backend can nest data several levels deep — we try
 * the most common locations in order of specificity.
 */
function extractDisplay(result) {
    const r = result || {};
    const inner = r.result || {};
    const deep = inner.result || {};

    // Dataset name — try several paths
    const dataset =
        r.dataset ||
        inner.data_path ||
        r.output_dir?.split('/').pop() ||
        '—';

    // Best model
    const model =
        r.best_model ||
        inner.best_model ||
        deep.best_model ||
        '—';

    // Task type
    const taskType =
        r.task_type ||
        inner.problem_type ||
        deep.problem_type ||
        inner.task_type ||
        '—';

    // Primary score — look in metrics dict first, then flat fields
    const metricsObj = r.metrics || inner.metrics || deep.metrics || {};
    const rawScore =
        metricsObj.accuracy ??
        metricsObj.f1 ??
        metricsObj.r2 ??
        r.score ??
        inner.score ??
        deep.score ??
        null;
    const score = rawScore !== null ? `${(rawScore * 100).toFixed(1)}%` : '—';

    // Elapsed time
    const time =
        r.elapsed_seconds != null
            ? `${r.elapsed_seconds}s`
            : inner.elapsed_seconds != null
                ? `${inner.elapsed_seconds}s`
                : '—';

    // Mode
    const mode = (r.mode || '').toUpperCase() || '—';

    return { dataset, model, task_type: taskType, score, time, mode };
}

export default function SummaryCard({ result }) {
    if (!result) {
        return (
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.2 }}
                className="glass rounded-2xl p-6"
            >
                <h2 className="text-lg font-semibold mb-4 text-text-secondary">Execution Summary</h2>
                <div className="grid grid-cols-3 gap-3">
                    {[...Array(6)].map((_, i) => (
                        <div key={i} className="h-20 rounded-xl skeleton" />
                    ))}
                </div>
            </motion.div>
        );
    }

    const data = extractDisplay(result);

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.2 }}
            className="glass rounded-2xl p-6 glass-hover transition-all duration-300"
        >
            <div className="flex items-center justify-between mb-5">
                <h2 className="text-lg font-semibold">Execution Summary</h2>
                <span
                    className={`px-2.5 py-1 rounded-full text-xs font-medium ${result.status === 'completed' || result.status === 'COMPLETED'
                        ? 'bg-success/10 text-success'
                        : result.status === 'error'
                            ? 'bg-danger/10 text-danger'
                            : 'bg-warning/10 text-warning'
                        }`}
                >
                    {result.status}
                </span>
            </div>

            <div className="grid grid-cols-3 gap-3">
                {metrics.map(({ key, icon: Icon, label, color }, i) => (
                    <motion.div
                        key={key}
                        initial={{ opacity: 0, scale: 0.9 }}
                        animate={{ opacity: 1, scale: 1 }}
                        transition={{ delay: 0.3 + i * 0.06 }}
                        className="bg-surface-2/60 rounded-xl p-4 border border-border
              hover:border-border-hover hover:bg-surface-2 transition-all duration-200
              group cursor-default"
                    >
                        <div className="flex items-center gap-2 mb-2">
                            <Icon className={`w-3.5 h-3.5 ${color} opacity-70 group-hover:opacity-100 transition-opacity`} />
                            <span className="text-xs text-text-muted">{label}</span>
                        </div>
                        <p className="text-sm font-semibold text-text-primary truncate" title={data[key]}>
                            {data[key]}
                        </p>
                    </motion.div>
                ))}
            </div>
        </motion.div>
    );
}
