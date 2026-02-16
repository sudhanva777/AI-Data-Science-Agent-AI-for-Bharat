import { motion } from 'framer-motion';
import { Sparkles, AlertTriangle, CheckCircle, Info, Lightbulb } from 'lucide-react';

const typeStyles = {
    success: 'border-success/20 bg-success/5',
    warning: 'border-warning/20 bg-warning/5',
    info: 'border-accent/20 bg-accent/5',
};

const iconStyles = {
    success: 'text-success',
    warning: 'text-warning',
    info: 'text-accent-light',
};

const typeIcons = {
    success: CheckCircle,
    warning: AlertTriangle,
    info: Lightbulb,
};

function renderBold(text) {
    const parts = text.split(/\*\*(.*?)\*\*/g);
    return parts.map((part, i) =>
        i % 2 === 1 ? (
            <span key={i} className="text-text-primary font-semibold">
                {part}
            </span>
        ) : (
            part
        )
    );
}

/**
 * Normalize insights from backend.
 * Backend can return:
 *   - string[]  e.g. ["Dataset quality high", "Top predictors..."]
 *   - object[]  e.g. [{text, type, icon}, ...]
 * We normalise both into { text, type, icon } objects.
 */
function normalizeInsights(raw) {
    if (!raw || !Array.isArray(raw) || raw.length === 0) return null;

    return raw.map((item, i) => {
        if (typeof item === 'string') {
            // Heuristic: classify by keywords
            const lower = item.toLowerCase();
            let type = 'info';
            if (lower.includes('warning') || lower.includes('imbalance') || lower.includes('missing') || lower.includes('caution')) {
                type = 'warning';
            } else if (lower.includes('high') || lower.includes('completed') || lower.includes('success') || lower.includes('good')) {
                type = 'success';
            }
            return { text: item, type, icon: typeIcons[type] || Info };
        }
        // Already an object
        return {
            text: item.text || item.message || String(item),
            type: item.type || 'info',
            icon: item.icon || typeIcons[item.type] || Info,
        };
    });
}

export default function InsightPanel({ insights }) {
    const items = normalizeInsights(insights);

    if (!items) {
        return (
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.4 }}
                className="glass rounded-2xl p-6"
            >
                <div className="flex items-center gap-3 mb-5">
                    <div className="w-8 h-8 rounded-lg bg-amber-500/10 flex items-center justify-center">
                        <Sparkles className="w-4 h-4 text-amber-400" />
                    </div>
                    <h2 className="text-lg font-semibold">AI Insights</h2>
                </div>
                <p className="text-sm text-text-muted text-center py-6">
                    Run the pipeline to generate AI insights
                </p>
            </motion.div>
        );
    }

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.4 }}
            className="glass rounded-2xl p-6 glass-hover transition-all duration-300"
        >
            <div className="flex items-center gap-3 mb-5">
                <div className="w-8 h-8 rounded-lg bg-amber-500/10 flex items-center justify-center">
                    <Sparkles className="w-4 h-4 text-amber-400" />
                </div>
                <h2 className="text-lg font-semibold">AI Insights</h2>
            </div>

            <div className="space-y-3">
                {items.map((item, i) => {
                    const Icon = item.icon || Info;
                    return (
                        <motion.div
                            key={i}
                            initial={{ opacity: 0, x: -10 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ delay: 0.5 + i * 0.08 }}
                            className={`flex items-start gap-3 px-4 py-3 rounded-xl border
                ${typeStyles[item.type] || typeStyles.info}
                transition-all duration-200 hover:scale-[1.01]`}
                        >
                            <Icon
                                className={`w-4 h-4 mt-0.5 flex-shrink-0 ${iconStyles[item.type] || iconStyles.info
                                    }`}
                            />
                            <p className="text-sm text-text-secondary leading-relaxed">
                                {renderBold(item.text)}
                            </p>
                        </motion.div>
                    );
                })}
            </div>
        </motion.div>
    );
}
