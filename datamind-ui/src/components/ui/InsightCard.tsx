import type { Insight } from '@/types'
import { motion } from 'framer-motion'
import { X } from 'lucide-react'

const borderColors: Record<Insight['type'], string> = {
    finding: '#818cf8',
    warning: '#fbbf24',
    anomaly: '#fb7185',
}

interface InsightCardProps {
    insight: { type: 'finding' | 'warning' | 'anomaly'; title: string; body: string; confidence: number; dataset_name?: string }
    onDismiss?: () => void
}

export default function InsightCard({ insight, onDismiss }: InsightCardProps) {
    return (
        <motion.div
            initial={{ opacity: 0, x: -8 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 8 }}
            whileHover={{ scale: 1.01 }}
            className="rounded-2xl p-4 relative"
            style={{
                background: 'rgba(255, 255, 255, 0.03)',
                backdropFilter: 'blur(12px)',
                WebkitBackdropFilter: 'blur(12px)',
                border: '1px solid rgba(255, 255, 255, 0.08)',
                borderLeft: `3px solid ${borderColors[insight.type]}`,
                transition: 'all 200ms ease-out',
            }}
        >
            {onDismiss && (
                <button
                    onClick={onDismiss}
                    className="absolute top-3 right-3 p-1 rounded-lg"
                    style={{
                        color: 'rgba(255,255,255,0.3)',
                        background: 'rgba(255,255,255,0.05)',
                        border: 'none',
                        cursor: 'pointer',
                        transition: 'all 200ms',
                    }}
                >
                    <X size={14} />
                </button>
            )}
            <div className="text-card-title mb-1 text-white">
                {insight.title}
            </div>
            <p className="text-body mb-3 text-neutral-400" style={{ fontSize: 13 }}>
                {insight.body}
            </p>
            <div className="flex items-center gap-2">
                <span
                    className="text-mono-data px-2.5 py-1 rounded-lg"
                    style={{
                        backgroundColor: 'rgba(255,255,255,0.05)',
                        color: borderColors[insight.type],
                        fontSize: 11,
                    }}
                >
                    {Math.round(insight.confidence * 100)}% confidence
                </span>
                {insight.dataset_name && (
                    <span
                        className="text-mono-data px-2.5 py-1 rounded-lg"
                        style={{
                            backgroundColor: 'rgba(255,255,255,0.05)',
                            color: 'rgba(255,255,255,0.35)',
                            fontSize: 11,
                        }}
                    >
                        {insight.dataset_name}
                    </span>
                )}
            </div>
        </motion.div>
    )
}
