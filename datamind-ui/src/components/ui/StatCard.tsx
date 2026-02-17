import { motion } from 'framer-motion'
import { TrendingUp, TrendingDown, Minus } from 'lucide-react'

interface StatCardProps {
    value: string | number
    label: string
    trend?: number
    trendDirection?: 'up' | 'down' | 'neutral'
    accentColor: string
    loading?: boolean
}

export default function StatCard({ value, label, trend, trendDirection = 'neutral', accentColor, loading }: StatCardProps) {
    if (loading) {
        return (
            <div
                className="rounded-2xl p-5"
                style={{
                    background: 'rgba(255, 255, 255, 0.03)',
                    border: '1px solid rgba(255, 255, 255, 0.08)',
                }}
            >
                <div className="skeleton h-8 w-20 mb-2" />
                <div className="skeleton h-3 w-24" />
            </div>
        )
    }

    const TrendIcon = trendDirection === 'up' ? TrendingUp : trendDirection === 'down' ? TrendingDown : Minus
    const trendColor = trendDirection === 'up' ? 'var(--color-success)' : trendDirection === 'down' ? 'var(--color-error)' : 'var(--color-text-muted)'

    return (
        <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            className="rounded-2xl p-5 relative overflow-hidden"
            style={{
                background: 'rgba(255, 255, 255, 0.04)',
                backdropFilter: 'blur(12px)',
                WebkitBackdropFilter: 'blur(12px)',
                border: '1px solid rgba(255, 255, 255, 0.08)',
                transition: 'all 300ms ease-out',
            }}
            whileHover={{
                y: -2,
                boxShadow: '0 0 20px rgba(99, 102, 241, 0.1)',
            }}
            transition={{ duration: 0.2 }}
        >
            {/* Top accent border */}
            <div
                className="absolute top-0 left-0 right-0 h-[2px]"
                style={{ background: `linear-gradient(90deg, ${accentColor}, ${accentColor}44)` }}
            />

            <div className="font-display font-[800] text-2xl tracking-tight text-white">
                {value}
            </div>
            <div className="flex items-center justify-between mt-1.5">
                <span className="text-label text-neutral-500">
                    {label}
                </span>
                {trend !== undefined && (
                    <span className="flex items-center gap-1 text-xs font-medium" style={{ color: trendColor }}>
                        <TrendIcon size={12} />
                        {Math.abs(trend)}%
                    </span>
                )}
            </div>
        </motion.div>
    )
}
