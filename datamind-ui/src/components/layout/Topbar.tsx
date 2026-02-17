import { useUIStore } from '@/store/uiStore'
import { Search, Bell, Upload, Zap } from 'lucide-react'

export default function Topbar() {
    const pageTitle = useUIStore((s) => s.pageTitle)
    const openCmd = useUIStore((s) => s.openCommandPalette)

    return (
        <header
            className="sticky top-0 z-10 flex items-center justify-between px-8"
            style={{
                height: 56,
                background: 'rgba(255, 255, 255, 0.02)',
                backdropFilter: 'blur(20px)',
                WebkitBackdropFilter: 'blur(20px)',
                borderBottom: '1px solid rgba(255, 255, 255, 0.06)',
            }}
        >
            {/* Left: Page title */}
            <h1 className="text-section-title tracking-tight text-white">
                {pageTitle}
            </h1>

            {/* Center: Command palette trigger */}
            <button
                onClick={openCmd}
                className="flex items-center gap-2 rounded-full px-4 py-2 text-sm"
                style={{
                    backgroundColor: 'rgba(255, 255, 255, 0.05)',
                    color: 'rgba(255,255,255,0.4)',
                    border: '1px solid rgba(255, 255, 255, 0.08)',
                    cursor: 'pointer',
                    transition: 'all 200ms ease-out',
                }}
            >
                <Search size={14} />
                <span>Search…</span>
                <kbd className="text-mono-data ml-2 rounded-md px-1.5 py-0.5" style={{ backgroundColor: 'rgba(255,255,255,0.06)', fontSize: 10 }}>
                    ⌘K
                </kbd>
            </button>

            {/* Right: Actions */}
            <div className="flex items-center gap-3">
                <button
                    className="relative p-2.5 rounded-xl"
                    style={{
                        color: 'rgba(255,255,255,0.4)',
                        background: 'rgba(255, 255, 255, 0.04)',
                        border: '1px solid rgba(255, 255, 255, 0.06)',
                        cursor: 'pointer',
                        transition: 'all 200ms ease-out',
                    }}
                >
                    <Bell size={16} />
                </button>

                <button
                    className="flex items-center gap-2 rounded-xl px-3.5 py-2 text-sm"
                    style={{
                        color: 'rgba(255,255,255,0.6)',
                        background: 'rgba(255, 255, 255, 0.04)',
                        border: '1px solid rgba(255, 255, 255, 0.08)',
                        cursor: 'pointer',
                        transition: 'all 200ms ease-out',
                    }}
                >
                    <Upload size={14} />
                    Import Dataset
                </button>

                <button
                    className="flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium"
                    style={{
                        background: 'linear-gradient(135deg, #6366f1, #8b5cf6)',
                        color: '#fff',
                        border: 'none',
                        cursor: 'pointer',
                        transition: 'all 200ms ease-out',
                        boxShadow: '0 0 20px rgba(99, 102, 241, 0.25)',
                    }}
                >
                    <Zap size={14} />
                    Run Pipeline
                </button>
            </div>
        </header>
    )
}
