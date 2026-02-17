import { NavLink, useLocation } from 'react-router-dom'
import { useUIStore } from '@/store/uiStore'
import { motion, AnimatePresence } from 'framer-motion'
import {
    LayoutDashboard, Database, GitBranch, Bot, TerminalSquare,
    Boxes, Activity, ChevronLeft, ChevronRight, Brain,
} from 'lucide-react'

const navSections = [
    {
        label: 'Core',
        items: [
            { path: '/', icon: LayoutDashboard, label: 'Dashboard' },
            { path: '/datasets', icon: Database, label: 'Datasets' },
        ],
    },
    {
        label: 'AI Engine',
        items: [
            { path: '/pipeline/latest', icon: GitBranch, label: 'Pipelines' },
            { path: '/assistant', icon: Bot, label: 'Assistant' },
        ],
    },
    {
        label: 'Analytics',
        items: [
            { path: '/sql', icon: TerminalSquare, label: 'SQL Analyst' },
            { path: '/models', icon: Boxes, label: 'Models' },
            { path: '/monitoring', icon: Activity, label: 'Monitoring' },
        ],
    },
]

export default function Sidebar() {
    const collapsed = useUIStore((s) => s.sidebarCollapsed)
    const toggle = useUIStore((s) => s.toggleSidebar)
    const location = useLocation()

    return (
        <aside
            style={{
                width: collapsed ? 64 : 220,
                transition: 'width 200ms ease-in-out',
            }}
            className="fixed left-0 top-0 h-screen flex flex-col z-20"
        >
            {/* Glass background layer */}
            <div
                className="absolute inset-0"
                style={{
                    background: 'rgba(255, 255, 255, 0.02)',
                    backdropFilter: 'blur(20px)',
                    WebkitBackdropFilter: 'blur(20px)',
                    borderRight: '1px solid rgba(255, 255, 255, 0.06)',
                }}
            />

            {/* Content */}
            <div className="relative flex flex-col h-full z-10">
                {/* Logo */}
                <div className="flex items-center gap-3 px-4" style={{ height: 60 }}>
                    <div
                        className="flex-shrink-0 rounded-xl flex items-center justify-center"
                        style={{
                            width: 34, height: 34,
                            background: 'linear-gradient(135deg, #6c63ff, #38bdf8)',
                            boxShadow: '0 0 20px rgba(108, 99, 255, 0.25)',
                        }}
                    >
                        <Brain size={18} color="#fff" />
                    </div>
                    <AnimatePresence>
                        {!collapsed && (
                            <motion.div
                                initial={{ opacity: 0, width: 0 }}
                                animate={{ opacity: 1, width: 'auto' }}
                                exit={{ opacity: 0, width: 0 }}
                                className="overflow-hidden whitespace-nowrap"
                            >
                                <div className="font-display font-[800] text-sm leading-tight text-white">
                                    DataMind AI
                                </div>
                                <div className="text-[10px] text-neutral-500">
                                    v2.0 workspace
                                </div>
                            </motion.div>
                        )}
                    </AnimatePresence>
                </div>

                {/* Navigation */}
                <nav className="flex-1 overflow-y-auto px-2 py-3" style={{ scrollbarWidth: 'thin' }}>
                    {navSections.map((section) => (
                        <div key={section.label} className="mb-5">
                            <AnimatePresence>
                                {!collapsed && (
                                    <motion.div
                                        initial={{ opacity: 0 }}
                                        animate={{ opacity: 1 }}
                                        exit={{ opacity: 0 }}
                                        className="text-label px-3 mb-2"
                                        style={{ color: 'rgba(255,255,255,0.25)', fontSize: 10, letterSpacing: '0.08em' }}
                                    >
                                        {section.label}
                                    </motion.div>
                                )}
                            </AnimatePresence>
                            {section.items.map(({ path, icon: Icon, label }) => {
                                const isActive = path === '/' ? location.pathname === '/' : location.pathname.startsWith(path)
                                return (
                                    <NavLink key={path} to={path} className="block">
                                        <div
                                            className="flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium"
                                            style={{
                                                transition: 'all 200ms ease-out',
                                                backgroundColor: isActive ? 'rgba(255, 255, 255, 0.06)' : 'transparent',
                                                borderLeft: isActive ? '2px solid #818cf8' : '2px solid transparent',
                                                color: isActive ? '#e0e7ff' : 'rgba(255,255,255,0.45)',
                                                boxShadow: isActive ? 'inset 0 1px 1px rgba(255,255,255,0.05)' : 'none',
                                            }}
                                            onMouseEnter={(e) => {
                                                if (!isActive) {
                                                    (e.currentTarget as HTMLElement).style.backgroundColor = 'rgba(255, 255, 255, 0.05)';
                                                    (e.currentTarget as HTMLElement).style.color = '#e4e4e7';
                                                }
                                            }}
                                            onMouseLeave={(e) => {
                                                if (!isActive) {
                                                    (e.currentTarget as HTMLElement).style.backgroundColor = 'transparent';
                                                    (e.currentTarget as HTMLElement).style.color = 'rgba(255,255,255,0.45)';
                                                }
                                            }}
                                        >
                                            <Icon size={16} className="flex-shrink-0" style={{ opacity: isActive ? 1 : 0.7 }} />
                                            <AnimatePresence>
                                                {!collapsed && (
                                                    <motion.span
                                                        initial={{ opacity: 0, width: 0 }}
                                                        animate={{ opacity: 1, width: 'auto' }}
                                                        exit={{ opacity: 0, width: 0 }}
                                                        className="overflow-hidden whitespace-nowrap"
                                                    >
                                                        {label}
                                                    </motion.span>
                                                )}
                                            </AnimatePresence>
                                        </div>
                                    </NavLink>
                                )
                            })}
                        </div>
                    ))}
                </nav>

                {/* Collapse Toggle */}
                <button
                    onClick={toggle}
                    className="flex items-center justify-center mx-2 mb-3 rounded-xl py-2.5"
                    style={{
                        backgroundColor: 'rgba(255, 255, 255, 0.04)',
                        color: 'rgba(255,255,255,0.35)',
                        border: '1px solid rgba(255, 255, 255, 0.06)',
                        cursor: 'pointer',
                        transition: 'all 200ms ease-out',
                    }}
                >
                    {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
                </button>
            </div>
        </aside>
    )
}
