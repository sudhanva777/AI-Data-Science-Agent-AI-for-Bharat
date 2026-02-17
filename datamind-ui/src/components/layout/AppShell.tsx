import { Outlet } from 'react-router-dom'
import Sidebar from './Sidebar'
import Topbar from './Topbar'
import { useUIStore } from '@/store/uiStore'

export default function AppShell() {
    const collapsed = useUIStore((s) => s.sidebarCollapsed)
    const sidebarWidth = collapsed ? 64 : 220

    return (
        <div
            className="flex min-h-screen"
            style={{
                background: 'linear-gradient(135deg, #0b1220 0%, #0f172a 40%, #111827 100%)',
            }}
        >
            <Sidebar />
            <div
                className="flex-1 flex flex-col min-w-0"
                style={{ marginLeft: sidebarWidth, transition: 'margin-left 200ms ease-in-out' }}
            >
                <Topbar />
                <main className="flex-1 p-8">
                    <Outlet />
                </main>
            </div>
        </div>
    )
}
