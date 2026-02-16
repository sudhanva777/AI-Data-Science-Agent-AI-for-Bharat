import { Outlet } from 'react-router-dom';
import TopBar from './TopBar';
import Sidebar from './Sidebar';

export default function AppShell() {
    return (
        <div className="h-screen flex flex-col overflow-hidden">
            <TopBar />
            <div className="flex flex-1 overflow-hidden">
                <Sidebar />
                <main className="flex-1 overflow-y-auto bg-bg-secondary">
                    <Outlet />
                </main>
            </div>
        </div>
    );
}
