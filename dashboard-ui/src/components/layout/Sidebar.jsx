import { NavLink } from 'react-router-dom';
import {
    LayoutDashboard,
    Play,
    History,
    Box,
    Activity,
} from 'lucide-react';
import { NAV_ITEMS } from '../../utils/constants';

const iconMap = {
    LayoutDashboard,
    Play,
    History,
    Box,
    Activity,
};

export default function Sidebar() {
    return (
        <aside className="w-60 bg-bg-primary border-r border-border-light flex flex-col shrink-0">
            <nav className="flex-1 px-3 py-4 space-y-1">
                {NAV_ITEMS.map(({ path, label, icon }) => {
                    const Icon = iconMap[icon] || LayoutDashboard;
                    return (
                        <NavLink
                            key={path}
                            to={path}
                            end={path === '/'}
                            className={({ isActive }) =>
                                `sidebar-link ${isActive ? 'active' : ''}`
                            }
                        >
                            <Icon className="w-4 h-4" />
                            <span>{label}</span>
                        </NavLink>
                    );
                })}
            </nav>

            {/* Footer */}
            <div className="px-4 py-4 border-t border-border-light">
                <p className="text-xs text-text-disabled">
                    v2.1 &middot; Production
                </p>
            </div>
        </aside>
    );
}
