export default function Card({ children, className = '', hover = true, ...props }) {
    return (
        <div
            className={`card p-5 ${hover ? '' : 'hover:shadow-sm hover:border-border-light'} ${className}`}
            {...props}
        >
            {children}
        </div>
    );
}

export function CardHeader({ title, subtitle, action, icon: Icon }) {
    return (
        <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
                {Icon && (
                    <div className="w-8 h-8 rounded-lg bg-bg-tertiary flex items-center justify-center">
                        <Icon className="w-4 h-4 text-text-secondary" />
                    </div>
                )}
                <div>
                    <h3 className="text-sm font-semibold text-text-primary">{title}</h3>
                    {subtitle && (
                        <p className="text-xs text-text-tertiary mt-0.5">{subtitle}</p>
                    )}
                </div>
            </div>
            {action && <div>{action}</div>}
        </div>
    );
}
