export default function PageContainer({ title, subtitle, action, children }) {
    return (
        <div className="px-8 py-6 max-w-6xl mx-auto">
            {/* Page Header */}
            {(title || action) && (
                <div className="flex items-center justify-between mb-6">
                    <div>
                        {title && (
                            <h1 className="text-2xl font-semibold text-text-primary">{title}</h1>
                        )}
                        {subtitle && (
                            <p className="text-sm text-text-tertiary mt-1">{subtitle}</p>
                        )}
                    </div>
                    {action && <div>{action}</div>}
                </div>
            )}

            {/* Content */}
            {children}
        </div>
    );
}
