const variants = {
    success: 'badge-success',
    warning: 'badge-warning',
    error: 'badge-error',
    info: 'badge-info',
    neutral: 'badge-neutral',
};

export default function Badge({ variant = 'neutral', children, dot = false }) {
    return (
        <span className={`badge ${variants[variant] || variants.neutral}`}>
            {dot && (
                <span
                    className="w-1.5 h-1.5 rounded-full"
                    style={{ background: 'currentColor' }}
                />
            )}
            {children}
        </span>
    );
}
