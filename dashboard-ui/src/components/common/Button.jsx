import { Loader2 } from 'lucide-react';

const variants = {
    primary: 'btn-primary',
    secondary: 'btn-secondary',
    ghost: 'btn-ghost',
};

export default function Button({
    children,
    variant = 'primary',
    loading = false,
    disabled = false,
    icon: Icon,
    className = '',
    ...props
}) {
    return (
        <button
            className={`btn ${variants[variant] || variants.primary} ${className}`}
            disabled={disabled || loading}
            {...props}
        >
            {loading ? (
                <Loader2 className="w-4 h-4 animate-spin" />
            ) : Icon ? (
                <Icon className="w-4 h-4" />
            ) : null}
            {children}
        </button>
    );
}
