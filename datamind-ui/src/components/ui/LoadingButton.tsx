const variants: Record<string, string> = {
    primary:
        "bg-gradient-to-r from-indigo-500 to-violet-500 hover:from-indigo-400 hover:to-violet-400 text-white shadow-lg hover:shadow-violet-500/20",
    secondary:
        "bg-transparent border border-white/10 hover:bg-white/5 text-neutral-200",
    danger:
        "bg-rose-500/10 hover:bg-rose-500/20 text-rose-300 border border-rose-500/20",
    ghost:
        "bg-white/5 hover:bg-white/8 text-neutral-300 border border-white/8",
};

export const LoadingButton = ({
    loading = false,
    onClick,
    disabled,
    children,
    className = "",
    variant = "primary",
}: any) => (
    <button
        onClick={onClick}
        disabled={loading || disabled}
        className={`inline-flex items-center gap-2 px-5 py-2.5 rounded-full font-medium text-sm
      transition-all duration-200 ease-out hover:scale-[1.01] active:scale-[0.98]
      disabled:opacity-50 disabled:cursor-not-allowed disabled:scale-100
      ${variants[variant]} ${className}`}
    >
        {loading && (
            <svg
                className="animate-spin h-4 w-4 shrink-0"
                fill="none"
                viewBox="0 0 24 24"
            >
                <circle
                    className="opacity-25"
                    cx="12"
                    cy="12"
                    r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                />
                <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8v8H4z"
                />
            </svg>
        )}
        {children}
    </button>
);
