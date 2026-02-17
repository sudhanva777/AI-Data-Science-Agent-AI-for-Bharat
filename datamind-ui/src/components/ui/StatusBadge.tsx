const palettes: Record<string, string> = {
    success: "bg-emerald-500/10 text-emerald-300 border-emerald-500/15",
    warning: "bg-amber-500/10  text-amber-300  border-amber-500/15",
    error: "bg-rose-500/10   text-rose-300   border-rose-500/15",
    info: "bg-indigo-500/10 text-indigo-300 border-indigo-500/15",
    neutral: "bg-white/5 text-neutral-400 border-white/10",
};

export const StatusBadge = ({
    status,
    label,
}: {
    status: string;
    label: string;
}) => (
    <span
        className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${palettes[status] ?? palettes.neutral}`}
    >
        {label}
    </span>
);
