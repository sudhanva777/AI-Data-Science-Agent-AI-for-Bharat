export default function Skeleton({ className = '', count = 1 }) {
    return (
        <>
            {[...Array(count)].map((_, i) => (
                <div key={i} className={`skeleton ${className}`} />
            ))}
        </>
    );
}

export function SkeletonCard() {
    return (
        <div className="card p-5">
            <div className="skeleton h-4 w-32 mb-3" />
            <div className="skeleton h-8 w-20" />
        </div>
    );
}
