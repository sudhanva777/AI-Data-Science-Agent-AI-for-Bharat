import { useEffect, useState, useCallback } from "react";
import { useQuery } from "@tanstack/react-query";
import { motion } from "framer-motion";
import { useUIStore } from "@/store/uiStore";
import { useDatasetStore } from "@/stores/useDatasetStore";
import { datasetsApi } from "@/api/datasets.api";
import { uiFeedback } from "@/system/uiFeedback";
import {
    Upload,
    FileText,
    Search,
    ArrowUpFromLine,
    Loader2,
} from "lucide-react";

// Helper to colorize quality score
const qualityColor = (score: number) =>
    score >= 90
        ? "#6ee7b7"
        : score >= 70
            ? "#fbbf24"
            : "#fca5a5";

const stagger = {
    hidden: { opacity: 0 },
    show: { opacity: 1, transition: { staggerChildren: 0.06 } },
};
const fadeUp = { hidden: { opacity: 0, y: 12 }, show: { opacity: 1, y: 0 } };

export default function Datasets() {
    const setTitle = useUIStore((s) => s.setPageTitle);
    useEffect(() => {
        setTitle("Datasets");
    }, [setTitle]);

    const { datasets, setDatasets, selected, selectDataset } = useDatasetStore();
    const [search, setSearch] = useState("");
    const [isDragOver, setIsDragOver] = useState(false);

    // Use React Query for fetching
    const { data: fetchedDatasets, isLoading: loading, error } = useQuery({
        queryKey: ["datasets"],
        queryFn: datasetsApi.list,
    });

    useEffect(() => {
        if (fetchedDatasets) setDatasets(fetchedDatasets);
    }, [fetchedDatasets, setDatasets]);

    useEffect(() => {
        if (error) {
            uiFeedback.toastError("Failed to load datasets: " + (error as any).message);
        }
    }, [error]);

    const filtered = datasets.filter((d: any) =>
        d.name.toLowerCase().includes(search.toLowerCase())
    );

    const handleDrop = useCallback((e: React.DragEvent) => {
        e.preventDefault();
        setIsDragOver(false);
        uiFeedback.toastSuccess("Upload feature coming soon!");
    }, []);

    if (loading && datasets.length === 0) {
        return (
            <div className="flex items-center justify-center h-64">
                <Loader2 size={24} className="animate-spin text-violet-400" />
            </div>
        );
    }

    return (
        <motion.div
            variants={stagger}
            initial="hidden"
            animate="show"
            className="flex flex-col gap-8"
        >
            {/* Upload Drop Zone */}
            <motion.div
                variants={fadeUp}
                className="rounded-2xl p-8 flex flex-col items-center justify-center gap-3 transition-all"
                style={{
                    border: isDragOver
                        ? "2px dashed #818cf8"
                        : "2px dashed rgba(255,255,255,0.1)",
                    backgroundColor: isDragOver
                        ? "rgba(99,102,241,0.06)"
                        : "rgba(255,255,255,0.02)",
                    backdropFilter: 'blur(8px)',
                }}
                onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragOver(true);
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={handleDrop}
            >
                <ArrowUpFromLine
                    size={28}
                    style={{
                        color: isDragOver
                            ? "#818cf8"
                            : "rgba(255,255,255,0.3)",
                    }}
                />
                <div
                    className="text-sm font-medium"
                    style={{
                        color: isDragOver
                            ? "#a5b4fc"
                            : "rgba(255,255,255,0.5)",
                    }}
                >
                    Drop CSV, Parquet, or Excel files here
                </div>
                <div className="text-xs" style={{ color: "rgba(255,255,255,0.3)" }}>
                    or click to browse
                </div>
            </motion.div>

            {/* Search Bar */}
            <motion.div variants={fadeUp} className="flex items-center gap-3">
                <div className="flex-1 relative">
                    <Search
                        size={14}
                        className="absolute left-4 top-1/2 -translate-y-1/2"
                        style={{ color: "rgba(255,255,255,0.3)" }}
                    />
                    <input
                        value={search}
                        onChange={(e) => setSearch(e.target.value)}
                        placeholder="Search datasets…"
                        className="w-full text-sm pl-10 pr-4 py-2.5 rounded-full glass-input"
                        style={{
                            color: "var(--color-text-primary)",
                            outline: "none",
                        }}
                    />
                </div>
                <span className="text-xs" style={{ color: "rgba(255,255,255,0.3)" }}>
                    {filtered.length} datasets
                </span>
            </motion.div>

            {/* Dataset List */}
            <div className="flex flex-col gap-3">
                {filtered.map((ds: any) => (
                    <motion.div
                        key={ds.id}
                        variants={fadeUp}
                        className="rounded-2xl p-5 flex items-center gap-5"
                        style={{
                            background:
                                selected === ds.name
                                    ? "rgba(99,102,241,0.06)"
                                    : "rgba(255,255,255,0.03)",
                            backdropFilter: 'blur(12px)',
                            border:
                                selected === ds.name
                                    ? "1px solid rgba(99,102,241,0.3)"
                                    : "1px solid rgba(255,255,255,0.08)",
                            cursor: "pointer",
                            transition: "all 200ms ease-out",
                        }}
                        whileHover={{ y: -1, boxShadow: '0 0 20px rgba(99, 102, 241, 0.06)' }}
                        onClick={() => selectDataset(ds.name)}
                    >
                        <div
                            className="w-10 h-10 rounded-xl flex items-center justify-center"
                            style={{ background: "rgba(255,255,255,0.06)" }}
                        >
                            <FileText size={18} className="text-indigo-400" />
                        </div>
                        <div className="flex-1 min-w-0">
                            <div
                                className="text-sm font-semibold truncate text-white"
                            >
                                {ds.name}
                            </div>
                            <div
                                className="flex items-center gap-3 text-xs mt-1"
                                style={{ color: "rgba(255,255,255,0.35)" }}
                            >
                                <span>{ds.rows?.toLocaleString() ?? 0} rows</span>
                                <span>{ds.columns ?? 0} cols</span>
                                <span>{ds.size_mb ?? 0} MB</span>
                                <span>{ds.uploaded_at ?? "Just now"}</span>
                            </div>
                        </div>
                        <div className="flex items-center gap-4">
                            {/* Quality */}
                            <div className="text-center">
                                <div
                                    className="text-mono-data font-bold text-sm"
                                    style={{ color: qualityColor(ds.quality_score ?? 0) }}
                                >
                                    {ds.quality_score ?? 0}%
                                </div>
                                <div
                                    className="text-[9px]"
                                    style={{ color: "rgba(255,255,255,0.25)" }}
                                >
                                    Quality
                                </div>
                            </div>
                            {/* Missing */}
                            <div className="text-center">
                                <div
                                    className="text-mono-data text-sm"
                                    style={{
                                        color:
                                            (ds.missing_pct ?? 0) > 5
                                                ? "#fbbf24"
                                                : "rgba(255,255,255,0.5)",
                                    }}
                                >
                                    {ds.missing_pct ?? 0}%
                                </div>
                                <div
                                    className="text-[9px]"
                                    style={{ color: "rgba(255,255,255,0.25)" }}
                                >
                                    Missing
                                </div>
                            </div>
                            {/* Status */}
                            <span
                                className="px-2.5 py-0.5 rounded-full text-[10px] font-medium capitalize"
                                style={{
                                    backgroundColor:
                                        ds.status === "ready"
                                            ? "rgba(52,211,153,0.12)"
                                            : "rgba(56,189,248,0.12)",
                                    color:
                                        ds.status === "ready"
                                            ? "#6ee7b7"
                                            : "#7dd3fc",
                                }}
                            >
                                {ds.status ?? "unknown"}
                            </span>
                        </div>
                    </motion.div>
                ))}
            </div>
        </motion.div>
    );
}
