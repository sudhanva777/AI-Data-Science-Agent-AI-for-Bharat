import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { motion, AnimatePresence } from "framer-motion";
import { useUIStore } from "@/store/uiStore";
import { useModelStore } from "@/stores/useModelStore";
import { modelsApi } from "@/api/models.api";
import { uiFeedback } from "@/system/uiFeedback";
import { AlertTriangle, Plus, X, Loader2, Play, Box } from "lucide-react";

type ModelStatus = "trained" | "deployed" | "drift" | "archived";

const statusConfig: Record<
    string,
    { bg: string; text: string; border: string }
> = {
    deployed: {
        bg: "rgba(16, 185, 129, 0.12)",
        text: "#34d399",
        border: "rgba(16, 185, 129, 0.3)",
    },
    drift: {
        bg: "rgba(249, 115, 22, 0.12)",
        text: "#fbbf24",
        border: "rgba(249, 115, 22, 0.3)",
    },
    trained: {
        bg: "rgba(56, 189, 248, 0.12)",
        text: "#38bdf8",
        border: "rgba(56, 189, 248, 0.3)",
    },
    archived: {
        bg: "rgba(255, 255, 255, 0.06)",
        text: "rgba(255, 255, 255, 0.4)",
        border: "rgba(255, 255, 255, 0.1)",
    },
};

const stagger = {
    hidden: { opacity: 0 },
    show: { opacity: 1, transition: { staggerChildren: 0.08 } },
};
const fadeUp = { hidden: { opacity: 0, y: 12 }, show: { opacity: 1, y: 0 } };

export default function Models() {
    const setTitle = useUIStore((s) => s.setPageTitle);
    useEffect(() => {
        setTitle("Models");
    }, [setTitle]);

    const { models, setModels } = useModelStore();
    const [filter, setFilter] = useState<ModelStatus | "all">("all");
    const [detailModel, setDetailModel] = useState<any>(null);

    const { data: fetchedModels, isLoading: loading, error } = useQuery({
        queryKey: ["models"],
        queryFn: modelsApi.list,
    });

    useEffect(() => {
        if (fetchedModels) setModels(fetchedModels);
    }, [fetchedModels, setModels]);

    useEffect(() => {
        if (error) {
            uiFeedback.toastError("Failed to load models: " + (error as any).message);
        }
    }, [error]);

    const filtered =
        filter === "all" ? models : models.filter((m: any) => m.status === filter);

    const filters: { label: string; value: ModelStatus | "all" }[] = [
        { label: "All", value: "all" },
        { label: "Deployed", value: "deployed" },
        { label: "Drift Alert", value: "drift" },
        { label: "Archived", value: "archived" },
    ];

    if (loading && models.length === 0) {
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
            {/* Filter Bar */}
            <motion.div
                variants={fadeUp}
                className="flex items-center justify-between"
            >
                <div className="flex gap-2">
                    {filters.map(({ label, value }) => (
                        <button
                            key={value}
                            onClick={() => setFilter(value)}
                            className="rounded-full px-4 py-2 text-xs font-medium"
                            style={{
                                backgroundColor:
                                    filter === value ? "rgba(99,102,241,0.15)" : "transparent",
                                border:
                                    filter === value
                                        ? "1px solid rgba(99,102,241,0.4)"
                                        : "1px solid rgba(255,255,255,0.08)",
                                color:
                                    filter === value
                                        ? "#818cf8"
                                        : "rgba(255,255,255,0.5)",
                                cursor: "pointer",
                                transition: "all 200ms ease-out",
                                boxShadow: filter === value ? "0 0 15px rgba(99,102,241,0.1)" : "none",
                            }}
                        >
                            {label}
                        </button>
                    ))}
                </div>
            </motion.div>

            {/* Model Grid */}
            <div className="grid grid-cols-3 gap-5">
                {filtered.map((model: any) => {
                    const sc =
                        statusConfig[model.status] || statusConfig["trained"];
                    return (
                        <motion.div
                            key={model.id}
                            variants={fadeUp}
                            whileHover={{ y: -4, boxShadow: "0 0 25px rgba(99,102,241,0.1)" }}
                            className="rounded-2xl p-6 relative overflow-hidden group"
                            style={{
                                background: "rgba(255, 255, 255, 0.03)",
                                backdropFilter: "blur(12px)",
                                border:
                                    model.status === "drift"
                                        ? `1px solid ${sc.border}`
                                        : "1px solid rgba(255, 255, 255, 0.08)",
                                cursor: "pointer",
                                transition: "all 300ms ease-out",
                            }}
                            onClick={() => setDetailModel(model)}
                        >
                            {/* Decorative gradient blob */}
                            <div className="absolute -right-10 -top-10 w-32 h-32 bg-indigo-500/10 blur-[40px] rounded-full pointer-events-none group-hover:bg-indigo-500/20 transition-all duration-500" />

                            {/* Header */}
                            <div className="flex items-start justify-between mb-4 relative z-10">
                                <div>
                                    <div className="flex items-center gap-2 mb-1">
                                        <Box size={14} className="text-indigo-400" />
                                        <div
                                            className="font-display font-bold text-sm text-white tracking-wide"
                                        >
                                            {model.name}
                                        </div>
                                    </div>
                                    <span
                                        className="text-[10px] px-2 py-0.5 rounded-full mt-1 inline-block border border-white/5"
                                        style={{
                                            backgroundColor: "rgba(255,255,255,0.03)",
                                            color: "rgba(255,255,255,0.5)",
                                        }}
                                    >
                                        {model.algorithm}
                                    </span>
                                </div>
                                <span
                                    className="px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider"
                                    style={{ backgroundColor: sc.bg, color: sc.text, border: `1px solid ${sc.border}` }}
                                >
                                    {model.status}
                                </span>
                            </div>

                            {model.status === "drift" && (
                                <div
                                    className="flex items-center gap-2 text-xs mb-4 px-3 py-2 rounded-xl"
                                    style={{
                                        backgroundColor: "rgba(251,146,60,0.1)",
                                        border: "1px solid rgba(251,146,60,0.2)",
                                        color: "#fbbf24",
                                    }}
                                >
                                    <AlertTriangle size={14} /> Retrain Recommended
                                </div>
                            )}

                            {/* Metrics */}
                            <div className="grid grid-cols-2 gap-2 mb-4 relative z-10">
                                {model.f1 !== undefined && (
                                    <div
                                        className="rounded-xl p-3"
                                        style={{ background: "rgba(255,255,255,0.04)" }}
                                    >
                                        <div
                                            className="text-label mb-0.5"
                                            style={{ color: "rgba(255,255,255,0.3)", fontSize: 9 }}
                                        >
                                            F1 Score
                                        </div>
                                        <div
                                            className="text-mono-data font-bold text-lg text-white"
                                        >
                                            {model.f1?.toFixed(2)}
                                        </div>
                                    </div>
                                )}
                                {model.accuracy !== undefined && (
                                    <div
                                        className="rounded-xl p-3"
                                        style={{ background: "rgba(255,255,255,0.04)" }}
                                    >
                                        <div
                                            className="text-label mb-0.5"
                                            style={{ color: "rgba(255,255,255,0.3)", fontSize: 9 }}
                                        >
                                            Accuracy
                                        </div>
                                        <div
                                            className="text-mono-data font-medium text-white"
                                        >
                                            {model.accuracy?.toFixed(2)}
                                        </div>
                                    </div>
                                )}
                            </div>

                            {/* Footer */}
                            <div
                                className="flex items-center justify-between text-[11px] pt-3 border-t border-white/5"
                                style={{ color: "rgba(255,255,255,0.4)" }}
                            >
                                <span>{model.dataset_name}</span>
                                <span>{model.trained_at}</span>
                            </div>
                        </motion.div>
                    );
                })}

                {/* + Train New Model */}
                <motion.div
                    variants={fadeUp}
                    className="rounded-2xl flex flex-col items-center justify-center gap-3 py-12 cursor-pointer group"
                    style={{
                        border: "2px dashed rgba(255,255,255,0.1)",
                        background: "rgba(255,255,255,0.01)",
                        color: "rgba(255,255,255,0.4)",
                        transition: "all 200ms",
                    }}
                    onMouseEnter={(e) => {
                        e.currentTarget.style.borderColor = "#818cf8";
                        e.currentTarget.style.backgroundColor = "rgba(99,102,241,0.05)";
                        e.currentTarget.style.color = "#818cf8";
                    }}
                    onMouseLeave={(e) => {
                        e.currentTarget.style.borderColor = "rgba(255,255,255,0.1)";
                        e.currentTarget.style.backgroundColor = "rgba(255,255,255,0.01)";
                        e.currentTarget.style.color = "rgba(255,255,255,0.4)";
                    }}
                >
                    <div className="w-12 h-12 rounded-full flex items-center justify-center bg-white/5 group-hover:bg-indigo-500/20 transition-colors">
                        <Plus size={24} />
                    </div>
                    <span className="text-sm font-medium">Train New Model</span>
                </motion.div>
            </div>

            {/* Detail Sheet Overlay */}
            <AnimatePresence>
                {detailModel && (
                    <div
                        className="fixed inset-0 z-50 flex justify-end"
                        onClick={() => setDetailModel(null)}
                    >
                        <motion.div
                            initial={{ opacity: 0 }}
                            animate={{ opacity: 1 }}
                            exit={{ opacity: 0 }}
                            className="absolute inset-0 bg-black/60 backdrop-blur-sm"
                        />
                        <motion.div
                            initial={{ x: "100%" }}
                            animate={{ x: 0 }}
                            exit={{ x: "100%" }}
                            transition={{ type: "spring", stiffness: 300, damping: 30 }}
                            className="relative h-full overflow-y-auto shadow-2xl"
                            style={{
                                width: 500,
                                background: "rgba(17, 24, 39, 0.95)",
                                backdropFilter: "blur(20px)",
                                borderLeft: "1px solid rgba(255, 255, 255, 0.1)",
                            }}
                            onClick={(e) => e.stopPropagation()}
                        >
                            <div className="p-8">
                                <div className="flex items-center justify-between mb-8">
                                    <h2 className="text-2xl font-display font-bold text-white">
                                        {detailModel.name}
                                    </h2>
                                    <button
                                        onClick={() => setDetailModel(null)}
                                        className="p-2 rounded-full hover:bg-white/10 transition-colors text-neutral-400 hover:text-white"
                                    >
                                        <X size={20} />
                                    </button>
                                </div>
                                <div className="space-y-6">
                                    <div className="rounded-2xl p-6 bg-white/[0.03] border border-white/5">
                                        <h3 className="text-section-title text-white mb-4">Model Details</h3>
                                        <div className="flex flex-col gap-4">
                                            {Object.entries(detailModel)
                                                .filter(([k]) => !["id"].includes(k))
                                                .map(([key, val]) => (
                                                    <div
                                                        key={key}
                                                        className="flex justify-between py-2 border-b border-white/5 last:border-0"
                                                    >
                                                        <span
                                                            className="text-sm capitalize font-medium"
                                                            style={{ color: "rgba(255,255,255,0.5)" }}
                                                        >
                                                            {key.replace("_", " ")}
                                                        </span>
                                                        <span
                                                            className="text-mono-data text-white"
                                                        >
                                                            {typeof val === "object"
                                                                ? JSON.stringify(val)
                                                                : String(val)}
                                                        </span>
                                                    </div>
                                                ))}
                                        </div>
                                    </div>
                                    <button className="w-full py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition-colors flex items-center justify-center gap-2">
                                        <Play size={16} /> Test Model
                                    </button>
                                </div>
                            </div>
                        </motion.div>
                    </div>
                )}
            </AnimatePresence>
        </motion.div>
    );
}
