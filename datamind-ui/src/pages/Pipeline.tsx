import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
    Search,
    FileSearch,
    Sparkles,
    BarChart3,
    Cpu,
    Activity,
    CheckCircle2,
    XCircle,
    Clock,
    Loader2,
    Pause,
    X,
    Play,
} from "lucide-react";
import { usePipelineStore } from "@/stores/usePipelineStore";
import { useDatasetStore } from "@/stores/useDatasetStore";
import { actions } from "@/system/actions";
import { LoadingButton } from "@/components/ui/LoadingButton";

type StageStatus = "pending" | "running" | "done" | "failed" | "skipped";

interface Stage {
    name: string;
    label: string;
    icon: React.ReactNode;
}

const STAGES: Stage[] = [
    { name: "profiler", label: "Profiler", icon: <Search size={20} /> },
    { name: "quality", label: "Quality", icon: <FileSearch size={20} /> },
    { name: "cleaner", label: "Cleaner", icon: <Sparkles size={20} /> },
    { name: "eda", label: "EDA", icon: <BarChart3 size={20} /> },
    { name: "automl", label: "AutoML", icon: <Cpu size={20} /> },
    { name: "monitoring", label: "Monitor", icon: <Activity size={20} /> },
];

const statusConfig: Record<
    StageStatus,
    { border: string; text: string; bg: string }
> = {
    done: {
        border: "#10b981",
        text: "#34d399",
        bg: "rgba(16,185,129,0.1)",
    },
    running: {
        border: "#818cf8",
        text: "#a5b4fc",
        bg: "rgba(99,102,241,0.1)",
    },
    pending: {
        border: "rgba(255,255,255,0.1)",
        text: "rgba(255,255,255,0.4)",
        bg: "rgba(255,255,255,0.02)",
    },
    failed: {
        border: "#f43f5e",
        text: "#fb7185",
        bg: "rgba(244,63,94,0.1)",
    },
    skipped: {
        border: "#f59e0b",
        text: "#fbbf24",
        bg: "rgba(245,158,11,0.1)",
    },
};

function PipelineNode({
    stage,
    currentStage,
    pipelineStatus,
}: {
    stage: Stage;
    currentStage: string;
    pipelineStatus: string;
}) {
    let status: StageStatus = "pending";
    const stageIndex = STAGES.findIndex((s) => s.name === stage.name);
    const currentIndex = STAGES.findIndex((s) => s.name === currentStage);

    if (pipelineStatus === "complete") status = "done";
    else if (stage.name === currentStage && pipelineStatus === "running")
        status = "running";
    else if (stage.name === currentStage && pipelineStatus === "failed")
        status = "failed";
    else if (currentIndex > stageIndex) status = "done";
    else status = "pending";

    const cfg = statusConfig[status];

    return (
        <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            className="flex flex-col items-center gap-2"
            style={{ width: 120 }}
        >
            <div
                className="w-16 h-16 rounded-2xl flex items-center justify-center relative"
                style={{
                    border: `2px solid ${cfg.border}`,
                    backgroundColor: cfg.bg,
                    color: cfg.text,
                    opacity: status === "pending" ? 0.5 : 1,
                    transition: "all 300ms cubic-bezier(0.4, 0, 0.2, 1)",
                    boxShadow: status === "running" ? "0 0 20px rgba(99,102,241,0.2)" : "none",
                }}
            >
                {status === "running" && (
                    <div className="absolute inset-0 rounded-2xl animate-pulse-ring" />
                )}
                {status === "done" ? (
                    <CheckCircle2 size={24} />
                ) : status === "failed" ? (
                    <XCircle size={24} />
                ) : status === "running" ? (
                    <Loader2 size={24} className="animate-spin" />
                ) : (
                    stage.icon
                )}
            </div>
            <div
                className="text-xs font-medium text-center uppercase tracking-wider"
                style={{ color: cfg.text, textShadow: status === 'running' ? "0 0 10px rgba(129,140,248,0.5)" : "none" }}
            >
                {stage.label}
            </div>
        </motion.div>
    );
}

function Arrow({ active }: { active: boolean }) {
    const color = active ? "#34d399" : "rgba(255,255,255,0.1)";
    return (
        <div className="flex items-center" style={{ marginTop: -24 }}>
            <svg width="40" height="12" viewBox="0 0 40 12">
                <line x1="0" y1="6" x2="30" y2="6" stroke={color} strokeWidth="2" strokeDasharray={active ? "0" : "4 4"} />
                <polygon points="30,2 40,6 30,10" fill={color} />
            </svg>
        </div>
    );
}

const logColors: Record<string, string> = {
    info: "#38bdf8",
    ok: "#34d399",
    warn: "#fbbf24",
    error: "#f87171",
};

export default function Pipeline() {
    const { pipelineId } = useParams();
    const { selected: selectedDataset } = useDatasetStore();
    const { stage, progress, logs, status, qualityScore } = usePipelineStore();
    const [loading, setLoading] = useState(false);

    const handleRun = async () => {
        if (!selectedDataset) return;
        setLoading(true);
        await actions.runPipeline(selectedDataset);
        setLoading(false);
    };

    return (
        <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="flex flex-col gap-8"
        >
            {/* Header */}
            <div
                className="rounded-2xl p-6"
                style={{
                    background: "rgba(255, 255, 255, 0.03)",
                    backdropFilter: "blur(12px)",
                    border: "1px solid rgba(255, 255, 255, 0.08)",
                }}
            >
                <div className="flex items-center justify-between mb-4">
                    <div>
                        <h2 className="text-page-title text-white">
                            Pipeline #{pipelineId || "new"}
                        </h2>
                        <div className="flex items-center gap-3 mt-1.5">
                            <span
                                className="text-mono-data px-2.5 py-1 rounded-lg"
                                style={{
                                    background: "rgba(255,255,255,0.06)",
                                    color: "rgba(255,255,255,0.6)",
                                    fontSize: 11,
                                }}
                            >
                                {selectedDataset || "No dataset selected"}
                            </span>
                            {status === "running" && (
                                <span
                                    className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium"
                                    style={{
                                        backgroundColor: "rgba(99,102,241,0.12)",
                                        color: "#a5b4fc",
                                    }}
                                >
                                    <span
                                        className="w-1.5 h-1.5 rounded-full animate-pulse-ring"
                                        style={{ backgroundColor: "#818cf8" }}
                                    />{" "}
                                    running
                                </span>
                            )}
                            <span
                                className="flex items-center gap-1.5 text-xs"
                                style={{ color: "rgba(255,255,255,0.4)" }}
                            >
                                <Clock size={12} /> {new Date().toLocaleTimeString()}
                            </span>
                        </div>
                    </div>
                    <div className="flex gap-3">
                        {!selectedDataset ? (
                            <span className="text-xs text-neutral-500 self-center font-medium">
                                Select dataset to run
                            </span>
                        ) : status === "idle" || status === "complete" ? (
                            <LoadingButton
                                loading={loading}
                                onClick={handleRun}
                                className="gap-2 shadow-[0_0_20px_rgba(99,102,241,0.3)]"
                            >
                                <Play size={14} fill="currentColor" /> Run Pipeline
                            </LoadingButton>
                        ) : (
                            <>
                                <button
                                    className="flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-medium"
                                    style={{
                                        border: "1px solid rgba(255,255,255,0.1)",
                                        background: "rgba(255,255,255,0.05)",
                                        color: "rgba(255,255,255,0.7)",
                                        cursor: "pointer",
                                        transition: "all 200ms",
                                    }}
                                >
                                    <Pause size={14} /> Pause
                                </button>
                                <button
                                    className="flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-medium hover:bg-rose-500/10 transition-colors"
                                    style={{
                                        border: "1px solid rgba(244,63,94,0.3)",
                                        background: "transparent",
                                        color: "#fb7185",
                                        cursor: "pointer",
                                    }}
                                >
                                    <X size={14} /> Cancel
                                </button>
                            </>
                        )}
                    </div>
                </div>
                {/* Progress bar */}
                <div
                    className="h-2 rounded-full overflow-hidden"
                    style={{ backgroundColor: "rgba(255,255,255,0.05)" }}
                >
                    <motion.div
                        className="h-full rounded-full"
                        style={{
                            background: "linear-gradient(90deg, #6366f1, #8b5cf6)",
                            boxShadow: "0 0 10px rgba(99,102,241,0.5)",
                        }}
                        initial={{ width: 0 }}
                        animate={{ width: `${progress}%` }}
                        transition={{ duration: 0.5, ease: "easeOut" }}
                    />
                </div>
            </div>

            {/* Pipeline Canvas */}
            <div
                className="rounded-2xl p-8 overflow-x-auto"
                style={{
                    background: "rgba(255, 255, 255, 0.03)",
                    backdropFilter: "blur(12px)",
                    border: "1px solid rgba(255, 255, 255, 0.08)",
                    minHeight: 280,
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'center'
                }}
            >
                <h3 className="text-section-title mb-8 text-white absolute top-6 left-8">
                    Pipeline DAG
                </h3>
                <div className="flex items-center gap-2 justify-center py-4 min-w-[800px]">
                    {STAGES.map((s, i) => {
                        const isDone =
                            status === "complete" ||
                            STAGES.findIndex((st) => st.name === stage) > i;
                        return (
                            <div key={s.name} className="flex items-center">
                                <PipelineNode
                                    stage={s}
                                    currentStage={stage}
                                    pipelineStatus={status}
                                />
                                {i < STAGES.length - 1 && <Arrow active={isDone} />}
                            </div>
                        );
                    })}
                </div>
            </div>

            {/* Logs + Preview */}
            <div className="grid grid-cols-2 gap-6">
                {/* Live Logs */}
                <div
                    className="rounded-2xl overflow-hidden flex flex-col"
                    style={{
                        background: "rgba(13, 13, 20, 0.8)",
                        backdropFilter: "blur(12px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                        height: 400,
                    }}
                >
                    <div
                        className="flex items-center justify-between px-5 py-4"
                        style={{ borderBottom: "1px solid rgba(255,255,255,0.06)" }}
                    >
                        <h3 className="text-section-title flex items-center gap-2 text-white">
                            Live Logs
                        </h3>
                        {status === "running" && (
                            <span
                                className="flex items-center gap-1.5 text-xs font-medium text-emerald-400"
                            >
                                <span
                                    className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"
                                />{" "}
                                LIVE
                            </span>
                        )}
                    </div>
                    <div
                        className="p-5 font-mono text-xs overflow-y-auto flex-1"
                        style={{ scrollbarWidth: 'thin' }}
                    >
                        <AnimatePresence>
                            {logs.map((log: any, i: number) => (
                                <motion.div
                                    key={i}
                                    initial={{ opacity: 0, x: -10 }}
                                    animate={{ opacity: 1, x: 0 }}
                                    className="flex gap-4 py-1.5 border-b border-white/[0.02]"
                                >
                                    <span style={{ color: "rgba(255,255,255,0.3)" }}>
                                        {new Date().toLocaleTimeString()}
                                    </span>
                                    <span
                                        className="px-1.5 py-0.5 rounded text-[10px] font-bold tracking-wide"
                                        style={{
                                            backgroundColor: `${logColors[log.level || "info"]}15`,
                                            color: logColors[log.level || "info"],
                                        }}
                                    >
                                        {(log.level || "INFO").toUpperCase()}
                                    </span>
                                    <span style={{ color: "rgba(255,255,255,0.7)" }}>
                                        {typeof log === "string" ? log : log.message}
                                    </span>
                                </motion.div>
                            ))}
                            {logs.length === 0 && (
                                <div className="text-neutral-600 italic mt-10 text-center">
                                    Waiting for pipeline logs...
                                </div>
                            )}
                        </AnimatePresence>
                    </div>
                </div>

                {/* Stage Preview / Stats */}
                <div
                    className="rounded-2xl p-6"
                    style={{
                        background: "rgba(255, 255, 255, 0.03)",
                        backdropFilter: "blur(12px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                        height: 400,
                    }}
                >
                    <h3 className="text-section-title mb-6 text-white">
                        Pipeline Metrics
                    </h3>
                    <div className="space-y-4">
                        {[
                            {
                                label: "Status",
                                value: status.toUpperCase(),
                                color: status === "running" ? "#818cf8" : "white",
                            },
                            {
                                label: "Quality Score",
                                value: qualityScore ? `${qualityScore}%` : "—",
                                color: qualityScore && qualityScore > 80 ? "#34d399" : "white"
                            },
                            { label: "Progress", value: `${Math.round(progress)}%`, color: "white" },
                        ].map(({ label, value, color }) => (
                            <div
                                key={label}
                                className="flex justify-between items-center py-4"
                                style={{
                                    borderBottom: "1px solid rgba(255,255,255,0.06)",
                                }}
                            >
                                <span
                                    className="text-sm font-medium"
                                    style={{ color: "rgba(255,255,255,0.5)" }}
                                >
                                    {label}
                                </span>
                                <span
                                    className="text-mono-data font-bold text-lg"
                                    style={{ color: color || "white" }}
                                >
                                    {value}
                                </span>
                            </div>
                        ))}
                    </div>
                    {/* Placeholder chart or visual */}
                    <div className="mt-8 h-32 rounded-xl flex items-center justify-center relative overflow-hidden" style={{ background: 'rgba(255,255,255,0.02)', border: '1px dashed rgba(255,255,255,0.1)' }}>
                        <div className="absolute inset-0 opacity-20 bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] from-indigo-900 via-gray-900 to-black"></div>
                        <span className="text-xs text-neutral-500 relative z-10">Real-time metric visualization area</span>
                    </div>
                </div>
            </div>
        </motion.div>
    );
}
