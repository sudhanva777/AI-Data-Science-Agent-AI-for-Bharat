import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { motion, AnimatePresence } from "framer-motion";
import { useUIStore } from "@/store/uiStore";
import { useMonitoringStore } from "@/stores/useMonitoringStore";
import { monitoringApi } from "@/api/monitoring.api";
import { uiFeedback } from "@/system/uiFeedback";
import StatCard from "@/components/ui/StatCard";
import {
    AreaChart,
    Area,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
} from "recharts";
import { Bell, X, RotateCcw, Activity, Loader2, Zap, ArrowUpRight } from "lucide-react";

// Helper for drift color mapping
const psiColor = (psi: number) =>
    psi > 0.2
        ? "#fb7185" // error
        : psi > 0.1
            ? "#fbbf24" // warning
            : "#34d399"; // success

// Helper for drift bar color
const driftBarColor = (status: string) =>
    status === "critical"
        ? "#f43f5e"
        : status === "warning"
            ? "#f59e0b"
            : "#10b981";

const sevColors: Record<string, { bg: string; text: string; icon: string; border: string }> = {
    high: {
        bg: "rgba(244, 63, 94, 0.1)",
        text: "#fb7185",
        border: "rgba(244, 63, 94, 0.2)",
        icon: "🔴",
    },
    medium: {
        bg: "rgba(245, 158, 11, 0.1)",
        text: "#fbbf24",
        border: "rgba(245, 158, 11, 0.2)",
        icon: "🟠",
    },
    low: {
        bg: "rgba(56, 189, 248, 0.1)",
        text: "#38bdf8",
        border: "rgba(56, 189, 248, 0.2)",
        icon: "🔵",
    },
};

const stagger = {
    hidden: { opacity: 0 },
    show: { opacity: 1, transition: { staggerChildren: 0.08 } },
};
const fadeUp = { hidden: { opacity: 0, y: 12 }, show: { opacity: 1, y: 0 } };

export default function Monitoring() {
    const setTitle = useUIStore((s) => s.setPageTitle);
    useEffect(() => {
        setTitle("Monitoring");
    }, [setTitle]);

    const {
        driftAlerts: alerts,
        setMonitoring,
        predictionRate,
        latency,
    } = useMonitoringStore();
    const [alertFilter, setAlertFilter] = useState<
        "all" | "high" | "medium" | "low"
    >("all");
    const [dashboardData, setDashboardData] = useState<any>(null);

    // Use React Query for fetching
    const { data: monitoringData, isLoading: loading, error } = useQuery({
        queryKey: ["monitoring"],
        queryFn: monitoringApi.get,
    });

    useEffect(() => {
        if (monitoringData) {
            setMonitoring({
                driftAlerts: monitoringData.driftAlerts,
                predictionRate: monitoringData.predictionRate,
                latency: monitoringData.latency,
                accuracy: monitoringData.accuracy,
                uptime: monitoringData.uptime,
            });
            setDashboardData(monitoringData);
        }
    }, [monitoringData, setMonitoring, setDashboardData]);

    useEffect(() => {
        if (error) {
            uiFeedback.toastError(
                "Failed to load monitoring data: " + (error as any).message
            );
        }
    }, [error]);

    const filteredAlerts =
        alertFilter === "all"
            ? alerts
            : alerts.filter((a: any) => a.severity === alertFilter);

    if (loading && !dashboardData) {
        return (
            <div className="flex items-center justify-center h-64">
                <Loader2 size={24} className="animate-spin text-violet-400" />
            </div>
        );
    }

    // Fallback if no data loaded yet
    const overview = dashboardData?.overview ?? {
        models_live: 0,
        drift_alerts: 0,
        predictions_per_hour: 0,
        avg_latency_ms: 0,
    };
    const driftReports = dashboardData?.drift_reports ?? [];
    const predictions = dashboardData?.predictions_history ?? [];

    return (
        <motion.div
            variants={stagger}
            initial="hidden"
            animate="show"
            className="flex flex-col gap-8"
        >
            {/* Stats Row */}
            <div className="grid grid-cols-4 gap-5">
                <StatCard
                    value={overview.models_live}
                    label="Models Live"
                    accentColor="#6366f1"
                    trendDirection="neutral"
                />
                <StatCard
                    value={overview.drift_alerts}
                    label="Drift Alerts"
                    accentColor="#f59e0b"
                    trendDirection={overview.drift_alerts > 0 ? "up" : "neutral"}
                    trend={overview.drift_alerts}
                />
                <StatCard
                    value={`${overview.predictions_per_hour.toLocaleString()}/hr`}
                    label="Predictions"
                    accentColor="#38bdf8"
                    trendDirection="up"
                    trend={8}
                />
                <StatCard
                    value={`${overview.avg_latency_ms}ms`}
                    label="Avg Latency"
                    accentColor="#10b981"
                    trendDirection="down"
                    trend={5}
                />
            </div>

            {/* Drift + Chart Row */}
            <div className="grid grid-cols-2 gap-6">
                {/* Drift Monitor */}
                <motion.div
                    variants={fadeUp}
                    className="rounded-2xl p-6 flex flex-col"
                    style={{
                        background: "rgba(255, 255, 255, 0.03)",
                        backdropFilter: "blur(12px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                        minHeight: 400
                    }}
                >
                    <h3 className="text-section-title mb-6 flex items-center gap-2 text-white">
                        <Activity size={18} className="text-indigo-400" />
                        Drift Monitor
                    </h3>
                    <div className="flex-1 overflow-y-auto pr-2 custom-scrollbar">
                        {driftReports.length === 0 ? (
                            <div className="text-sm text-center py-12 text-neutral-500">
                                No drift detected in active models.
                            </div>
                        ) : (
                            driftReports.map((report: any) => (
                                <div
                                    key={report.model_id}
                                    className="rounded-xl p-4 mb-4"
                                    style={{
                                        background: "rgba(255,255,255,0.02)",
                                        border: "1px solid rgba(255,255,255,0.05)",
                                    }}
                                >
                                    <div className="flex items-center justify-between mb-4">
                                        <div className="flex items-center gap-2">
                                            <span className="w-1.5 h-1.5 rounded-full bg-indigo-500"></span>
                                            <span className="text-sm font-medium text-white">
                                                {report.model_name}
                                            </span>
                                        </div>
                                        <span
                                            className="text-mono-data text-[10px] px-2 py-0.5 rounded font-bold"
                                            style={{
                                                color: psiColor(report.psi_score),
                                                backgroundColor: `${psiColor(report.psi_score)}15`,
                                                border: `1px solid ${psiColor(report.psi_score)}30`,
                                            }}
                                        >
                                            PSI: {report.psi_score.toFixed(2)}
                                        </span>
                                    </div>
                                    <div className="space-y-3">
                                        {report.feature_drifts.map((fd: any) => (
                                            <div
                                                key={fd.feature_name}
                                                className="flex items-center gap-3"
                                            >
                                                <span
                                                    className="text-xs w-28 truncate text-neutral-400"
                                                >
                                                    {fd.feature_name}
                                                </span>
                                                <div
                                                    className="flex-1 h-1.5 rounded-full overflow-hidden bg-white/5"
                                                >
                                                    <div
                                                        className="h-full rounded-full transition-all duration-500"
                                                        style={{
                                                            width: `${Math.min((fd.psi / 0.3) * 100, 100)}%`,
                                                            backgroundColor: driftBarColor(fd.status),
                                                            boxShadow: `0 0 8px ${driftBarColor(fd.status)}40`
                                                        }}
                                                    />
                                                </div>
                                                <span
                                                    className="text-mono-data text-[10px] w-8 text-right"
                                                    style={{ color: driftBarColor(fd.status) }}
                                                >
                                                    {fd.psi.toFixed(2)}
                                                </span>
                                            </div>
                                        ))}
                                    </div>
                                    {report.severity === "high" && (
                                        <button
                                            className="mt-4 w-full flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-medium transition-all hover:brightness-110"
                                            style={{
                                                backgroundColor: "rgba(244, 63, 94, 0.1)",
                                                color: "#fb7185",
                                                border: "1px solid rgba(244, 63, 94, 0.2)",
                                                cursor: "pointer",
                                            }}
                                        >
                                            <RotateCcw size={12} /> Auto-Retrain Model
                                        </button>
                                    )}
                                </div>
                            ))
                        )}
                    </div>
                </motion.div>

                {/* Prediction Chart */}
                <motion.div
                    variants={fadeUp}
                    className="rounded-2xl p-6"
                    style={{
                        background: "rgba(255, 255, 255, 0.03)",
                        backdropFilter: "blur(12px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                    }}
                >
                    <div className="flex items-center justify-between mb-8">
                        <h3 className="text-section-title text-white flex items-center gap-2">
                            <Zap size={18} className="text-amber-400" />
                            Prediction Volume
                        </h3>
                        <div className="text-xs text-neutral-500">Last 7 Days</div>
                    </div>
                    <ResponsiveContainer width="100%" height={300}>
                        <AreaChart data={predictions}>
                            <defs>
                                <linearGradient id="colorChurn" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#6366f1" stopOpacity={0.3} />
                                    <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                                </linearGradient>
                                <linearGradient id="colorRevenue" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.3} />
                                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <CartesianGrid
                                strokeDasharray="3 3"
                                stroke="rgba(255,255,255,0.05)"
                                vertical={false}
                            />
                            <XAxis
                                dataKey="day"
                                tick={{ fill: "rgba(255,255,255,0.4)", fontSize: 10 }}
                                axisLine={false}
                                tickLine={false}
                                dy={10}
                            />
                            <YAxis
                                tick={{ fill: "rgba(255,255,255,0.4)", fontSize: 10 }}
                                axisLine={false}
                                tickLine={false}
                                dx={-10}
                            />
                            <Tooltip
                                contentStyle={{
                                    backgroundColor: "rgba(17, 24, 39, 0.9)",
                                    backdropFilter: "blur(8px)",
                                    border: "1px solid rgba(255,255,255,0.1)",
                                    borderRadius: 12,
                                    fontSize: 12,
                                    color: "white"
                                }}
                                itemStyle={{ padding: 0 }}
                            />
                            <Area
                                type="monotone"
                                dataKey="churn"
                                stroke="#6366f1"
                                strokeWidth={2}
                                fillOpacity={1}
                                fill="url(#colorChurn)"
                            />
                            <Area
                                type="monotone"
                                dataKey="revenue"
                                stroke="#38bdf8"
                                strokeWidth={2}
                                fillOpacity={1}
                                fill="url(#colorRevenue)"
                            />
                        </AreaChart>
                    </ResponsiveContainer>
                </motion.div>
            </div>

            {/* Alert Feed */}
            <motion.div
                variants={fadeUp}
                className="rounded-2xl p-6"
                style={{
                    background: "rgba(255, 255, 255, 0.03)",
                    backdropFilter: "blur(12px)",
                    border: "1px solid rgba(255, 255, 255, 0.08)",
                }}
            >
                <div className="flex items-center justify-between mb-6">
                    <h3 className="text-section-title flex items-center gap-2 text-white">
                        <Bell size={18} className="text-rose-400" />
                        Alert Feed
                    </h3>
                    <div className="flex gap-1 p-1 rounded-lg bg-white/5">
                        {(["all", "high", "medium", "low"] as const).map((f) => (
                            <button
                                key={f}
                                onClick={() => setAlertFilter(f)}
                                className="rounded-md px-3 py-1.5 text-[10px] uppercase font-bold tracking-wider transition-all"
                                style={{
                                    backgroundColor:
                                        alertFilter === f ? "rgba(255,255,255,0.1)" : "transparent",
                                    border: "none",
                                    cursor: "pointer",
                                    color:
                                        alertFilter === f
                                            ? "white"
                                            : "rgba(255,255,255,0.4)",
                                }}
                            >
                                {f}
                            </button>
                        ))}
                    </div>
                </div>
                <div className="space-y-1">
                    <AnimatePresence>
                        {filteredAlerts.length === 0 ? (
                            <div className="text-sm py-8 text-center text-neutral-500">
                                No active alerts. System is healthy.
                            </div>
                        ) : (
                            filteredAlerts.map((alert: any) => {
                                const sc = sevColors[alert.severity] || sevColors["low"];
                                return (
                                    <motion.div
                                        key={alert.id}
                                        initial={{ opacity: 0, x: -10 }}
                                        animate={{ opacity: 1, x: 0 }}
                                        exit={{ opacity: 0, x: -10 }}
                                        className="flex items-center gap-4 p-4 rounded-xl group hover:bg-white/[0.02] transition-colors"
                                        style={{ borderBottom: "1px solid rgba(255,255,255,0.03)" }}
                                    >
                                        <div
                                            className="w-8 h-8 rounded-full flex items-center justify-center shrink-0"
                                            style={{ backgroundColor: sc.bg, border: `1px solid ${sc.border}` }}
                                        >
                                            <span className="text-xs filter grayscale-[0.2]">{sc.icon}</span>
                                        </div>
                                        <div className="flex-1">
                                            <div className="flex items-center justify-between mb-1">
                                                <span className="text-sm font-medium text-white">
                                                    {alert.title || "System Alert"}
                                                </span>
                                                <span className="text-[10px] text-neutral-500">
                                                    {alert.created_at}
                                                </span>
                                            </div>
                                            <div className="text-xs text-neutral-400">
                                                {alert.message}
                                            </div>
                                        </div>
                                        <button className="opacity-0 group-hover:opacity-100 p-2 rounded-full hover:bg-white/10 transition-all text-neutral-400 hover:text-white">
                                            <ArrowUpRight size={14} />
                                        </button>
                                    </motion.div>
                                );
                            })
                        )}
                    </AnimatePresence>
                </div>
            </motion.div>
        </motion.div>
    );
}
