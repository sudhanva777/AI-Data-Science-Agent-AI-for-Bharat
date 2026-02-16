import { motion } from 'framer-motion';
import { BarChart3 } from 'lucide-react';
import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    Tooltip,
    ResponsiveContainer,
    PieChart,
    Pie,
    Cell,
    RadarChart,
    PolarGrid,
    PolarAngleAxis,
    Radar,
} from 'recharts';

const COLORS = ['#6366f1', '#8b5cf6', '#a78bfa', '#c4b5fd', '#818cf8', '#6d28d9'];

const CustomTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    return (
        <div className="glass rounded-lg px-3 py-2 text-xs">
            <p className="text-text-secondary">{label}</p>
            <p className="text-accent-light font-semibold">{payload[0].value}</p>
        </div>
    );
};

function FeatureImportance({ data }) {
    if (!data || data.length === 0) {
        return <p className="text-xs text-text-muted text-center py-8">Run pipeline to see feature importance</p>;
    }

    // Normalize: backend sends {feature, value} — chart needs {name, value}
    const chartData = data.map((d) => ({
        name: d.feature || d.name,
        value: d.value ?? d.importance ?? 0,
    }));

    return (
        <ResponsiveContainer width="100%" height={200}>
            <BarChart data={chartData} layout="vertical" margin={{ left: 20 }}>
                <XAxis type="number" hide />
                <YAxis type="category" dataKey="name" tick={{ fill: '#8b8b9e', fontSize: 11 }} width={60} />
                <Tooltip content={<CustomTooltip />} />
                <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                    {chartData.map((_, i) => (
                        <Cell key={i} fill={COLORS[i % COLORS.length]} opacity={0.8} />
                    ))}
                </Bar>
            </BarChart>
        </ResponsiveContainer>
    );
}

function ModelPerformance({ data }) {
    if (!data || data.length === 0) {
        return <p className="text-xs text-text-muted text-center py-8">Run pipeline to see model scores</p>;
    }

    // Normalize: backend sends {model, score} — chart needs {name, score}
    const chartData = data.map((d) => ({
        name: d.model || d.name,
        score: d.score ?? d.value ?? 0,
    }));

    return (
        <ResponsiveContainer width="100%" height={200}>
            <BarChart data={chartData}>
                <XAxis dataKey="name" tick={{ fill: '#8b8b9e', fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: '#55556a', fontSize: 10 }} />
                <Tooltip content={<CustomTooltip />} />
                <Bar dataKey="score" radius={[6, 6, 0, 0]}>
                    {chartData.map((_, i) => (
                        <Cell key={i} fill={COLORS[i % COLORS.length]} opacity={0.85} />
                    ))}
                </Bar>
            </BarChart>
        </ResponsiveContainer>
    );
}

function TargetDistribution({ data }) {
    if (!data || data.length === 0) {
        return <p className="text-xs text-text-muted text-center py-8">Run pipeline to see target distribution</p>;
    }

    return (
        <ResponsiveContainer width="100%" height={200}>
            <PieChart>
                <Pie
                    data={data}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={80}
                    strokeWidth={0}
                >
                    {data.map((_, i) => (
                        <Cell key={i} fill={COLORS[i % COLORS.length]} />
                    ))}
                </Pie>
                <Tooltip content={<CustomTooltip />} />
            </PieChart>
        </ResponsiveContainer>
    );
}

function MetricRadar({ data }) {
    if (!data || data.length === 0) {
        return <p className="text-xs text-text-muted text-center py-8">Run pipeline to see metrics</p>;
    }

    return (
        <ResponsiveContainer width="100%" height={200}>
            <RadarChart data={data}>
                <PolarGrid stroke="#232330" />
                <PolarAngleAxis dataKey="metric" tick={{ fill: '#8b8b9e', fontSize: 10 }} />
                <Radar dataKey="value" stroke="#6366f1" fill="#6366f1" fillOpacity={0.15} />
            </RadarChart>
        </ResponsiveContainer>
    );
}

/**
 * Derive chart data from the raw pipeline result.
 * The backend returns a nested structure — we normalize it here
 * so each sub-chart gets a clean array.
 */
function deriveChartData(result) {
    if (!result) return {};

    // ── Feature Importance ──
    const featureImportance =
        result.feature_importance ||
        result.result?.feature_importance ||
        result.result?.result?.feature_importance ||
        [];

    // ── Model Scores ──
    const modelScores =
        result.model_scores ||
        result.result?.model_scores ||
        result.result?.result?.model_scores ||
        [];

    // ── Target Distribution ──
    const targetDistribution =
        result.target_distribution ||
        result.result?.target_distribution ||
        result.result?.result?.target_distribution ||
        [];

    // ── Metric Radar — build from metrics dict ──
    const metricsObj =
        result.metrics ||
        result.result?.metrics ||
        result.result?.result?.metrics ||
        {};
    const metricRadar = Object.entries(metricsObj).map(([key, val]) => ({
        metric: key.charAt(0).toUpperCase() + key.slice(1),
        value: Math.round((val ?? 0) * 100),
    }));

    return { featureImportance, modelScores, targetDistribution, metricRadar };
}

const charts = [
    { title: 'Feature Importance', key: 'featureImportance', Component: FeatureImportance },
    { title: 'Model Performance', key: 'modelScores', Component: ModelPerformance },
    { title: 'Target Distribution', key: 'targetDistribution', Component: TargetDistribution },
    { title: 'Metric Radar', key: 'metricRadar', Component: MetricRadar },
];

export default function GraphGrid({ result }) {
    const derived = deriveChartData(result);

    return (
        <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.5, delay: 0.3 }}
        >
            <div className="flex items-center gap-3 mb-5">
                <div className="w-8 h-8 rounded-lg bg-purple-500/10 flex items-center justify-center">
                    <BarChart3 className="w-4 h-4 text-purple-400" />
                </div>
                <h2 className="text-lg font-semibold">Visualizations</h2>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {charts.map(({ title, key, Component }, i) => (
                    <motion.div
                        key={title}
                        initial={{ opacity: 0, y: 20 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ delay: 0.4 + i * 0.1 }}
                        whileHover={{ scale: 1.01, transition: { duration: 0.2 } }}
                        className="glass rounded-2xl p-5 glass-hover transition-all duration-300 cursor-default"
                    >
                        <h3 className="text-sm font-medium text-text-secondary mb-4">{title}</h3>
                        <Component data={derived[key]} />
                    </motion.div>
                ))}
            </div>
        </motion.div>
    );
}
