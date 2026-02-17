import { useEffect, useState, useRef, useCallback } from "react";
import { useQuery } from "@tanstack/react-query";
import { motion, AnimatePresence } from "framer-motion";
import { useUIStore } from "@/store/uiStore";
import { useDatasetStore } from "@/stores/useDatasetStore";
import { actions } from "@/system/actions";
import { datasetsApi } from "@/api/datasets.api";
import InsightCard from "@/components/ui/InsightCard";
import {
    Play,
    MessageSquare,
    Download,
    Sparkles,
    ChevronDown,
    ChevronRight,
    Clock,
    Table,
    Hash,
    Type,
    Calendar,
    ToggleLeft,
    Loader2,
    AlertTriangle,
    CheckCircle2,
} from "lucide-react";

const typeIcons: Record<string, React.ReactNode> = {
    integer: <Hash size={12} />,
    float: <Hash size={12} />,
    varchar: <Type size={12} />,
    date: <Calendar size={12} />,
    boolean: <ToggleLeft size={12} />,
    text: <Type size={12} />,
};

const typeColors: Record<string, string> = {
    integer: "var(--color-accent-sky)",
    float: "var(--color-accent)",
    varchar: "var(--color-success)",
    date: "var(--color-warning)",
    boolean: "var(--color-error)",
    text: "var(--color-success)",
};

export default function SQL() {
    const setTitle = useUIStore((s) => s.setPageTitle);
    useEffect(() => {
        setTitle("SQL Analyst");
    }, [setTitle]);

    const { datasets, selected, selectDataset } = useDatasetStore();

    // Ensure we have a selected dataset if available
    useEffect(() => {
        if (!selected && datasets.length > 0) {
            selectDataset(datasets[0].name); // Default select
        }
    }, [datasets, selected, selectDataset]);

    // Fetch Schema for selected dataset
    const { data: schema = [], isLoading: schemaLoading } = useQuery({
        queryKey: ["schema", selected],
        queryFn: () => datasetsApi.schema(selected!),
        enabled: !!selected,
    });

    const [sqlQuery, setSqlQuery] = useState(
        "SELECT * FROM sales_data LIMIT 10;"
    );
    const [nlPrompt, setNlPrompt] = useState("");
    const [results, setResults] = useState<any>(null);
    const [isRunning, setIsRunning] = useState(false);
    const [isGenerating, setIsGenerating] = useState(false);
    const [error, setError] = useState("");
    const [aiGenerated, setAiGenerated] = useState(false);
    const [expandedCol, setExpandedCol] = useState<string | null>(null);
    const [showInsight, setShowInsight] = useState(true);
    const [showDatasetDropdown, setShowDatasetDropdown] = useState(false);
    const editorRef = useRef<HTMLTextAreaElement>(null);

    const runQuery = async () => {
        if (!sqlQuery.trim() || isRunning || !selected) return;
        setIsRunning(true);
        setError("");
        setResults(null);
        try {
            const res = await actions.executeSQL(sqlQuery, selected);
            setResults(res);
        } catch (e: any) {
            setError(e.message || "Query failed");
        } finally {
            setIsRunning(false);
        }
    };

    const generateSQL = useCallback(() => {
        if (!nlPrompt.trim() || isGenerating) return;
        setIsGenerating(true);
        // Mock for now, ideally this checks assistantApi too or specific endpoint
        setTimeout(() => {
            const generated = `-- AI Generated: ${nlPrompt}\nSELECT region, SUM(revenue) as total_revenue\nFROM ${selected || "table"
                }\nGROUP BY region;`;
            setSqlQuery(generated);
            setAiGenerated(true);
            setIsGenerating(false);
            setNlPrompt("");
        }, 1200);
    }, [nlPrompt, isGenerating, selected]);

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
            e.preventDefault();
            runQuery();
        }
    };

    const exportCSV = () => {
        if (!results) return;
        const header = results.columns.join(",");
        const rows = results.rows.map((row: any) =>
            results.columns.map((c: any) => String(row[c] ?? "")).join(",")
        );
        const csv = [header, ...rows].join("\n");
        const blob = new Blob([csv], { type: "text/csv" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "query_results.csv";
        a.click();
        URL.revokeObjectURL(url);
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            className="flex flex-col gap-4"
        >
            <div className="flex gap-4">
                {/* LEFT COLUMN (60%) */}
                <div className="flex flex-col gap-4" style={{ flex: "0 0 60%" }}>
                    {/* SQL Editor Card */}
                    <div
                        className="rounded-xl overflow-hidden"
                        style={{
                            backgroundColor: "var(--color-surface)",
                            border: "1px solid var(--color-border-default)",
                        }}
                    >
                        {/* Toolbar */}
                        <div
                            className="flex items-center justify-between px-4 py-2"
                            style={{ borderBottom: "1px solid var(--color-border-default)" }}
                        >
                            <div className="flex items-center gap-3">
                                {/* Dataset Selector */}
                                <div className="relative">
                                    <button
                                        onClick={() => setShowDatasetDropdown(!showDatasetDropdown)}
                                        className="flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs"
                                        style={{
                                            backgroundColor: "var(--color-surface2)",
                                            border: "1px solid var(--color-border-default)",
                                            color: "var(--color-text-secondary)",
                                            cursor: "pointer",
                                        }}
                                    >
                                        <Table size={12} /> {selected || "Select Dataset"}{" "}
                                        <ChevronDown size={12} />
                                    </button>
                                    {showDatasetDropdown && (
                                        <div
                                            className="absolute top-full left-0 mt-1 w-48 rounded-lg py-1 z-20"
                                            style={{
                                                backgroundColor: "var(--color-surface)",
                                                border: "1px solid var(--color-border-default)",
                                                boxShadow: "0 8px 24px rgba(0,0,0,0.4)",
                                            }}
                                        >
                                            {datasets.length === 0 ? (
                                                <div className="px-3 py-2 text-xs text-neutral-500">
                                                    No datasets
                                                </div>
                                            ) : (
                                                datasets.map((ds: any) => (
                                                    <button
                                                        key={ds.name}
                                                        onClick={() => {
                                                            selectDataset(ds.name);
                                                            setShowDatasetDropdown(false);
                                                        }}
                                                        className="w-full text-left text-xs px-3 py-2"
                                                        style={{
                                                            backgroundColor:
                                                                ds.name === selected
                                                                    ? "var(--color-surface2)"
                                                                    : "transparent",
                                                            border: "none",
                                                            color: "var(--color-text-secondary)",
                                                            cursor: "pointer",
                                                        }}
                                                    >
                                                        {ds.name}
                                                    </button>
                                                ))
                                            )}
                                        </div>
                                    )}
                                </div>
                                {aiGenerated && (
                                    <span
                                        className="px-2 py-0.5 rounded text-[10px] font-medium"
                                        style={{
                                            backgroundColor: "rgba(108,99,255,0.15)",
                                            color: "var(--color-accent)",
                                        }}
                                    >
                                        ✨ AI Generated
                                    </span>
                                )}
                            </div>
                            <div className="flex items-center gap-2">
                                <button
                                    onClick={() => { }}
                                    className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs"
                                    style={{
                                        backgroundColor: "transparent",
                                        border: "1px solid var(--color-border-default)",
                                        color: "var(--color-text-secondary)",
                                        cursor: "pointer",
                                    }}
                                >
                                    <MessageSquare size={12} /> Explain
                                </button>
                                <button
                                    onClick={exportCSV}
                                    className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs"
                                    style={{
                                        backgroundColor: "transparent",
                                        border: "1px solid var(--color-border-default)",
                                        color: "var(--color-text-secondary)",
                                        cursor: "pointer",
                                    }}
                                >
                                    <Download size={12} /> Export
                                </button>
                                <button
                                    onClick={runQuery}
                                    disabled={isRunning || !selected}
                                    className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium"
                                    style={{
                                        backgroundColor: "var(--color-accent)",
                                        color: "#fff",
                                        border: "none",
                                        cursor: isRunning ? "default" : "pointer",
                                        opacity: isRunning ? 0.7 : 1,
                                    }}
                                >
                                    {isRunning ? (
                                        <Loader2 size={12} className="animate-spin" />
                                    ) : (
                                        <Play size={12} />
                                    )}{" "}
                                    Run Query
                                </button>
                            </div>
                        </div>
                        {/* Editor area */}
                        <textarea
                            ref={editorRef}
                            value={sqlQuery}
                            onChange={(e) => {
                                setSqlQuery(e.target.value);
                                setAiGenerated(false);
                            }}
                            onKeyDown={handleKeyDown}
                            spellCheck={false}
                            className="w-full resize-none"
                            style={{
                                minHeight: 160,
                                maxHeight: 320,
                                padding: "16px",
                                fontFamily: "var(--font-family-mono)",
                                fontSize: 13,
                                lineHeight: 1.6,
                                backgroundColor: "#0d0d14",
                                color: "#c4bfff",
                                border: "none",
                                outline: "none",
                            }}
                        />
                        <div
                            className="px-4 py-1.5 text-[10px] flex justify-end"
                            style={{
                                color: "var(--color-text-muted)",
                                borderTop: "1px solid var(--color-border-default)",
                            }}
                        >
                            Ctrl+Enter to run
                        </div>
                    </div>

                    {/* AI SQL Generator */}
                    <div
                        className="rounded-xl p-4 flex items-center gap-3"
                        style={{
                            backgroundColor: "var(--color-surface)",
                            border: "1px solid var(--color-border-default)",
                        }}
                    >
                        <Sparkles
                            size={16}
                            style={{ color: "var(--color-accent)", flexShrink: 0 }}
                        />
                        <input
                            value={nlPrompt}
                            onChange={(e) => setNlPrompt(e.target.value)}
                            onKeyDown={(e) => {
                                if (e.key === "Enter") generateSQL();
                            }}
                            placeholder="Describe your query in plain English…"
                            className="flex-1 text-sm"
                            style={{
                                backgroundColor: "var(--color-surface2)",
                                border: "1px solid var(--color-border-default)",
                                borderRadius: 8,
                                padding: "8px 12px",
                                color: "var(--color-text-primary)",
                                outline: "none",
                                fontFamily: "var(--font-family-body)",
                            }}
                        />
                        <button
                            onClick={generateSQL}
                            disabled={isGenerating || !nlPrompt.trim()}
                            className="rounded-lg px-4 py-2 text-xs font-medium whitespace-nowrap"
                            style={{
                                backgroundColor: "var(--color-accent)",
                                color: "#fff",
                                border: "none",
                                cursor: isGenerating ? "default" : "pointer",
                                opacity: isGenerating ? 0.7 : 1,
                            }}
                        >
                            {isGenerating ? (
                                <Loader2 size={14} className="animate-spin" />
                            ) : (
                                "Generate SQL"
                            )}
                        </button>
                    </div>
                </div>

                {/* RIGHT COLUMN (40%) — Schema */}
                <div
                    className="rounded-xl overflow-hidden"
                    style={{
                        flex: "0 0 calc(40% - 16px)",
                        backgroundColor: "var(--color-surface)",
                        border: "1px solid var(--color-border-default)",
                    }}
                >
                    <div
                        className="px-4 py-3"
                        style={{ borderBottom: "1px solid var(--color-border-default)" }}
                    >
                        <h3
                            className="text-section-title"
                            style={{ color: "var(--color-text-primary)" }}
                        >
                            Table Schema
                        </h3>
                        <div
                            className="text-xs mt-0.5"
                            style={{ color: "var(--color-text-muted)" }}
                        >
                            {schemaLoading ? (
                                <Loader2 size={12} className="animate-spin inline mr-1" />
                            ) : (
                                schema.length
                            )}{" "}
                            columns · {selected || "None"}
                        </div>
                    </div>
                    <div className="overflow-y-auto" style={{ maxHeight: 440 }}>
                        {schema.map((col: any) => (
                            <div
                                key={col.name}
                                style={{ borderBottom: "1px solid var(--color-border-default)" }}
                            >
                                <button
                                    onClick={() =>
                                        setExpandedCol(expandedCol === col.name ? null : col.name)
                                    }
                                    className="w-full flex items-center gap-2 px-4 py-2.5 text-sm text-left"
                                    style={{
                                        backgroundColor: "transparent",
                                        border: "none",
                                        cursor: "pointer",
                                        color: "var(--color-text-primary)",
                                    }}
                                    onMouseEnter={(e) =>
                                    (e.currentTarget.style.backgroundColor =
                                        "var(--color-surface2)")
                                    }
                                    onMouseLeave={(e) =>
                                        (e.currentTarget.style.backgroundColor = "transparent")
                                    }
                                >
                                    {expandedCol === col.name ? (
                                        <ChevronDown size={12} />
                                    ) : (
                                        <ChevronRight size={12} />
                                    )}
                                    <span
                                        className="font-mono text-xs"
                                        style={{
                                            color: typeColors[col.type] || "var(--color-text-muted)",
                                        }}
                                    >
                                        {typeIcons[col.type]}
                                    </span>
                                    <span className="font-mono text-xs">{col.name}</span>
                                    <span
                                        className="ml-auto text-[10px] px-1.5 py-0.5 rounded"
                                        style={{
                                            backgroundColor: "var(--color-surface2)",
                                            color: typeColors[col.type] || "var(--color-text-muted)",
                                        }}
                                    >
                                        {col.type}
                                    </span>
                                </button>
                                <AnimatePresence>
                                    {expandedCol === col.name && (
                                        <motion.div
                                            initial={{ height: 0, opacity: 0 }}
                                            animate={{ height: "auto", opacity: 1 }}
                                            exit={{ height: 0, opacity: 0 }}
                                            className="overflow-hidden"
                                        >
                                            <div className="px-4 pb-3 grid grid-cols-2 gap-2 text-xs">
                                                <div
                                                    className="rounded-lg p-2"
                                                    style={{ backgroundColor: "var(--color-surface2)" }}
                                                >
                                                    <div style={{ color: "var(--color-text-muted)" }}>
                                                        Nulls
                                                    </div>
                                                    <div
                                                        className="text-mono-data"
                                                        style={{ color: "var(--color-text-primary)" }}
                                                    >
                                                        {col.null_pct}%
                                                    </div>
                                                </div>
                                                <div
                                                    className="rounded-lg p-2"
                                                    style={{ backgroundColor: "var(--color-surface2)" }}
                                                >
                                                    <div style={{ color: "var(--color-text-muted)" }}>
                                                        Unique
                                                    </div>
                                                    <div
                                                        className="text-mono-data"
                                                        style={{ color: "var(--color-text-primary)" }}
                                                    >
                                                        {col.unique_count?.toLocaleString() ?? "-"}
                                                    </div>
                                                </div>
                                                {col.min !== null && (
                                                    <>
                                                        <div
                                                            className="rounded-lg p-2"
                                                            style={{
                                                                backgroundColor: "var(--color-surface2)",
                                                            }}
                                                        >
                                                            <div style={{ color: "var(--color-text-muted)" }}>
                                                                Min
                                                            </div>
                                                            <div
                                                                className="text-mono-data"
                                                                style={{ color: "var(--color-text-primary)" }}
                                                            >
                                                                {String(col.min)}
                                                            </div>
                                                        </div>
                                                        <div
                                                            className="rounded-lg p-2"
                                                            style={{
                                                                backgroundColor: "var(--color-surface2)",
                                                            }}
                                                        >
                                                            <div style={{ color: "var(--color-text-muted)" }}>
                                                                Max
                                                            </div>
                                                            <div
                                                                className="text-mono-data"
                                                                style={{ color: "var(--color-text-primary)" }}
                                                            >
                                                                {String(col.max)}
                                                            </div>
                                                        </div>
                                                    </>
                                                )}
                                                <button
                                                    onClick={() => {
                                                        if (editorRef.current) {
                                                            const pos = editorRef.current.selectionStart;
                                                            const before = sqlQuery.slice(0, pos);
                                                            const after = sqlQuery.slice(pos);
                                                            setSqlQuery(`${before}${col.name}${after}`);
                                                            editorRef.current.focus();
                                                        }
                                                    }}
                                                    className="col-span-2 text-[10px] py-1 rounded"
                                                    style={{
                                                        backgroundColor: "rgba(108,99,255,0.1)",
                                                        border: "none",
                                                        cursor: "pointer",
                                                        color: "var(--color-accent)",
                                                    }}
                                                >
                                                    Click to insert "{col.name}"
                                                </button>
                                            </div>
                                        </motion.div>
                                    )}
                                </AnimatePresence>
                            </div>
                        ))}
                    </div>
                </div>
            </div>

            {/* Results Grid */}
            {error && (
                <div
                    className="rounded-xl p-4 flex items-start gap-3"
                    style={{
                        backgroundColor: "rgba(248,113,113,0.05)",
                        border: "1px solid rgba(248,113,113,0.2)",
                    }}
                >
                    <AlertTriangle
                        size={16}
                        style={{ color: "var(--color-error)", marginTop: 2 }}
                    />
                    <div>
                        <div
                            className="text-sm font-medium"
                            style={{ color: "var(--color-error)" }}
                        >
                            Query Error
                        </div>
                        <p
                            className="text-xs mt-1 font-mono"
                            style={{ color: "var(--color-text-secondary)" }}
                        >
                            {error}
                        </p>
                    </div>
                </div>
            )}

            {isRunning && (
                <div
                    className="rounded-xl p-8 flex flex-col items-center justify-center gap-3"
                    style={{
                        backgroundColor: "var(--color-surface)",
                        border: "1px solid var(--color-border-default)",
                    }}
                >
                    <Loader2
                        size={24}
                        className="animate-spin"
                        style={{ color: "var(--color-accent)" }}
                    />
                    <div className="text-sm" style={{ color: "var(--color-text-muted)" }}>
                        Running query…
                    </div>
                </div>
            )}

            {results && !isRunning && (
                <motion.div
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="rounded-xl overflow-hidden"
                    style={{
                        backgroundColor: "var(--color-surface)",
                        border: "1px solid var(--color-border-default)",
                    }}
                >
                    {/* Status bar */}
                    <div
                        className="flex items-center justify-between px-4 py-2"
                        style={{ borderBottom: "1px solid var(--color-border-default)" }}
                    >
                        <div className="flex items-center gap-3 text-xs">
                            <span
                                className="flex items-center gap-1"
                                style={{ color: "var(--color-success)" }}
                            >
                                <CheckCircle2 size={12} /> Query successful
                            </span>
                            <span style={{ color: "var(--color-text-muted)" }}>
                                {results.rows.length} rows
                            </span>
                            <span
                                className="flex items-center gap-1"
                                style={{ color: "var(--color-text-muted)" }}
                            >
                                <Clock size={12} /> {results.execution_ms ?? "0"}ms
                            </span>
                        </div>
                        {results.rows.length > 1000 && (
                            <span
                                className="flex items-center gap-1 text-xs"
                                style={{ color: "var(--color-warning)" }}
                            >
                                <AlertTriangle size={12} /> Showing first 1000 rows
                            </span>
                        )}
                    </div>
                    {/* Table */}
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                            <thead>
                                <tr
                                    style={{
                                        borderBottom: "1px solid var(--color-border-default)",
                                    }}
                                >
                                    <th
                                        className="text-label text-left px-4 py-2 font-medium"
                                        style={{
                                            color: "var(--color-text-muted)",
                                            fontSize: 10,
                                            width: 40,
                                        }}
                                    >
                                        #
                                    </th>
                                    {results.columns.map((col: any) => (
                                        <th
                                            key={col}
                                            className="text-label text-left px-4 py-2 font-medium"
                                            style={{
                                                color: "var(--color-text-muted)",
                                                fontSize: 10,
                                            }}
                                        >
                                            {col}
                                        </th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {results.rows.map((row: any, i: number) => (
                                    <tr
                                        key={i}
                                        style={{
                                            borderBottom: "1px solid var(--color-border-default)",
                                        }}
                                        onMouseEnter={(e) =>
                                        (e.currentTarget.style.backgroundColor =
                                            "var(--color-surface2)")
                                        }
                                        onMouseLeave={(e) =>
                                            (e.currentTarget.style.backgroundColor = "transparent")
                                        }
                                    >
                                        <td
                                            className="text-mono-data px-4 py-2"
                                            style={{
                                                color: "var(--color-text-muted)",
                                                fontSize: 11,
                                            }}
                                        >
                                            {i + 1}
                                        </td>
                                        {results.columns.map((col: any) => (
                                            <td
                                                key={col}
                                                className="text-mono-data px-4 py-2"
                                                style={{
                                                    color: "var(--color-text-primary)",
                                                    fontSize: 12,
                                                }}
                                            >
                                                {typeof row[col] === "number"
                                                    ? (row[col] as number).toLocaleString()
                                                    : String(row[col] ?? "")}
                                            </td>
                                        ))}
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </motion.div>
            )}

            {/* AI Insight */}
            {results &&
                !isRunning &&
                results.rows.length > 3 &&
                showInsight &&
                results.ai_insight && (
                    <InsightCard
                        insight={{
                            type: "finding",
                            title: "AI Insight",
                            body: results.ai_insight,
                            confidence: 0.85,
                        }}
                        onDismiss={() => setShowInsight(false)}
                    />
                )}
        </motion.div>
    );
}
