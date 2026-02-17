import { useEffect, useState, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useUIStore } from "@/store/uiStore";
import { useAssistantStore } from "@/stores/useAssistantStore";
import { actions } from "@/system/actions";
import { Send, Bot, User, Loader2 } from "lucide-react";

const quickActions = [
    {
        emoji: "📊",
        label: "Run EDA",
        prompt: "Run exploratory data analysis on the active dataset",
    },
    {
        emoji: "🤖",
        label: "Train Model",
        prompt: "Train a model on the active dataset",
    },
    {
        emoji: "🗄️",
        label: "Generate SQL",
        prompt: "Generate a SQL query for the active dataset",
    },
    { emoji: "🧹", label: "Clean Data", prompt: "Clean the active dataset" },
    {
        emoji: "📝",
        label: "Explain Insights",
        prompt: "Explain the latest insights from the pipeline",
    },
];

const AGENT_LABELS: Record<string, string> = {
    supervisor: "🧠 Supervisor thinking...",
    eda: "🔍 EDA Agent analyzing...",
    sql: "🗃 SQL Agent executing...",
    automl: "⚙️ AutoML training...",
    insight: "💡 Generating insights...",
};

export default function Assistant() {
    const setTitle = useUIStore((s) => s.setPageTitle);
    useEffect(() => {
        setTitle("AI Assistant");
    }, [setTitle]);

    const { messages, isStreaming, currentAgent } = useAssistantStore();
    const [input, setInput] = useState("");
    const messagesEndRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }, [messages, currentAgent]);

    const sendMessage = async (text?: string) => {
        const msg = text || input.trim();
        if (!msg || isStreaming) return;
        setInput("");
        await actions.sendAssistantMessage(msg);
    };

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    };

    return (
        <div className="flex gap-5" style={{ height: "calc(100vh - 120px)" }}>
            {/* Chat Panel */}
            <div
                className="flex-1 min-w-0 flex flex-col rounded-2xl overflow-hidden"
                style={{
                    background: "rgba(255, 255, 255, 0.03)",
                    backdropFilter: "blur(20px)",
                    WebkitBackdropFilter: "blur(20px)",
                    border: "1px solid rgba(255, 255, 255, 0.08)",
                }}
            >
                {/* Header */}
                <div
                    className="flex items-center gap-3 px-6 py-4"
                    style={{ borderBottom: "1px solid rgba(255,255,255,0.06)" }}
                >
                    <div
                        className="w-8 h-8 rounded-full flex items-center justify-center"
                        style={{
                            background: "linear-gradient(135deg, #6366f1, #38bdf8)",
                            boxShadow: "0 0 15px rgba(99,102,241,0.3)",
                        }}
                    >
                        <Bot size={16} color="#fff" />
                    </div>
                    <div>
                        <div className="text-sm font-semibold text-white">
                            AI Supervisor
                        </div>
                        <div
                            className="text-xs flex items-center gap-1"
                            style={{ color: "#6ee7b7" }}
                        >
                            <span
                                className="w-1.5 h-1.5 rounded-full"
                                style={{ backgroundColor: "#6ee7b7" }}
                            />{" "}
                            Online · All agents ready
                        </div>
                    </div>
                </div>

                {/* Messages */}
                <div className="flex-1 overflow-y-auto p-5 flex flex-col gap-3">
                    <AnimatePresence>
                        {messages.map((msg: any, i: number) => (
                            <motion.div
                                key={i}
                                initial={{ opacity: 0, y: 8 }}
                                animate={{ opacity: 1, y: 0 }}
                                className="max-w-[80%] px-4 py-3 text-sm leading-relaxed"
                                style={{
                                    alignSelf: msg.role === "user" ? "flex-end" : "flex-start",
                                    backgroundColor:
                                        msg.role === "user"
                                            ? "rgba(99,102,241,0.12)"
                                            : "rgba(255,255,255,0.05)",
                                    border:
                                        msg.role === "user"
                                            ? "1px solid rgba(99,102,241,0.2)"
                                            : "1px solid rgba(255,255,255,0.06)",
                                    borderRadius:
                                        msg.role === "user"
                                            ? "16px 16px 4px 16px"
                                            : "16px 16px 16px 4px",
                                    color: "var(--color-text-primary)",
                                    backdropFilter: "blur(8px)",
                                }}
                            >
                                {msg.content}
                            </motion.div>
                        ))}
                    </AnimatePresence>
                    {isStreaming && (
                        <motion.div
                            initial={{ opacity: 0 }}
                            animate={{ opacity: 1 }}
                            className="flex items-center gap-2 px-4 py-3 rounded-2xl self-start"
                            style={{ background: "rgba(255,255,255,0.05)" }}
                        >
                            <span className="w-1.5 h-1.5 rounded-full bg-violet-400 animate-bounce" />
                            <span className="text-xs text-violet-300 font-medium">
                                {AGENT_LABELS[currentAgent] ?? "Agent working..."}
                            </span>
                        </motion.div>
                    )}
                    <div ref={messagesEndRef} />
                </div>

                {/* Quick Actions */}
                <div
                    className="flex gap-2 px-5 py-3 overflow-x-auto"
                    style={{ borderTop: "1px solid rgba(255,255,255,0.06)" }}
                >
                    {quickActions.map((action) => (
                        <button
                            key={action.label}
                            onClick={() => sendMessage(action.prompt)}
                            disabled={isStreaming}
                            className="flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs whitespace-nowrap"
                            style={{
                                background: "rgba(255,255,255,0.05)",
                                border: "1px solid rgba(255,255,255,0.08)",
                                color: "rgba(255,255,255,0.5)",
                                cursor: isStreaming ? "default" : "pointer",
                                transition: "all 200ms ease-out",
                                opacity: isStreaming ? 0.5 : 1,
                            }}
                        >
                            {action.emoji} {action.label}
                        </button>
                    ))}
                </div>

                {/* Input */}
                <div
                    className="flex items-end gap-3 px-5 py-4"
                    style={{ borderTop: "1px solid rgba(255,255,255,0.06)" }}
                >
                    <textarea
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyDown={handleKeyDown}
                        placeholder="Ask your AI assistant…"
                        rows={1}
                        disabled={isStreaming}
                        className="flex-1 resize-none text-sm glass-input"
                        style={{
                            borderRadius: 12,
                            padding: "10px 16px",
                            color: "var(--color-text-primary)",
                            outline: "none",
                            fontFamily: "var(--font-family-body)",
                            maxHeight: 100,
                        }}
                    />
                    <button
                        onClick={() => sendMessage()}
                        disabled={!input.trim() || isStreaming}
                        className="rounded-xl p-2.5"
                        style={{
                            background: input.trim()
                                ? "linear-gradient(135deg, #6366f1, #8b5cf6)"
                                : "rgba(255,255,255,0.05)",
                            border: "none",
                            cursor: input.trim() ? "pointer" : "default",
                            color: "#fff",
                            transition: "all 200ms ease-out",
                            boxShadow: input.trim() ? "0 0 15px rgba(99,102,241,0.25)" : "none",
                        }}
                    >
                        {isStreaming ? (
                            <Loader2 size={16} className="animate-spin" />
                        ) : (
                            <Send size={16} />
                        )}
                    </button>
                </div>
            </div>

            {/* Context Panel */}
            <div className="flex flex-col gap-4" style={{ width: 320 }}>
                {/* Active Dataset */}
                <div
                    className="rounded-2xl p-5"
                    style={{
                        background: "rgba(255, 255, 255, 0.03)",
                        backdropFilter: "blur(12px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                    }}
                >
                    <div
                        className="text-label mb-3"
                        style={{ color: "rgba(255,255,255,0.3)" }}
                    >
                        Active Dataset
                    </div>
                    <div className="text-sm font-medium mb-3 text-white">
                        sales_2024.csv
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-xs">
                        {[
                            { l: "Rows", v: "2,450" },
                            { l: "Cols", v: "18" },
                            { l: "Missing", v: "1.4%" },
                            { l: "Quality", v: "87%" },
                        ].map(({ l, v }) => (
                            <div
                                key={l}
                                className="rounded-xl p-2.5"
                                style={{ background: "rgba(255,255,255,0.05)" }}
                            >
                                <div style={{ color: "rgba(255,255,255,0.3)" }}>{l}</div>
                                <div className="text-mono-data font-medium text-white">
                                    {v}
                                </div>
                            </div>
                        ))}
                    </div>
                </div>

                {/* Agent Activity */}
                <div
                    className="rounded-2xl p-5"
                    style={{
                        background: "rgba(255, 255, 255, 0.03)",
                        backdropFilter: "blur(12px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                    }}
                >
                    <div
                        className="text-label mb-3"
                        style={{ color: "rgba(255,255,255,0.3)" }}
                    >
                        Agent Activity
                    </div>
                    {[
                        {
                            name: "Supervisor",
                            status: "active",
                            color: "#6ee7b7",
                        },
                        {
                            name: "EDA Agent",
                            status: "standby",
                            color: "rgba(255,255,255,0.25)",
                        },
                        {
                            name: "AutoML Agent",
                            status: "standby",
                            color: "rgba(255,255,255,0.25)",
                        },
                        {
                            name: "SQL Agent",
                            status: "standby",
                            color: "rgba(255,255,255,0.25)",
                        },
                        {
                            name: "Cleaning Agent",
                            status: "standby",
                            color: "rgba(255,255,255,0.25)",
                        },
                    ].map(({ name, status, color }) => (
                        <div key={name} className="flex items-center gap-2 py-2">
                            <span
                                className="w-2 h-2 rounded-full"
                                style={{ backgroundColor: color }}
                            />
                            <span
                                className="text-sm"
                                style={{ color: "rgba(255,255,255,0.6)" }}
                            >
                                {name}
                            </span>
                            <span className="ml-auto text-xs" style={{ color }}>
                                {status}
                            </span>
                        </div>
                    ))}
                </div>

                {/* Suggested Actions */}
                <div
                    className="rounded-2xl p-5"
                    style={{
                        background: "rgba(255, 255, 255, 0.03)",
                        backdropFilter: "blur(12px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                    }}
                >
                    <div
                        className="text-label mb-3"
                        style={{ color: "rgba(255,255,255,0.3)" }}
                    >
                        Suggested Actions
                    </div>
                    {["Generate PDF Report", "Export SQL Queries", "Schedule Monitoring"].map(
                        (action) => (
                            <button
                                key={action}
                                className="w-full text-left text-sm py-2.5 px-3 rounded-xl mb-1"
                                style={{
                                    backgroundColor: "transparent",
                                    border: "none",
                                    cursor: "pointer",
                                    color: "rgba(255,255,255,0.5)",
                                    transition: "all 200ms ease-out",
                                }}
                                onMouseEnter={(e) =>
                                (e.currentTarget.style.backgroundColor =
                                    "rgba(255,255,255,0.05)")
                                }
                                onMouseLeave={(e) =>
                                    (e.currentTarget.style.backgroundColor = "transparent")
                                }
                            >
                                {action}
                            </button>
                        )
                    )}
                </div>
            </div>
        </div>
    );
}
