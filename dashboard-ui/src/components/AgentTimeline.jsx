import { motion } from 'framer-motion';
import { Database, BarChart3, Cpu, FileText, CheckCircle, Loader2, Circle } from 'lucide-react';

const agentSteps = [
    { id: 'data_quality', label: 'Data Quality', icon: Database, color: '#3b82f6' },
    { id: 'eda', label: 'EDA', icon: BarChart3, color: '#8b5cf6' },
    { id: 'automl', label: 'AutoML', icon: Cpu, color: '#6366f1' },
    { id: 'reporting', label: 'Report', icon: FileText, color: '#22c55e' },
];

export default function AgentTimeline({ activeAgent, completedAgents = [] }) {
    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.35 }}
            className="glass rounded-2xl p-6 glass-hover transition-all duration-300"
        >
            <div className="flex items-center gap-3 mb-6">
                <div className="w-8 h-8 rounded-lg bg-indigo-500/10 flex items-center justify-center">
                    <Cpu className="w-4 h-4 text-indigo-400" />
                </div>
                <h2 className="text-lg font-semibold">Agent Timeline</h2>
                <span className="ml-auto text-xs text-text-muted px-2 py-1 rounded-full bg-surface-2">
                    v2 Supervisor
                </span>
            </div>

            {/* Timeline */}
            <div className="flex items-center justify-between relative">
                {/* Connector line (background) */}
                <div className="absolute top-6 left-10 right-10 h-0.5 bg-surface-3 z-0" />

                {/* Progress line */}
                <motion.div
                    className="absolute top-6 left-10 h-0.5 bg-gradient-to-r from-accent to-purple-500 z-1"
                    initial={{ width: 0 }}
                    animate={{
                        width: completedAgents.length > 0
                            ? `${((completedAgents.length) / (agentSteps.length - 1)) * 100}%`
                            : '0%',
                    }}
                    transition={{ duration: 0.8, ease: 'easeOut' }}
                    style={{ maxWidth: 'calc(100% - 80px)' }}
                />

                {agentSteps.map(({ id, label, icon: Icon, color }, i) => {
                    const isCompleted = completedAgents.includes(id);
                    const isActive = activeAgent === id;
                    const isPending = !isCompleted && !isActive;

                    return (
                        <motion.div
                            key={id}
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{ delay: 0.4 + i * 0.1 }}
                            className="flex flex-col items-center z-10 relative"
                        >
                            {/* Node */}
                            <motion.div
                                animate={
                                    isActive
                                        ? {
                                            boxShadow: [
                                                `0 0 0 rgba(99,102,241,0)`,
                                                `0 0 20px rgba(99,102,241,0.4)`,
                                                `0 0 0 rgba(99,102,241,0)`,
                                            ],
                                        }
                                        : {}
                                }
                                transition={isActive ? { duration: 2, repeat: Infinity } : {}}
                                className={`w-12 h-12 rounded-full flex items-center justify-center border-2
                  transition-all duration-300
                  ${isCompleted
                                        ? 'bg-success/20 border-success'
                                        : isActive
                                            ? 'bg-accent/20 border-accent glow-accent'
                                            : 'bg-surface-2 border-border'
                                    }`}
                            >
                                {isCompleted ? (
                                    <CheckCircle className="w-5 h-5 text-success" />
                                ) : isActive ? (
                                    <Loader2 className="w-5 h-5 text-accent-light animate-spin" />
                                ) : (
                                    <Icon className="w-5 h-5 text-text-muted" />
                                )}
                            </motion.div>

                            {/* Label */}
                            <span
                                className={`mt-2.5 text-xs font-medium
                  ${isCompleted
                                        ? 'text-success'
                                        : isActive
                                            ? 'text-accent-light'
                                            : 'text-text-muted'
                                    }`}
                            >
                                {label}
                            </span>
                        </motion.div>
                    );
                })}
            </div>
        </motion.div>
    );
}
