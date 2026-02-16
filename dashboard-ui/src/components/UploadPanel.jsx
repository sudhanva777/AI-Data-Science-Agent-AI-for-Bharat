import { useState, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, FileSpreadsheet, Zap, Shield, Loader2 } from 'lucide-react';
import { runPipeline } from '../services/api';

export default function UploadPanel({ onResult }) {
    const [file, setFile] = useState(null);
    const [target, setTarget] = useState('');
    const [columns, setColumns] = useState([]);
    const [mode, setMode] = useState('v1');
    const [uploading, setUploading] = useState(false);
    const [progress, setProgress] = useState(0);
    const [dragOver, setDragOver] = useState(false);

    const parseCSV = useCallback((f) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const firstLine = e.target.result.split('\n')[0];
            const cols = firstLine.split(',').map((c) => c.trim().replace(/"/g, ''));
            setColumns(cols);
            if (cols.length > 0) setTarget(cols[cols.length - 1]);
        };
        reader.readAsText(f);
    }, []);

    const handleDrop = useCallback(
        (e) => {
            e.preventDefault();
            setDragOver(false);
            const f = e.dataTransfer.files[0];
            if (f && f.name.endsWith('.csv')) {
                setFile(f);
                parseCSV(f);
            }
        },
        [parseCSV]
    );

    const handleFileChange = (e) => {
        const f = e.target.files[0];
        if (f) {
            setFile(f);
            parseCSV(f);
        }
    };

    const handleSubmit = async () => {
        if (!file || !target) return;
        setUploading(true);
        setProgress(10);

        const tick = setInterval(() => {
            setProgress((p) => Math.min(p + Math.random() * 8, 90));
        }, 600);

        try {
            const res = await runPipeline(file, target, mode);
            clearInterval(tick);
            setProgress(100);
            setTimeout(() => {
                setUploading(false);
                setProgress(0);
                onResult?.(res.data);
            }, 500);
        } catch (err) {
            clearInterval(tick);
            setUploading(false);
            setProgress(0);
            onResult?.({ status: 'error', error: err.message });
        }
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="glass rounded-2xl p-6 glass-hover transition-all duration-300"
        >
            <div className="flex items-center gap-3 mb-5">
                <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center">
                    <Upload className="w-4 h-4 text-accent-light" />
                </div>
                <h2 className="text-lg font-semibold">Dataset Upload</h2>
            </div>

            {/* Drop Zone */}
            <div
                onDrop={handleDrop}
                onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                className={`relative border-2 border-dashed rounded-xl p-8 text-center cursor-pointer
          transition-all duration-300 group
          ${dragOver
                        ? 'border-accent bg-accent/5 scale-[1.01]'
                        : file
                            ? 'border-success/30 bg-success/5'
                            : 'border-border hover:border-border-hover hover:bg-surface-2/50'
                    }`}
                onClick={() => document.getElementById('csv-input').click()}
            >
                <input
                    id="csv-input"
                    type="file"
                    accept=".csv"
                    className="hidden"
                    onChange={handleFileChange}
                />

                <AnimatePresence mode="wait">
                    {file ? (
                        <motion.div
                            key="file"
                            initial={{ opacity: 0, scale: 0.9 }}
                            animate={{ opacity: 1, scale: 1 }}
                            exit={{ opacity: 0, scale: 0.9 }}
                            className="flex items-center justify-center gap-3"
                        >
                            <FileSpreadsheet className="w-6 h-6 text-success" />
                            <div className="text-left">
                                <p className="text-sm font-medium text-text-primary">{file.name}</p>
                                <p className="text-xs text-text-muted">
                                    {(file.size / 1024).toFixed(1)} KB • {columns.length} columns
                                </p>
                            </div>
                        </motion.div>
                    ) : (
                        <motion.div
                            key="empty"
                            initial={{ opacity: 0 }}
                            animate={{ opacity: 1 }}
                            exit={{ opacity: 0 }}
                        >
                            <Upload className="w-8 h-8 text-text-muted mx-auto mb-3 group-hover:text-accent-light transition-colors" />
                            <p className="text-sm text-text-secondary">
                                Drop your CSV here or <span className="text-accent-light">browse</span>
                            </p>
                            <p className="text-xs text-text-muted mt-1">Supports .csv files</p>
                        </motion.div>
                    )}
                </AnimatePresence>
            </div>

            {/* Configuration */}
            <AnimatePresence>
                {file && (
                    <motion.div
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: 'auto' }}
                        exit={{ opacity: 0, height: 0 }}
                        className="mt-5 space-y-4 overflow-hidden"
                    >
                        {/* Target Column */}
                        <div>
                            <label className="text-xs font-medium text-text-secondary mb-1.5 block">
                                Target Column
                            </label>
                            <select
                                value={target}
                                onChange={(e) => setTarget(e.target.value)}
                                className="w-full bg-surface-2 border border-border rounded-lg px-3 py-2 text-sm
                  text-text-primary focus:outline-none focus:border-accent/50 transition-colors"
                            >
                                {columns.map((col) => (
                                    <option key={col} value={col}>
                                        {col}
                                    </option>
                                ))}
                            </select>
                        </div>

                        {/* Mode Toggle */}
                        <div>
                            <label className="text-xs font-medium text-text-secondary mb-2 block">
                                Execution Mode
                            </label>
                            <div className="flex gap-2">
                                {[
                                    { key: 'v1', icon: Zap, label: 'v1 Legacy', desc: 'Direct pipeline' },
                                    { key: 'v2', icon: Shield, label: 'v2 Supervisor', desc: 'Orchestrated' },
                                ].map(({ key, icon: Icon, label, desc }) => (
                                    <button
                                        key={key}
                                        onClick={() => setMode(key)}
                                        className={`flex-1 flex items-center gap-3 px-4 py-3 rounded-xl border text-left
                      transition-all duration-200 cursor-pointer
                      ${mode === key
                                                ? 'border-accent/40 bg-accent/8 shadow-[0_0_20px_rgba(99,102,241,0.1)]'
                                                : 'border-border hover:border-border-hover bg-surface-2/50'
                                            }`}
                                    >
                                        <Icon
                                            className={`w-4 h-4 ${mode === key ? 'text-accent-light' : 'text-text-muted'
                                                }`}
                                        />
                                        <div>
                                            <p
                                                className={`text-sm font-medium ${mode === key ? 'text-text-primary' : 'text-text-secondary'
                                                    }`}
                                            >
                                                {label}
                                            </p>
                                            <p className="text-xs text-text-muted">{desc}</p>
                                        </div>
                                    </button>
                                ))}
                            </div>
                        </div>

                        {/* Run Button */}
                        <motion.button
                            whileHover={{ scale: 1.01 }}
                            whileTap={{ scale: 0.98 }}
                            onClick={handleSubmit}
                            disabled={uploading}
                            className="w-full py-3 rounded-xl font-medium text-sm
                bg-gradient-to-r from-accent to-purple-500
                hover:from-accent-light hover:to-purple-400
                disabled:opacity-50 disabled:cursor-not-allowed
                transition-all duration-200 cursor-pointer
                shadow-[0_4px_20px_rgba(99,102,241,0.25)]"
                        >
                            {uploading ? (
                                <span className="flex items-center justify-center gap-2">
                                    <Loader2 className="w-4 h-4 animate-spin" />
                                    Running Pipeline...
                                </span>
                            ) : (
                                `Run Pipeline (${mode.toUpperCase()})`
                            )}
                        </motion.button>

                        {/* Progress */}
                        {uploading && (
                            <motion.div
                                initial={{ opacity: 0 }}
                                animate={{ opacity: 1 }}
                                className="w-full h-1.5 bg-surface-3 rounded-full overflow-hidden"
                            >
                                <motion.div
                                    className="h-full bg-gradient-to-r from-accent to-purple-500 rounded-full"
                                    initial={{ width: 0 }}
                                    animate={{ width: `${progress}%` }}
                                    transition={{ duration: 0.3 }}
                                />
                            </motion.div>
                        )}
                    </motion.div>
                )}
            </AnimatePresence>
        </motion.div>
    );
}
