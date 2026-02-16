import { useState, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { Upload, FileSpreadsheet, Zap, Shield, Loader2, Play, CheckCircle, Activity } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import Card, { CardHeader } from '../components/common/Card';
import Button from '../components/common/Button';
import Badge from '../components/common/Badge';
import { useExecutionStore } from '../store/executionStore';

export default function RunPipeline() {
    const navigate = useNavigate();
    const { run, loading, currentExecution, error } = useExecutionStore();

    const [file, setFile] = useState(null);
    const [target, setTarget] = useState('');
    const [columns, setColumns] = useState([]);
    const [mode, setMode] = useState('v1');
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
        try {
            const exec = await run(file, target, mode);
            // Navigate to execution detail after completion
            if (exec?.id) {
                navigate(`/executions/${exec.id}`);
            }
        } catch {
            // Error is already stored in Zustand
        }
    };

    const isComplete =
        currentExecution?.status === 'completed' ||
        currentExecution?.status === 'COMPLETED';

    return (
        <PageContainer
            title="Run Pipeline"
            subtitle="Upload a CSV dataset and execute the ML pipeline"
        >
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Left Column — Upload + Config */}
                <div className="lg:col-span-2 space-y-6">
                    {/* Upload Zone */}
                    <Card>
                        <CardHeader icon={Upload} title="Dataset Upload" />

                        <div
                            onDrop={handleDrop}
                            onDragOver={(e) => {
                                e.preventDefault();
                                setDragOver(true);
                            }}
                            onDragLeave={() => setDragOver(false)}
                            onClick={() => document.getElementById('csv-input').click()}
                            className={`relative border-2 border-dashed rounded-xl p-10 text-center cursor-pointer
                                transition-all duration-200
                                ${dragOver
                                    ? 'border-accent bg-accent-bg'
                                    : file
                                        ? 'border-success/30 bg-success-bg'
                                        : 'border-border-medium hover:border-border-dark hover:bg-bg-tertiary'
                                }`}
                        >
                            <input
                                id="csv-input"
                                type="file"
                                accept=".csv"
                                className="hidden"
                                onChange={handleFileChange}
                            />

                            {file ? (
                                <div className="flex items-center justify-center gap-3">
                                    <FileSpreadsheet className="w-6 h-6 text-success" />
                                    <div className="text-left">
                                        <p className="text-sm font-medium text-text-primary">{file.name}</p>
                                        <p className="text-xs text-text-tertiary">
                                            {(file.size / 1024).toFixed(1)} KB &middot; {columns.length} columns
                                        </p>
                                    </div>
                                </div>
                            ) : (
                                <div>
                                    <Upload className="w-8 h-8 text-text-disabled mx-auto mb-3" />
                                    <p className="text-sm text-text-secondary">
                                        Drop your CSV here or <span className="text-accent font-medium">browse</span>
                                    </p>
                                    <p className="text-xs text-text-disabled mt-1">Supports .csv files</p>
                                </div>
                            )}
                        </div>

                        {/* Config: Target + Mode */}
                        {file && (
                            <div className="mt-5 space-y-4">
                                {/* Target Column */}
                                <div>
                                    <label className="text-xs font-medium text-text-secondary mb-1.5 block">
                                        Target Column
                                    </label>
                                    <select
                                        value={target}
                                        onChange={(e) => setTarget(e.target.value)}
                                        className="w-full bg-bg-primary border border-border-light rounded-lg px-3 py-2 text-sm
                                            text-text-primary focus:outline-none focus:border-accent transition-colors"
                                    >
                                        {columns.map((col) => (
                                            <option key={col} value={col}>{col}</option>
                                        ))}
                                    </select>
                                </div>

                                {/* Mode Toggle */}
                                <div>
                                    <label className="text-xs font-medium text-text-secondary mb-2 block">
                                        Execution Mode
                                    </label>
                                    <div className="flex gap-3">
                                        <ModeButton
                                            icon={Zap}
                                            label="v1 Legacy"
                                            desc="Direct pipeline"
                                            active={mode === 'v1'}
                                            onClick={() => setMode('v1')}
                                        />
                                        <ModeButton
                                            icon={Shield}
                                            label="v2 Supervisor"
                                            desc="Orchestrated"
                                            active={mode === 'v2'}
                                            onClick={() => setMode('v2')}
                                        />
                                    </div>
                                </div>

                                {/* Run Button */}
                                <Button
                                    className="w-full py-3"
                                    onClick={handleSubmit}
                                    loading={loading}
                                    disabled={loading || !file || !target}
                                    icon={loading ? null : Play}
                                >
                                    {loading
                                        ? 'Running Pipeline...'
                                        : `Run Pipeline (${mode.toUpperCase()})`}
                                </Button>
                            </div>
                        )}
                    </Card>
                </div>

                {/* Right Column — Status */}
                <div className="space-y-6">
                    {/* Execution Status */}
                    <Card>
                        <CardHeader icon={Activity} title="Execution Status" />

                        {loading ? (
                            <div className="flex items-center gap-3 py-4">
                                <Loader2 className="w-5 h-5 text-accent animate-spin" />
                                <div>
                                    <p className="text-sm font-medium text-text-primary">Pipeline Running</p>
                                    <p className="text-xs text-text-tertiary">Processing {file?.name}...</p>
                                </div>
                            </div>
                        ) : isComplete ? (
                            <div className="flex items-center gap-3 py-4">
                                <CheckCircle className="w-5 h-5 text-success" />
                                <div>
                                    <p className="text-sm font-medium text-text-primary">Completed</p>
                                    <p className="text-xs text-text-tertiary">
                                        View results for {currentExecution?.dataset}
                                    </p>
                                </div>
                            </div>
                        ) : error ? (
                            <div className="py-4">
                                <Badge variant="error">Error</Badge>
                                <p className="text-sm text-error mt-2">{error}</p>
                            </div>
                        ) : (
                            <p className="text-sm text-text-disabled py-4">
                                Upload a dataset and click Run to start.
                            </p>
                        )}
                    </Card>

                    {/* Mode Info */}
                    <Card>
                        <CardHeader icon={Shield} title="Mode Info" />
                        {mode === 'v1' ? (
                            <div className="text-sm text-text-secondary space-y-2">
                                <p><strong>v1 Legacy</strong> — Direct pipeline execution.</p>
                                <p className="text-xs text-text-tertiary">
                                    Runs AutonomousExecutor directly. Fast, proven, no orchestration overhead.
                                </p>
                            </div>
                        ) : (
                            <div className="text-sm text-text-secondary space-y-2">
                                <p><strong>v2 Supervisor</strong> — Orchestrated execution.</p>
                                <p className="text-xs text-text-tertiary">
                                    IntentParser → ConfidenceValidator → WorkflowPlanner → SupervisorRouter.
                                    Includes safety guards and telemetry.
                                </p>
                            </div>
                        )}
                    </Card>
                </div>
            </div>
        </PageContainer>
    );
}

function ModeButton({ icon: Icon, label, desc, active, onClick }) {
    return (
        <button
            onClick={onClick}
            className={`flex-1 flex items-center gap-3 px-4 py-3 rounded-xl border text-left
                transition-all duration-150 cursor-pointer
                ${active
                    ? 'border-accent bg-accent-bg'
                    : 'border-border-light hover:border-border-medium bg-bg-primary'
                }`}
        >
            <Icon className={`w-4 h-4 ${active ? 'text-accent' : 'text-text-disabled'}`} />
            <div>
                <p className={`text-sm font-medium ${active ? 'text-accent' : 'text-text-secondary'}`}>
                    {label}
                </p>
                <p className="text-xs text-text-disabled">{desc}</p>
            </div>
        </button>
    );
}

