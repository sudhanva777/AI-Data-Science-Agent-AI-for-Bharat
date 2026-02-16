import { create } from 'zustand';
import { runPipeline } from '../services/api';

/**
 * Central execution state store.
 * Tracks current execution, execution history, loading, and errors.
 */
export const useExecutionStore = create((set, get) => ({
    // ── State ──────────────────────────
    currentExecution: null,
    executions: loadFromStorage(),
    loading: false,
    error: null,

    // ── Actions ────────────────────────
    run: async (file, targetColumn, mode) => {
        set({ loading: true, error: null, currentExecution: null });

        try {
            const res = await runPipeline(file, targetColumn, mode);
            const execution = {
                ...res.data,
                id: `exec_${Date.now()}`,
                dataset: file.name,
                timestamp: new Date().toISOString(),
            };

            set((state) => {
                const updated = [execution, ...state.executions].slice(0, 50); // keep last 50
                saveToStorage(updated);
                return {
                    currentExecution: execution,
                    executions: updated,
                    loading: false,
                };
            });

            return execution;
        } catch (err) {
            const errorMsg =
                err.response?.data?.detail || err.message || 'Pipeline execution failed';
            const errorExecution = {
                id: `exec_${Date.now()}`,
                status: 'error',
                error: errorMsg,
                dataset: file.name,
                mode,
                timestamp: new Date().toISOString(),
            };

            set((state) => {
                const updated = [errorExecution, ...state.executions].slice(0, 50);
                saveToStorage(updated);
                return {
                    currentExecution: errorExecution,
                    executions: updated,
                    loading: false,
                    error: errorMsg,
                };
            });

            throw err;
        }
    },

    viewExecution: (id) => {
        const found = get().executions.find((e) => e.id === id);
        if (found) set({ currentExecution: found });
        return found;
    },

    clearCurrent: () => set({ currentExecution: null, error: null }),
    clearError: () => set({ error: null }),
}));

// ── Persistence helpers ──────────────────────────
const STORAGE_KEY = 'ds_agent_executions';

function loadFromStorage() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        return raw ? JSON.parse(raw) : [];
    } catch {
        return [];
    }
}

function saveToStorage(executions) {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(executions));
    } catch {
        // Storage full — silently ignore
    }
}
