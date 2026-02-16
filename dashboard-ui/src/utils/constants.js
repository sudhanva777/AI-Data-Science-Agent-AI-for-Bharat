// Route definitions
export const ROUTES = {
    HOME: '/',
    RUN: '/run',
    EXECUTIONS: '/executions',
    EXECUTION_DETAIL: '/executions/:id',
    MODELS: '/models',
    TELEMETRY: '/telemetry',
};

// Navigation items
export const NAV_ITEMS = [
    { path: ROUTES.HOME, label: 'Dashboard', icon: 'LayoutDashboard' },
    { path: ROUTES.RUN, label: 'Run Pipeline', icon: 'Play' },
    { path: ROUTES.EXECUTIONS, label: 'Executions', icon: 'History' },
    { path: ROUTES.MODELS, label: 'Models', icon: 'Box' },
    { path: ROUTES.TELEMETRY, label: 'Telemetry', icon: 'Activity' },
];

// Execution status labels
export const STATUS = {
    IDLE: 'idle',
    RUNNING: 'running',
    COMPLETED: 'completed',
    FAILED: 'failed',
    ERROR: 'error',
};

// Chart colors (professional, muted palette)
export const CHART_COLORS = [
    '#2563EB', // blue
    '#7C3AED', // violet
    '#0891B2', // cyan
    '#059669', // emerald
    '#D97706', // amber
    '#DC2626', // red
];

// Health poll interval
export const HEALTH_POLL_MS = 30000;

// Execution poll interval
export const EXECUTION_POLL_MS = 2000;
