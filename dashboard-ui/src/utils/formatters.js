/**
 * Format a 0-1 score as a percentage string.
 * @param {number|null} value
 * @param {number} decimals
 * @returns {string}
 */
export function formatScore(value, decimals = 1) {
    if (value == null) return '—';
    return `${(value * 100).toFixed(decimals)}%`;
}

/**
 * Format elapsed seconds as human-readable string.
 * @param {number|null} seconds
 * @returns {string}
 */
export function formatElapsed(seconds) {
    if (seconds == null) return '—';
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    const mins = Math.floor(seconds / 60);
    const secs = Math.round(seconds % 60);
    return `${mins}m ${secs}s`;
}

/**
 * Format file size in bytes to human-readable.
 * @param {number} bytes
 * @returns {string}
 */
export function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * Format ISO date string to locale string.
 * @param {string|null} iso
 * @returns {string}
 */
export function formatDate(iso) {
    if (!iso) return '—';
    return new Date(iso).toLocaleString();
}

/**
 * Extract a display-friendly dataset name from path or filename.
 * @param {string|null} path
 * @returns {string}
 */
export function formatDatasetName(path) {
    if (!path) return '—';
    const parts = path.replace(/\\/g, '/').split('/');
    return parts[parts.length - 1] || path;
}
