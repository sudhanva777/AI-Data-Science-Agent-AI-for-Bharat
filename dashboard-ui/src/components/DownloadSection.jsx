import { motion } from 'framer-motion';
import { Download, FileDown, FileText, Activity } from 'lucide-react';

const downloadItems = [
    {
        label: 'Download Model',
        desc: 'Trained .pkl bundle',
        icon: FileDown,
        gradient: 'from-indigo-500 to-purple-600',
        defaultFile: 'best_model.pkl',
        downloadKey: 'model',
    },
    {
        label: 'Download Report',
        desc: 'Evaluation report',
        icon: FileText,
        gradient: 'from-emerald-500 to-teal-600',
        defaultFile: 'evaluation_report.json',
        downloadKey: 'report',
    },
    {
        label: 'Download Telemetry',
        desc: 'Execution metrics',
        icon: Activity,
        gradient: 'from-amber-500 to-orange-600',
        defaultFile: 'telemetry.json',
        downloadKey: 'telemetry',
    },
];

export default function DownloadSection({ outputDir, downloads }) {
    const handleDownload = (item) => {
        // Prefer explicit download URL from backend response
        const backendUrl = downloads?.[item.downloadKey];
        if (backendUrl) {
            window.open(backendUrl.startsWith('/') ? `/api${backendUrl}` : backendUrl, '_blank');
            return;
        }

        // Fallback: construct URL from output directory
        if (outputDir) {
            const url = `/api/download?path=${encodeURIComponent(outputDir + '/' + item.defaultFile)}`;
            window.open(url, '_blank');
        }
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.5 }}
            className="glass rounded-2xl p-6 glass-hover transition-all duration-300"
        >
            <div className="flex items-center gap-3 mb-5">
                <div className="w-8 h-8 rounded-lg bg-teal-500/10 flex items-center justify-center">
                    <Download className="w-4 h-4 text-teal-400" />
                </div>
                <h2 className="text-lg font-semibold">Export</h2>
            </div>

            <div className="grid grid-cols-3 gap-3">
                {downloadItems.map((item, i) => {
                    const { label, desc, icon: Icon, gradient } = item;
                    return (
                        <motion.button
                            key={label}
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{ delay: 0.55 + i * 0.08 }}
                            whileHover={{ scale: 1.03, transition: { duration: 0.15 } }}
                            whileTap={{ scale: 0.97 }}
                            onClick={() => handleDownload(item)}
                            className={`relative overflow-hidden rounded-xl p-4 text-left cursor-pointer
              bg-gradient-to-br ${gradient} opacity-90 hover:opacity-100
              transition-opacity duration-200
              shadow-lg hover:shadow-xl`}
                        >
                            <Icon className="w-5 h-5 text-white/90 mb-2" />
                            <p className="text-sm font-semibold text-white">{label}</p>
                            <p className="text-xs text-white/60 mt-0.5">{desc}</p>

                            {/* Shine effect */}
                            <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/5 to-transparent
              -translate-x-full hover:translate-x-full transition-transform duration-700" />
                        </motion.button>
                    );
                })}
            </div>
        </motion.div>
    );
}
