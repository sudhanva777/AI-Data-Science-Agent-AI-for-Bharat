import { useState, useEffect } from 'react';
import { Box, Download, AlertCircle } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import Card, { CardHeader } from '../components/common/Card';
import Badge from '../components/common/Badge';
import Button from '../components/common/Button';
import { getModels, downloadModel } from '../services/api';

export default function Models() {
    const [models, setModels] = useState([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);

    useEffect(() => {
        const fetchModels = async () => {
            try {
                const res = await getModels();
                const data = res.data;
                // API can return { models: [...] } or just [...]
                setModels(Array.isArray(data) ? data : data.models || []);
            } catch (err) {
                if (err.response?.status === 404) {
                    setModels([]);
                } else {
                    setError(err.message);
                }
            } finally {
                setLoading(false);
            }
        };
        fetchModels();
    }, []);

    return (
        <PageContainer
            title="Models"
            subtitle="Trained models library"
        >
            {error && (
                <div className="flex items-center gap-3 px-4 py-3 rounded-lg bg-error-bg border border-error/20 mb-6">
                    <AlertCircle className="w-4 h-4 text-error" />
                    <p className="text-sm text-error">{error}</p>
                </div>
            )}

            {loading ? (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    {[1, 2, 3].map((i) => (
                        <div key={i} className="card p-5">
                            <div className="skeleton h-4 w-32 mb-3" />
                            <div className="skeleton h-3 w-24 mb-2" />
                            <div className="skeleton h-3 w-20" />
                        </div>
                    ))}
                </div>
            ) : models.length === 0 ? (
                <Card>
                    <div className="text-center py-16">
                        <Box className="w-12 h-12 text-text-disabled mx-auto mb-4" />
                        <p className="text-text-tertiary">
                            No trained models found. Run a pipeline to generate one.
                        </p>
                    </div>
                </Card>
            ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    {models.map((model, i) => (
                        <Card key={model.name || i}>
                            <div className="flex items-center gap-3 mb-3">
                                <div className="w-10 h-10 rounded-lg bg-accent-bg flex items-center justify-center">
                                    <Box className="w-5 h-5 text-accent" />
                                </div>
                                <div>
                                    <p className="text-sm font-semibold text-text-primary">
                                        {model.name || model.model_name || `Model ${i + 1}`}
                                    </p>
                                    <p className="text-xs text-text-tertiary">
                                        {model.type || model.model_type || 'Unknown'}
                                    </p>
                                </div>
                            </div>

                            {model.score != null && (
                                <div className="flex items-center justify-between mb-3">
                                    <span className="text-xs text-text-tertiary">Score</span>
                                    <Badge variant="success">
                                        {(model.score * 100).toFixed(1)}%
                                    </Badge>
                                </div>
                            )}

                            {model.path && (
                                <Button
                                    variant="secondary"
                                    icon={Download}
                                    className="w-full text-xs"
                                    onClick={() => window.open(`/api/download?path=${encodeURIComponent(model.path)}`, '_blank')}
                                >
                                    Download
                                </Button>
                            )}
                        </Card>
                    ))}
                </div>
            )}
        </PageContainer>
    );
}
