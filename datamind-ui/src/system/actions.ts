import { pipelineApi } from "../api/pipeline.api";
import { sqlApi } from "../api/sql.api";
import { modelsApi } from "../api/models.api";
import { streamManager } from "./streamManager";
import { uiFeedback } from "./uiFeedback";
import { usePipelineStore } from "../stores/usePipelineStore";
import { useAssistantStore } from "../stores/useAssistantStore";

export const actions = {
    async runPipeline(datasetId: string) {
        const { setPipeline, reset } = usePipelineStore.getState();
        reset();
        uiFeedback.showLoading("pipeline");
        try {
            const result = await pipelineApi.run(datasetId);
            setPipeline({ pipelineId: result.id, status: "running" });
            return streamManager.openPipelineStream(result.id);
            // Store auto-updates via eventBus — no manual wiring needed
        } catch (e: any) {
            uiFeedback.toastError(e.message);
        } finally {
            uiFeedback.hideLoading("pipeline");
        }
    },

    async sendAssistantMessage(message: string) {
        const { addMessage, setStreaming } = useAssistantStore.getState();
        addMessage({ role: "user", content: message });
        setStreaming(true);
        return streamManager.openAssistantStream(message);
        // Store auto-appends tokens via eventBus
    },

    async executeSQL(query: string, dataset: string) {
        uiFeedback.showLoading("sql");
        try {
            const result = await sqlApi.execute(query, dataset);
            uiFeedback.toastSuccess("Query executed");
            return result;
        } catch (e: any) {
            uiFeedback.toastError(e.message);
            throw e;
        } finally {
            uiFeedback.hideLoading("sql");
        }
    },

    async trainModel(config: any) {
        uiFeedback.showLoading("model");
        try {
            const model = await modelsApi.train(config);
            uiFeedback.toastSuccess(`${model.name} training started`);
            return model;
        } catch (e: any) {
            uiFeedback.toastError(e.message);
        } finally {
            uiFeedback.hideLoading("model");
        }
    },
};
