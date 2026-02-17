import { axiosClient, adapters } from "./client";
import { eventBus } from "../system/eventBus";

export const pipelineApi = {
    run: async (datasetId: string) => {
        const { data } = await axiosClient.post("/pipeline/run", {
            dataset_id: datasetId,
        });
        const result = adapters.pipeline(data);
        eventBus.emit("PIPELINE_STARTED", result);
        return result;
    },
    status: async (id: string) => {
        const { data } = await axiosClient.get(`/pipeline/status/${id}`);
        return adapters.pipeline(data);
    },
};
