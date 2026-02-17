import { axiosClient, adapters } from "./client";
import { eventBus } from "../system/eventBus";

export const modelsApi = {
    list: async () => (await axiosClient.get("/models")).data.map(adapters.model),
    train: async (config: any) => {
        const model = adapters.model(
            (await axiosClient.post("/models/train", config)).data
        );
        eventBus.emit("MODEL_UPDATED", model);
        return model;
    },
};
