import { axiosClient, adapters } from "./client";

export const monitoringApi = {
    get: async () =>
        adapters.monitoring((await axiosClient.get("/monitoring")).data),
};
