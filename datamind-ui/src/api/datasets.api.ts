import { axiosClient } from "./client";

export const datasetsApi = {
    list: async () => (await axiosClient.get("/datasets")).data,
    schema: async (name: string) =>
        (await axiosClient.get(`/datasets/${name}/schema`)).data,
};
