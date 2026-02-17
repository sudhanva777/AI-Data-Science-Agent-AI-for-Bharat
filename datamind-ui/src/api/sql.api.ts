import { axiosClient } from "./client";

export const sqlApi = {
    execute: async (query: string, dataset: string) =>
        (await axiosClient.post("/sql/run", { query, dataset })).data,
    // returns { columns, rows, ai_insight }
};
