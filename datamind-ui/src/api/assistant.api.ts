import { axiosClient } from "./client";

export const assistantApi = {
    send: async (message: string, history: any[] = []) =>
        (await axiosClient.post("/assistant", { message, history })).data,
};
