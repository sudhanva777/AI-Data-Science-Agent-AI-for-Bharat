import { create } from "zustand";
import { eventBus, EVENTS } from "../system/eventBus";

export const useModelStore = create<any>((set) => {
    eventBus.subscribe(EVENTS.MODEL_UPDATED, (model) =>
        set((s: any) => ({
            models: [model, ...s.models.filter((m: any) => m.name !== model.name)],
        }))
    );
    return { models: [], setModels: (models: any[]) => set({ models }) };
});
