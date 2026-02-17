import { create } from "zustand";

export const useDatasetStore = create<any>((set) => ({
    datasets: [],
    selected: null,
    setDatasets: (datasets: any[]) => set({ datasets }),
    selectDataset: (name: string) => set({ selected: name }),
}));
