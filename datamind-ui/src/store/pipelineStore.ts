import { create } from 'zustand'

interface PipelineState {
    activePipelineId: string | null
    activeDatasetId: string | null
    activeDatasetName: string | null
    setActiveDataset: (id: string, name: string) => void
    setActivePipeline: (id: string) => void
    clearActive: () => void
}

export const usePipelineStore = create<PipelineState>()((set) => ({
    activePipelineId: null,
    activeDatasetId: null,
    activeDatasetName: null,

    setActiveDataset: (id, name) => set({ activeDatasetId: id, activeDatasetName: name }),
    setActivePipeline: (id) => set({ activePipelineId: id }),
    clearActive: () => set({ activePipelineId: null, activeDatasetId: null, activeDatasetName: null }),
}))
