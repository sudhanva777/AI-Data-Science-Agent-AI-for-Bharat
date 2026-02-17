import { create } from 'zustand'
import { persist } from 'zustand/middleware'

interface UIState {
    sidebarCollapsed: boolean
    pageTitle: string
    commandPaletteOpen: boolean
    toggleSidebar: () => void
    setPageTitle: (title: string) => void
    openCommandPalette: () => void
    closeCommandPalette: () => void
}

export const useUIStore = create<UIState>()(
    persist(
        (set) => ({
            sidebarCollapsed: false,
            pageTitle: 'Dashboard',
            commandPaletteOpen: false,

            toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
            setPageTitle: (title) => set({ pageTitle: title }),
            openCommandPalette: () => set({ commandPaletteOpen: true }),
            closeCommandPalette: () => set({ commandPaletteOpen: false }),
        }),
        {
            name: 'datamind-ui',
            partialize: (state) => ({ sidebarCollapsed: state.sidebarCollapsed }),
        }
    )
)
