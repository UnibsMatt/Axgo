import { create } from "zustand";
import { persist } from "zustand/middleware";

interface UiState {
  currentProjectId: string | null;
  setCurrentProject: (id: string | null) => void;
  galleryThumbSize: number;
  setGalleryThumbSize: (n: number) => void;
}

export const useUi = create<UiState>()(
  persist(
    (set) => ({
      currentProjectId: null,
      setCurrentProject: (id) => set({ currentProjectId: id }),
      galleryThumbSize: 140,
      setGalleryThumbSize: (n) => set({ galleryThumbSize: n }),
    }),
    { name: "vp.ui" },
  ),
);
