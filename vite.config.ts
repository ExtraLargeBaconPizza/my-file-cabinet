import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      ignored: [
        "**/data/**",
        "**/backend/**",
        "**/src-tauri/**",
        "**/dist/**",
        "**/bin/**",
        "**/.venv/**",
        "**/__pycache__/**"
      ]
    }
  },
  build: {
    target: "es2020"
  }
});
