import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Interface da Segunda Leitura (etapa 7.8, D7.15). Em desenvolvimento, /api vai para a API local
// (python -m tcc_diag.web, porta 8000); no uso real, a própria API serve a pasta dist/.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  build: {
    // nada de CDN: tudo (fontes, ícones) vai empacotado em dist/assets
    assetsInlineLimit: 0,
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
    // só os testes de unidade e de tela; os de ponta a ponta (e2e/) rodam no Playwright (7.10)
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
