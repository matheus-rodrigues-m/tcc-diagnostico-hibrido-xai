import { defineConfig } from "@playwright/test";

// Testes de ponta a ponta da interface (etapa 7.10): a ferramenta de verdade (API local + modelos
// + interface compilada em dist/) num navegador de verdade (o Edge instalado). Os modelos rodam
// na CPU, como os resultados esperados de casos_teste/ (scripts/build_test_cases.py, float32).
// Uso: npm run e2e  (compila a interface e sobe o servidor sozinho; Python em .venv da raiz, ou PYTHON)
const PORTA = 8766;
// relativo à raiz do projeto (cwd do servidor, abaixo)
const PYTHON = process.env.PYTHON ?? String.raw`.venv\Scripts\python.exe`;

export default defineConfig({
  testDir: "./e2e",
  timeout: 90_000,
  expect: {
    timeout: 20_000,
    // regressão visual: até 0,2% dos pixels (7.11; com 1%, uma troca de título de alerta passava)
    toHaveScreenshot: { maxDiffPixelRatio: 0.002, animations: "disabled", caret: "hide" },
  },
  // um servidor só, com os modelos na memória: testes em sequência
  workers: 1,
  fullyParallel: false,
  retries: 0,
  reporter: [["list"]],
  snapshotPathTemplate: "{testDir}/prints-referencia/{arg}{ext}",
  use: {
    baseURL: `http://127.0.0.1:${PORTA}`,
    channel: "msedge",
    locale: "pt-BR",
    viewport: { width: 1360, height: 900 },
    trace: "retain-on-failure",
  },
  webServer: {
    command: `"${PYTHON}" -m tcc_diag.web --porta ${PORTA} --sem-navegador --cpu`,
    cwd: "..",
    url: `http://127.0.0.1:${PORTA}/api/status`,
    reuseExistingServer: true,
    timeout: 180_000,
    env: { PYTHONIOENCODING: "utf-8" },
  },
});
