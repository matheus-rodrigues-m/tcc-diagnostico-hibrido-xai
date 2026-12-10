import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { expect, type Page } from "@playwright/test";

// Apoio aos testes de ponta a ponta (7.10): caminhos, casos de casos_teste/ e axe-core.
export const RAIZ = fileURLToPath(new URL("../../", import.meta.url));
export const CASOS_DIR = `${RAIZ}casos_teste/`;

export interface CasoRaioX {
  id: string;
  arquivo: string;
  idade_anos: number;
  idade_meses: number;
  objetivo: string;
  local: boolean;
  esperado: EsperadoRaioX;
  esperado_hospital: EsperadoRaioX; // com o hospital de demonstração Kermany escolhido
}

export interface EsperadoRaioX {
  erro?: string;
  status?: "positivo" | "negativo" | "inconclusivo";
  resultado?: string;
  leitura_da_rede?: string;
  dominio?: "dentro" | "fora";
  na_tela?: string;
  redes_concordam?: boolean;
  mapa?: "com evidência" | "nenhuma evidência localizada";
  alertas?: string[];
  notas?: string[];
  limiar_na_tela?: string;
}

export interface CasoCardiaco {
  id: string;
  titulo: string;
  dados: Record<string, number | null>;
  objetivo: string;
  esperado: {
    erro?: string;
    modelo?: "completo" | "reduzido";
    na_tela?: string;
    faixa?: string;
    top3?: string[];
    alertas?: string[];
  };
}

export const CASOS = JSON.parse(readFileSync(`${CASOS_DIR}resultados_esperados.json`, "utf-8")) as {
  raio_x: CasoRaioX[];
  cardiaco: CasoCardiaco[];
};

/** Primeira letra maiúscula, como a interface mostra o resultado. */
export const maiuscula = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** Abre uma página com tema e preferências de acessibilidade e espera os modelos ficarem prontos. */
export async function abrir(
  page: Page,
  caminho: string,
  { tema = "escuro", a11y = {} }: { tema?: "escuro" | "claro"; a11y?: Record<string, unknown> } = {},
) {
  await page.addInitScript(
    ([t, a]) => {
      localStorage.setItem("sl.tema", t as string);
      localStorage.setItem("sl.acessibilidade", JSON.stringify(a));
    },
    [tema, a11y] as const,
  );
  await page.goto(caminho);
  await expect(page.getByRole("button", { name: /Estado dos modelos: Modelos prontos/ })).toBeVisible({
    timeout: 150_000,
  });
  await page.evaluate(() => document.fonts.ready);
}

const AXE = readFileSync(createRequire(import.meta.url).resolve("axe-core/axe.min.js"), "utf-8");
export const TAGS_WCAG = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

/** Violações das regras WCAG 2.0/2.1/2.2 A e AA do axe-core na página como está. */
export async function violacoesWcag(page: Page): Promise<{ id: string; alvos: string[] }[]> {
  await page.addScriptTag({ content: AXE });
  return page.evaluate(async (tags) => {
    const w = window as unknown as { axe: { run: (d: Document, o: object) => Promise<{ violations: { id: string; nodes: { target: string[] }[] }[] }> } };
    const r = await w.axe.run(document, { runOnly: { type: "tag", values: tags } });
    return r.violations.map((v) => ({ id: v.id, alvos: v.nodes.map((n) => n.target.join(" ")) }));
  }, TAGS_WCAG);
}

/** Estados de tela usados pela acessibilidade e pela regressão visual. */
export const ESTADOS: { nome: string; caminho: string; preparo?: (page: Page) => Promise<void> }[] = [
  { nome: "inicio", caminho: "/" },
  { nome: "raio-x-vazio", caminho: "/raio-x" },
  { nome: "raio-x-R02", caminho: "/raio-x?exemplo=R02", preparo: async (p) => p.locator("#frase-resultado").waitFor() },
  {
    nome: "raio-x-R04-inconclusivo",
    caminho: "/raio-x?exemplo=R04",
    preparo: async (p) => {
      await p.locator("#frase-resultado").waitFor();
      await p.getByText("Ver a leitura da rede (não validada)").click();
      await p.getByText("Detalhes técnicos").click();
    },
  },
  {
    nome: "raio-x-hospital-reprovado",
    caminho: "/raio-x",
    preparo: async (p) => {
      await p.getByLabel("Hospital").selectOption("demo_vindr_dev");
      await p.locator("#arquivo").setInputFiles(`${CASOS_DIR}raio_x/R02_pneumonia_bacteriana.jpeg`);
      await p.getByText("R02_pneumonia_bacteriana.jpeg", { exact: true }).waitFor();
      await p.getByLabel("Anos", { exact: true }).fill("4");
      await p.getByRole("button", { name: /Analisar radiografia/ }).click();
      await p.locator("#frase-resultado").waitFor();
    },
  },
  { nome: "risco-vazio", caminho: "/risco-cardiaco" },
  { nome: "risco-C01", caminho: "/risco-cardiaco?exemplo=C01", preparo: async (p) => p.locator("#zona-resultado").waitFor() },
  {
    nome: "modelos",
    caminho: "/modelos",
    // 7.11: espera a ficha e todas as figuras, senão a altura da página varia entre execuções
    preparo: async (p) => {
      await p.getByRole("tabpanel").getByRole("heading", { name: /Model card/ }).waitFor();
      // figuras com carregamento preguiçoso fora da tela não carregariam nunca: pede todas agora
      await p.evaluate(() => document.querySelectorAll<HTMLImageElement>("img[loading=lazy]").forEach((i) => (i.loading = "eager")));
      await p.waitForFunction(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0));
    },
  },
  {
    nome: "menu-acessibilidade",
    caminho: "/",
    preparo: async (p) => {
      await p.getByRole("button", { name: "Acessibilidade" }).click();
      await p.getByRole("dialog", { name: "Acessibilidade" }).waitFor();
    },
  },
];
