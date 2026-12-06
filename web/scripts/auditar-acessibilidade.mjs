// Auditoria de acessibilidade da interface real (etapa 7.9): WCAG 2.2 A/AA pelo axe-core em cada
// página e estado, nos 4 temas, com texto a 100% e 200%; refluxo a 320 px (1.4.10); espaçamento
// do 1.4.12; e uma passada só com o teclado (foco visível, foco sob a barra fixa, armadilha).
// Uso, com a ferramenta aberta (python -m tcc_diag.web):
//   npm run auditar -- [endereço, padrão http://localhost:8000]
// Usa o Edge instalado (channel "msedge"). Grava reports/metrics/79_auditoria_acessibilidade.json.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { chromium } from "playwright-core";

const BASE = process.argv[2] ?? "http://localhost:8000";
const RAIZ = new URL("../../", import.meta.url);
const SAIDA = new URL("reports/metrics/79_auditoria_acessibilidade.json", RAIZ);
const EXEMPLO = new URL("casos_teste/raio_x/R02_pneumonia_bacteriana.jpeg", RAIZ);
const axe = readFileSync(createRequire(import.meta.url).resolve("axe-core/axe.min.js"), "utf-8");
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

const resultado = async (p) => p.locator("#frase-resultado").waitFor();
const ESTADOS = [
  ["início", "/", null],
  ["raio-x vazio", "/raio-x", null],
  ["raio-x resultado", "/raio-x?exemplo=R02", resultado],
  ["raio-x inconclusivo aberto", "/raio-x?exemplo=R04", async (p) => {
    await resultado(p);
    await p.getByText("Ver a leitura da rede (não validada)").click();
    await p.getByText("Detalhes técnicos").click();
  }],
  ["raio-x hospital reprovado", "/raio-x", async (p) => {
    await p.getByLabel("Hospital").selectOption("demo_vindr_dev");
    await p.locator("#arquivo").setInputFiles(decodeURIComponent(EXEMPLO.pathname).replace(/^\/(\w:)/, "$1"));
    await p.getByText("R02_pneumonia_bacteriana.jpeg").waitFor();
    await p.getByLabel("Anos").fill("4");
    await p.getByRole("button", { name: /Analisar radiografia/ }).click();
    await resultado(p);
  }],
  ["risco cardíaco vazio", "/risco-cardiaco", null],
  ["risco cardíaco resultado", "/risco-cardiaco?exemplo=C01", async (p) => p.getByText("probabilidade", { exact: false }).first().waitFor()],
  ["modelos", "/modelos", async (p) => p.getByRole("heading", { level: 2 }).first().waitFor()],
  ["menu de acessibilidade", "/", async (p) => {
    await p.getByRole("button", { name: "Acessibilidade" }).click();
    await p.getByRole("dialog", { name: "Acessibilidade" }).waitFor();
  }],
];
const CONFIGS = [
  ...[["escuro", false], ["claro", false], ["escuro", true], ["claro", true]].map(([tema, contraste]) => ({ tema, contraste, tamanho: 100, largura: 1360 })),
  { tema: "escuro", contraste: false, tamanho: 200, largura: 1360 },
  { tema: "claro", contraste: false, tamanho: 200, largura: 1360 },
  { tema: "escuro", contraste: false, tamanho: 100, largura: 320, nota: "1.4.10 refluxo" },
  { tema: "escuro", contraste: false, tamanho: 100, largura: 1360, espacamento: true, nota: "1.4.12" },
  { tema: "escuro", contraste: false, tamanho: 200, largura: 390, nota: "além da WCAG: celular com texto a 200% (195 px equivalentes)" },
];

const browser = await chromium.launch({ channel: "msedge" });
async function pagina(largura, prefs, tema = "escuro") {
  const ctx = await browser.newContext({ viewport: { width: largura, height: 900 } });
  await ctx.addInitScript(([t, a]) => {
    localStorage.setItem("sl.tema", t);
    localStorage.setItem("sl.acessibilidade", JSON.stringify(a));
  }, [tema, prefs]);
  const p = await ctx.newPage();
  const erros = [];
  p.on("console", (m) => m.type() === "error" && erros.push(m.text()));
  return { ctx, p, erros };
}

const axeOut = [];
for (const c of CONFIGS) {
  for (const [estado, caminho, preparo] of ESTADOS) {
    const { ctx, p, erros } = await pagina(c.largura, { tamanho: c.tamanho, contraste: c.contraste, espacamento: !!c.espacamento }, c.tema);
    await p.goto(BASE + caminho);
    await p.getByRole("button", { name: /Estado dos modelos: Modelos prontos/ }).waitFor();
    if (preparo) await preparo(p);
    await p.waitForTimeout(300);
    await p.addScriptTag({ content: axe });
    const r = await p.evaluate(async (tags) => {
      const o = await window.axe.run(document, { runOnly: { type: "tag", values: tags } });
      return { violacoes: o.violations.map((v) => ({ id: v.id, impacto: v.impact, n: v.nodes.length })),
        revisao_manual: o.incomplete.map((v) => v.id), regras_aprovadas: o.passes.length };
    }, TAGS);
    const rolagem = await p.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    axeOut.push({ estado, ...c, ...r, rolagem_horizontal_px: rolagem, erros_console: erros.length });
    await ctx.close();
  }
}

// teclado: Tab até voltar ao começo, em computador, celular e com foco reforçado
const tecladoOut = [];
for (const [largura, foco] of [[1360, false], [390, false], [1360, true]]) {
  for (const caminho of ["/", "/raio-x?exemplo=R02", "/risco-cardiaco?exemplo=C01", "/modelos"]) {
    const { ctx, p } = await pagina(largura, { foco });
    await p.goto(BASE + caminho);
    await p.getByRole("button", { name: /Estado dos modelos: Modelos prontos/ }).waitFor();
    await p.waitForTimeout(1200);
    await p.locator("body").click({ position: { x: 1, y: 1 } }).catch(() => {});
    const vistos = new Set(); const problemas = []; let ciclo = false;
    for (let i = 0; i < 200; i++) {
      await p.keyboard.press("Tab");
      const r = await p.evaluate(() => {
        const el = document.activeElement;
        if (!el || el === document.body) return null;
        const b = el.getBoundingClientRect();
        const cab = document.querySelector("header").getBoundingClientRect();
        const s = getComputedStyle(el);
        const contorno = (x) => x && getComputedStyle(x).outlineStyle !== "none";
        const visivel = (s.outlineStyle !== "none" && parseFloat(s.outlineWidth) >= 2) || contorno(el.closest("label"))
          || contorno(el.closest(".entrada")) || s.boxShadow !== "none";
        const sobBarra = s.position !== "fixed" && !el.closest("header") && b.bottom <= cab.bottom + 1;
        const chave = `${el.id || el.tagName}:${(el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 40)}@${Math.round(b.top + scrollY)},${Math.round(b.left)}`;
        return { chave, visivel, sobBarra };
      });
      if (!r) continue;
      if (vistos.has(r.chave) && vistos.size > 3) { ciclo = true; break; }
      vistos.add(r.chave);
      if (!r.visivel) problemas.push(`sem contorno: ${r.chave}`);
      if (r.sobBarra) problemas.push(`sob a barra: ${r.chave}`);
    }
    tecladoOut.push({ caminho, largura, foco_reforcado: foco, focaveis: vistos.size, volta_ao_inicio: ciclo, problemas });
    await ctx.close();
  }
}
await browser.close();

const dentroDaWcag = axeOut.filter((r) => !r.nota?.startsWith("além"));
const resumo = {
  etapa: "7.9", criado_em: new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 19),
  endereco: BASE, tags_axe: TAGS,
  verificacoes_axe: axeOut.length,
  com_violacao: axeOut.filter((r) => r.violacoes.length).length,
  com_rolagem_horizontal_dentro_da_wcag: dentroDaWcag.filter((r) => r.rolagem_horizontal_px > 0).length,
  com_rolagem_horizontal_alem_da_wcag: axeOut.filter((r) => r.nota?.startsWith("além") && r.rolagem_horizontal_px > 0).length,
  erros_de_console: axeOut.reduce((s, r) => s + r.erros_console, 0),
  teclado_paginas: tecladoOut.length,
  teclado_com_problema: tecladoOut.filter((r) => r.problemas.length || !r.volta_ao_inicio).length,
};
writeFileSync(SAIDA, JSON.stringify({ ...resumo, axe: axeOut, teclado: tecladoOut }, null, 1) + "\n");
console.log(resumo);
