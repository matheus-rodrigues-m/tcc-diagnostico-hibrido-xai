// Prints e resumos em PDF da versão 1.0 (docs/versao_1_0/), pela tela real, como os da beta
// (Playwright + Edge, 1.440 px de largura, página inteira). Chamado por prints_versao_1_0.py,
// que sobe o servidor; sozinho: node scripts/prints_versao_1_0.mjs <saída> <casos_teste> [porta]
// [escala] [telas] [tema]: escala 2 = o dobro de pixels (figuras do texto a 300 dpi, etapa 8.2); telas =
// prefixos separados por vírgula (ex.: 04,14); com telas, só essas e sem os resumos em PDF;
// tema = escuro (padrão da ferramenta) ou claro (figuras para impressão em fundo branco)
import { createRequire } from "node:module";

// o Playwright vem das dependências da interface (web/node_modules)
const { chromium } = createRequire(new URL("../web/package.json", import.meta.url))("@playwright/test");
const [out, casos, porta = "8765", escala = "1", filtro = "", tema = "escuro"] = process.argv.slice(2);
if (!["escuro", "claro"].includes(tema)) throw new Error(`tema inválido: ${tema}`);
const so = filtro ? filtro.split(",") : null;
const BASE = `http://127.0.0.1:${porta}`;

const envia = (arq, anos, meses = 0) => async (p) => {
  await p.locator("#arquivo").setInputFiles(`${casos}/raio_x/${arq}`);
  if (["R17", "R19", "R23"].some((r) => arq.startsWith(r))) {
    await p.getByText("Não foi possível usar este arquivo").waitFor(); // recusado já na leitura
    return;
  }
  await p.getByText(arq, { exact: true }).waitFor();
  await p.getByLabel("Anos", { exact: true }).fill(String(anos));
  if (meses) await p.getByLabel("Meses (opcional)").fill(String(meses));
  await p.getByRole("button", { name: /Analisar radiografia/ }).click();
  await p.locator("#frase-resultado").waitFor();
};

// nome, caminho, preparo, largura (os números seguem os da beta, docs/versao_beta_streamlit/)
const TELAS = [
  ["01_inicio", "/", null],
  ["02_raio_x_vazio", "/raio-x", null],
  ["03_raio_x_normal", "/raio-x", envia("R01_crianca_normal.jpeg", 3)],
  ["04_raio_x_pneumonia", "/raio-x", envia("R02_pneumonia_bacteriana.jpeg", 4)],
  ["05_raio_x_falso_positivo_nota", "/raio-x", async (p) => {
    await envia("R04_falso_positivo_imagem_larga.jpeg", 3)(p);
    await p.getByText("Ver a leitura da rede (não validada)").click();
  }],
  ["06_raio_x_desacordo", "/raio-x", envia("R06_falso_negativo_desacordo.jpeg", 3)],
  ["07_raio_x_adulto", "/raio-x", envia("R11_crianca_com_idade_de_adulto.jpeg", 45)],
  ["08_raio_x_idade_fora", "/raio-x", envia("R09_crianca_normal_6_meses.jpeg", 0, 6)],
  ["09_raio_x_tomografia", "/raio-x", envia("R17_tomografia_sintetica.dcm", 4)],
  ["10_raio_x_erro_arquivo", "/raio-x", envia("R19_nao_e_imagem.png", 3)],
  ["11_raio_x_detalhes", "/raio-x", async (p) => {
    await envia("R02_pneumonia_bacteriana.jpeg", 4)(p);
    await p.getByText("Detalhes técnicos").click();
  }],
  ["12_cardiaco_vazio", "/risco-cardiaco", null],
  ["13_cardiaco_erro_em_branco", "/risco-cardiaco", async (p) => {
    await p.getByRole("button", { name: /Calcular risco/ }).click();
    await p.getByText("Informe o valor.").first().waitFor();
  }],
  ["14_cardiaco_resultado", "/risco-cardiaco?exemplo=C01", (p) => p.locator("#zona-resultado").waitFor()],
  ["15_cardiaco_contribuicoes", "/risco-cardiaco?exemplo=C01", async (p) => {
    await p.locator("#zona-resultado").waitFor();
    await p.getByText("Ver as 13 contribuições").click();
  }],
  ["16_modelos_ficha_pediatrico", "/modelos", async (p) => {
    await p.getByRole("tab").first().waitFor();
    await p.getByRole("tabpanel").getByText("Model card", { exact: false }).first().waitFor();
  }],
  ["17_modelos_explicacoes", "/modelos#fichas", async (p) => {
    await p.getByRole("tab").first().waitFor();
    await p.getByText("SHAP", { exact: false }).first().scrollIntoViewIfNeeded();
  }],
  ["18_celular_inicio", "/", null, 390],
  ["19_novo_hospital_validado", "/raio-x", async (p) => {
    await p.getByLabel("Hospital").selectOption("demo_kermany_b");
    await envia("R02_pneumonia_bacteriana.jpeg", 4)(p);
  }],
  ["20_novo_menu_acessibilidade", "/", async (p) => {
    await p.getByRole("button", { name: "Acessibilidade" }).click();
    await p.getByRole("dialog", { name: "Acessibilidade" }).waitFor();
  }],
  ["21_novo_foto_recusada", "/raio-x", envia("R23_veiculo_sintetico.png", 4)],
];

const prontos = (p) =>
  p.getByRole("button", { name: /Estado dos modelos: Modelos prontos/ }).waitFor({ timeout: 120_000 });

const browser = await chromium.launch({ channel: "msedge" });
for (const [nome, caminho, preparo, largura = 1440] of TELAS) {
  if (so && !so.some((p) => nome.startsWith(p))) continue;
  const ctx = await browser.newContext({
    viewport: { width: largura, height: largura > 500 ? 1000 : 844 },
    deviceScaleFactor: Number(escala),
  });
  // o index.html aplica o tema guardado antes do primeiro desenho (mesma chave da ferramenta)
  await ctx.addInitScript((t) => localStorage.setItem("sl.tema", t), tema);
  const p = await ctx.newPage();
  await p.goto(BASE + caminho);
  await prontos(p);
  const aplicado = await p.evaluate(() => document.documentElement.dataset.tema);
  if (aplicado !== tema) throw new Error(`tema pedido ${tema}, aplicado ${aplicado}`);
  if (preparo) await preparo(p);
  await p.waitForTimeout(400); // fim das transições
  // o menu de acessibilidade é uma janela sobre a página: só a área visível
  await p.screenshot({ path: `${out}/${nome}.png`, fullPage: !nome.startsWith("20") });
  await ctx.close();
  console.log(nome);
}

// resumos impressos, como o botão "Imprimir resumo" (window.print) os gera
for (const [nome, caminho, alvo] of so ? [] : [
  ["resumo_raio_x", "/raio-x?exemplo=R02", "#frase-resultado"],
  ["resumo_cardiaco", "/risco-cardiaco?exemplo=C01", "#zona-resultado"],
]) {
  const ctx = await browser.newContext({ viewport: { width: 1360, height: 900 } });
  const p = await ctx.newPage();
  await p.goto(BASE + caminho);
  await prontos(p);
  await p.locator(alvo).waitFor();
  await p.evaluate(() => window.dispatchEvent(new Event("beforeprint")));
  await p.emulateMedia({ media: "print" });
  await p.pdf({ path: `${out}/${nome}.pdf`, format: "A4", printBackground: true });
  await ctx.close();
  console.log(nome);
}
await browser.close();
