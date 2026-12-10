import { existsSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { abrir, CASOS, CASOS_DIR, maiuscula } from "./apoio";

// Cada caso de casos_teste/resultados_esperados.json, pela tela, como o usuário faria (7.10):
// envia o arquivo, informa a idade, escolhe o hospital, analisa e confere o que aparece com o
// esperado. Teste 1: campo Hospital em "Nenhum"; Teste 2: hospital de demonstração Kermany.
const TESTES = [
  { nome: "Teste 1, sem hospital", hospital: "", chave: "esperado" },
  { nome: "Teste 2, hospital Kermany", hospital: "demo_kermany_b", chave: "esperado_hospital" },
] as const;

test.describe("raio-X: casos de teste", () => {
  for (const c of CASOS.raio_x) for (const t of TESTES) {
    const e = c[t.chave];
    if (t.hospital && e.erro) continue; // erro e recusa vêm antes do hospital: mesmo texto (gerador confere)
    test(`${c.id} (${t.nome}): ${c.objetivo}`, async ({ page }) => {
      const arquivo = `${CASOS_DIR}raio_x/${c.arquivo}`;
      test.skip(!existsSync(arquivo), "radiografia do RSNA: só existe na máquina com os dados (não versionada)");
      await abrir(page, "/raio-x");
      await page.locator("#arquivo").setInputFiles(arquivo);

      if (e.erro) {
        // arquivo inválido: recusado já na leitura, com a mensagem do servidor, sem travar
        await expect(page.getByText("Não foi possível usar este arquivo")).toBeVisible();
        await expect(page.getByText(e.erro)).toBeVisible();
        await expect(page.getByRole("button", { name: /Escolher arquivo/ })).toBeEnabled();
        return;
      }

      await expect(page.getByText(c.arquivo, { exact: true })).toBeVisible();
      await page.getByLabel("Anos", { exact: true }).fill(String(c.idade_anos));
      if (c.idade_meses) await page.getByLabel("Meses (opcional)").fill(String(c.idade_meses));
      if (t.hospital) await page.getByLabel("Hospital").selectOption(t.hospital);
      await page.getByRole("button", { name: /Analisar radiografia/ }).click();

      const titulo = page.locator("#frase-resultado");
      await expect(titulo).toHaveText(maiuscula(e.resultado!));
      await expect(titulo).toBeFocused();

      const alertas = page.getByRole("list", { name: "Alertas do resultado" });
      for (const a of e.alertas ?? []) await expect(alertas).toContainText(a);
      if ((e.alertas ?? []).length === 0) await expect(alertas).toHaveCount(0);

      if (e.status === "inconclusivo") {
        // D7.29: sem probabilidade em destaque; a leitura da rede fica fechada e marcada
        await expect(page.getByText("probabilidade", { exact: true })).toHaveCount(0);
        await page.getByText("Ver a leitura da rede (não validada)").click();
        await expect(page.getByText(`A rede indicou ${e.leitura_da_rede}`, { exact: false })).toBeVisible();
      } else {
        await expect(page.locator("article").getByText(e.na_tela!, { exact: true }).first()).toBeVisible();
      }
      await expect(page.getByText(`limiar ${e.limiar_na_tela}`, { exact: true })).toBeVisible();
      await expect(page.getByText(e.redes_concordam ? "As 3 redes concordam" : /\d das 3 redes discord/)).toBeVisible();

      const notas = page.getByRole("list", { name: "Notas" });
      for (const n of e.notas ?? []) await expect(notas).toContainText(n);

      if (e.mapa === "com evidência") await expect(page.getByTestId("camada-mapa")).toBeAttached();
      if (e.mapa === "nenhuma evidência localizada") {
        await expect(page.getByTestId("camada-mapa")).toHaveCount(0);
        await expect(page.getByText(/Nenhuma evidência localizada/)).toBeVisible();
      }

      await page.getByText("Detalhes técnicos").click();
      await expect(page.getByText(e.dominio === "dentro" ? "dentro do domínio" : "fora do domínio", { exact: false })).toBeVisible();
    });
  }
});

// Perfil do hospital (7.8c.2), com os dois perfis de demonstração instalados
test.describe("raio-X: hospital com validação local", () => {
  const R02 = `${CASOS_DIR}raio_x/R02_pneumonia_bacteriana.jpeg`;

  const R06 = `${CASOS_DIR}raio_x/R06_falso_negativo_desacordo.jpeg`;

  async function analisarCom(page: import("@playwright/test").Page, hospital: string, arquivo = R02, anos = "4") {
    await abrir(page, "/raio-x");
    await page.getByLabel("Hospital").selectOption(hospital);
    await page.locator("#arquivo").setInputFiles(arquivo);
    await expect(page.getByText(arquivo.split("/").pop()!, { exact: true })).toBeVisible();
    await page.getByLabel("Anos", { exact: true }).fill(anos);
    await page.getByRole("button", { name: /Analisar radiografia/ }).click();
    await expect(page.locator("#frase-resultado")).toBeFocused();
  }

  test("perfil 'serve': limiar e probabilidade do hospital", async ({ page }) => {
    await analisarCom(page, "demo_kermany_b");
    await expect(page.locator("#frase-resultado")).toHaveText("Padrão compatível com pneumonia");
    await expect(page.getByText(/Limiar e probabilidade de Hospital de demonstração Kermany/)).toBeVisible();
    await expect(page.getByRole("img", { name: /limiar de decisão em 69%/ })).toBeVisible();
    await expect(page.getByRole("list", { name: "Notas" })).toContainText("pela validação local de");
  });

  test("perfil 'serve': o desacordo das redes continua julgado no limiar do módulo (R06, D7.39)", async ({ page }) => {
    await analisarCom(page, "demo_kermany_b", R06, "3");
    await expect(page.locator("#frase-resultado")).toHaveText("Sem padrão de pneumonia detectado");
    await expect(page.getByText("1 das 3 redes discorda no limiar do módulo")).toBeVisible();
    await expect(page.getByRole("list", { name: "Alertas do resultado" })).toContainText("As 3 redes discordam");
  });

  test("perfil 'não serve': o modelo não roda e nenhuma leitura aparece", async ({ page }) => {
    await analisarCom(page, "demo_vindr_dev");
    await expect(page.locator("#frase-resultado")).toHaveText("Módulo não usado neste hospital: reprovado na validação local");
    await expect(page.getByRole("list", { name: "Alertas do resultado" })).toContainText("Módulo reprovado neste hospital");
    await expect(page.getByText("probabilidade", { exact: true })).toHaveCount(0);
    await expect(page.getByTestId("camada-mapa")).toHaveCount(0);
  });
});

// Usabilidade (pedido do discente nos testes manuais, depois da 7.13)
test("raio-X: Limpar campos tira o arquivo e a idade e mantém o hospital", async ({ page }) => {
  await abrir(page, "/raio-x");
  await page.getByLabel("Hospital").selectOption("demo_kermany_b");
  await page.locator("#arquivo").setInputFiles(`${CASOS_DIR}raio_x/R01_crianca_normal.jpeg`);
  await expect(page.getByText("R01_crianca_normal.jpeg", { exact: true })).toBeVisible();
  await page.getByLabel("Anos", { exact: true }).fill("3");
  await page.getByLabel("Meses (opcional)").fill("4");
  await page.getByRole("button", { name: /Analisar radiografia/ }).click();
  await expect(page.locator("#frase-resultado")).toBeVisible();

  await page.getByRole("button", { name: "Limpar campos" }).click();
  await expect(page.getByRole("button", { name: /Escolher arquivo/ })).toBeFocused();
  await expect(page.getByLabel("Anos", { exact: true })).toHaveValue("");
  await expect(page.getByLabel("Meses (opcional)")).toHaveValue("");
  await expect(page.locator("#frase-resultado")).toHaveCount(0);
  await expect(page.getByLabel("Hospital")).toHaveValue("demo_kermany_b");
});
