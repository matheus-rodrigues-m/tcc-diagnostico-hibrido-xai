import { expect, test, type Page } from "@playwright/test";
import { abrir, CASOS, maiuscula } from "./apoio";

// Cada ficha de casos_teste/, preenchida pela tela campo a campo (7.10), conferida com o esperado.
interface CampoApi {
  campo: string;
  tipo: "numero" | "opcoes";
  opcional: boolean;
  opcoes?: { valor: number; rotulo: string }[];
}

async function preencher(page: Page, dados: Record<string, number | null>) {
  const { campos } = (await (await page.request.get("/api/cardiaco/campos")).json()) as { campos: CampoApi[] };
  for (const c of campos) {
    const v = dados[c.campo];
    const alvo = page.locator(`#campo-${c.campo}`);
    if (c.tipo === "numero") {
      if (v !== null && v !== undefined) await alvo.fill(String(v).replace(".", ","));
      continue;
    }
    const rotulo = v === null || v === undefined ? "Não informado" : maiuscula(c.opcoes!.find((o) => o.valor === v)!.rotulo);
    if (v === null || v === undefined) {
      if (!c.opcional) continue; // obrigatório sem valor: fica em branco (caso de erro)
    }
    if ((c.opcoes?.length ?? 0) <= 2 && !c.opcional) {
      await alvo.getByRole("radio", { name: rotulo, exact: true }).click();
    } else {
      await alvo.click();
      await page.getByRole("option", { name: rotulo, exact: true }).click();
    }
  }
}

/** "▼ vasos na fluoroscopia: 0 vasos — diminui o risco" → partes. */
function partes(item: string) {
  const m = /^[▲▼] (.+?): (.+) — (aumenta|diminui) o risco$/.exec(item);
  if (!m) throw new Error(`top-3 em formato inesperado: ${item}`);
  return { rotulo: maiuscula(m[1]), valor: m[2], direcao: m[3] };
}

test.describe("risco cardíaco: casos de teste", () => {
  for (const c of CASOS.cardiaco) {
    test(`${c.id}: ${c.titulo}`, async ({ page }) => {
      const e = c.esperado;
      await abrir(page, "/risco-cardiaco");
      await preencher(page, c.dados);
      await page.getByRole("button", { name: /Calcular risco/ }).click();

      if (e.erro) {
        // ficha incompleta: a tela aponta cada campo obrigatório e não chama o modelo
        const faltam = e.erro.split("; ").length;
        const numericos = page.getByText("Informe o valor.", { exact: true });
        const opcoes = page.getByText("Escolha uma opção.", { exact: true });
        await expect(numericos.first()).toBeVisible();
        expect((await numericos.count()) + (await opcoes.count())).toBe(faltam);
        await expect(page.locator("#zona-resultado")).toHaveCount(0);
        return;
      }

      await expect(page.locator("#zona-resultado")).toBeFocused();
      await expect(
        page.getByText(e.modelo === "completo" ? "Modelo completo, com os 13 dados" : "Modelo reduzido, sem fluoroscopia e cintilografia", { exact: true }),
      ).toBeVisible();
      await expect(page.locator("article").getByText(e.na_tela!, { exact: true }).first()).toBeVisible();
      await expect(page.locator("article").getByText(e.faixa!, { exact: false }).first()).toBeVisible();

      const top3 = page.getByRole("list", { name: "Três maiores contribuições" }).getByRole("listitem");
      await expect(top3).toHaveCount(3);
      for (const [i, item] of (e.top3 ?? []).entries()) {
        const p = partes(item);
        await expect(top3.nth(i)).toContainText(`${p.rotulo}: ${p.valor}`);
        await expect(top3.nth(i)).toContainText(p.direcao);
      }

      const alertas = page.getByRole("list", { name: "Alertas do resultado" });
      for (const a of e.alertas ?? []) await expect(alertas).toContainText(a);
      if ((e.alertas ?? []).length === 0) await expect(alertas).toHaveCount(0);
    });
  }
});

// Usabilidade (pedido do discente nos testes manuais, depois da 7.13)
test.describe("risco cardíaco: ficha", () => {
  async function listas(page: Page) {
    const { campos } = (await (await page.request.get("/api/cardiaco/campos")).json()) as { campos: CampoApi[] };
    return campos.filter((c) => c.tipo === "opcoes" && ((c.opcoes?.length ?? 0) > 2 || c.opcional));
  }

  test("Limpar ficha volta todas as listas ao vazio (antes, a lista mostrava a opção anterior)", async ({ page }) => {
    await abrir(page, "/risco-cardiaco");
    await preencher(page, CASOS.cardiaco[0].dados);
    await page.getByRole("button", { name: /Limpar ficha/ }).click();
    for (const c of await listas(page)) {
      await expect(page.locator(`#campo-${c.campo}`)).toHaveText(c.opcional ? "Não informado" : "Escolha…");
    }
    // refeita a ficha, calcula sem "Escolha uma opção." fantasma
    await preencher(page, CASOS.cardiaco[0].dados);
    await page.getByRole("button", { name: /Calcular risco/ }).click();
    await expect(page.locator("#zona-resultado")).toBeFocused();
    await expect(page.getByText("Escolha uma opção.", { exact: true })).toHaveCount(0);
  });

  test("lista aceita as primeiras letras: com ela fechada ou aberta (e Enter)", async ({ page }) => {
    await abrir(page, "/risco-cardiaco");
    const [c] = await listas(page);
    const rotulos = c.opcoes!.map((o) => maiuscula(o.rotulo));
    // a última opção, pelo menor começo que só ela tem
    const alvo = rotulos[rotulos.length - 1];
    let n = 1;
    while (rotulos.filter((r) => r.toLowerCase().startsWith(alvo.slice(0, n).toLowerCase())).length > 1) n++;
    const lista = page.locator(`#campo-${c.campo}`);

    await lista.focus();
    await page.keyboard.type(alvo.slice(0, n).toLowerCase());
    await expect(lista).toHaveText(alvo);

    await page.getByRole("button", { name: /Limpar ficha/ }).click();
    await expect(page.locator("#campo-age")).toBeFocused(); // o Limpar devolve o foco ao 1º campo
    await lista.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("listbox")).toBeVisible(); // digita com a lista já aberta
    await page.keyboard.type(alvo.slice(0, n).toLowerCase(), { delay: 100 }); // ritmo de digitação humano
    await expect(page.getByRole("option", { name: alvo, exact: true })).toHaveAttribute("data-highlighted", "");
    await page.keyboard.press("Enter");
    await expect(lista).toHaveText(alvo);
  });
});
