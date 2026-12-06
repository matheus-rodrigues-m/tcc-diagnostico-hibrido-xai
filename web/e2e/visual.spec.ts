import { expect, test } from "@playwright/test";
import { abrir, ESTADOS } from "./apoio";

// Regressão visual (7.10): cada tela é comparada com a captura de referência em
// e2e/prints-referencia/ (Edge no Windows, servidor real, modelos na CPU). Uma mudança visual
// intencional se aceita com `npm run e2e:atualizar-prints`, revisando as imagens novas.
// Só radiografias públicas do Kermany (CC BY 4.0) aparecem nas capturas.
const VARIANTES = [
  { sufixo: "escuro", tema: "escuro", a11y: {}, largura: 1360 },
  { sufixo: "claro", tema: "claro", a11y: {}, largura: 1360 },
] as const;

for (const v of VARIANTES) {
  for (const e of ESTADOS) {
    test(`${e.nome} (${v.sufixo})`, async ({ page }) => {
      await page.setViewportSize({ width: v.largura, height: 900 });
      await abrir(page, e.caminho, { tema: v.tema, a11y: v.a11y });
      await e.preparo?.(page);
      await expect(page).toHaveScreenshot(`${e.nome}-${v.sufixo}.png`, { fullPage: true });
    });
  }
}

const CELULAR = ["inicio", "raio-x-R02", "risco-C01", "menu-acessibilidade"];
for (const e of ESTADOS.filter((x) => CELULAR.includes(x.nome))) {
  test(`${e.nome} (celular)`, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await abrir(page, e.caminho);
    await e.preparo?.(page);
    await expect(page).toHaveScreenshot(`${e.nome}-celular.png`, { fullPage: true });
  });
}

test("raio-x-R02 com texto a 200% e alto contraste", async ({ page }) => {
  await abrir(page, "/raio-x?exemplo=R02", { a11y: { tamanho: 200, contraste: true } });
  await page.locator("#frase-resultado").waitFor();
  await expect(page).toHaveScreenshot("raio-x-R02-200-alto-contraste.png", { fullPage: true });
});
