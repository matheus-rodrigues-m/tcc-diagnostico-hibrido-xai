import { expect, test } from "@playwright/test";
import { abrir, ESTADOS } from "./apoio";

// Sem internet (7.11, D7.37): a interface não pede nada fora do próprio computador. Qualquer
// pedido a outro endereço é bloqueado e anotado; o teste exige zero.
test("nenhuma tela faz pedido fora do computador", async ({ page }) => {
  const fora: string[] = [];
  await page.route("**/*", (route) => {
    const u = new URL(route.request().url());
    if (["127.0.0.1", "localhost"].includes(u.hostname) || u.protocol === "data:" || u.protocol === "blob:") {
      return route.continue();
    }
    fora.push(u.href);
    return route.abort();
  });
  for (const e of ESTADOS) {
    await abrir(page, e.caminho);
    await e.preparo?.(page);
  }
  expect(fora).toEqual([]);
});
