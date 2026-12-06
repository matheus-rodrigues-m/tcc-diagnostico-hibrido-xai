import { expect, test } from "@playwright/test";
import { abrir, ESTADOS, violacoesWcag } from "./apoio";

// Acessibilidade automática na suíte (7.10): as mesmas regras da auditoria da 7.9 (axe-core,
// WCAG 2.0/2.1/2.2 A e AA), agora como teste de regressão. Ver docs/acessibilidade/.
const TEMAS = [
  { nome: "escuro", tema: "escuro", a11y: {} },
  { nome: "claro", tema: "claro", a11y: {} },
  { nome: "escuro-alto-contraste", tema: "escuro", a11y: { contraste: true } },
  { nome: "claro-alto-contraste", tema: "claro", a11y: { contraste: true } },
] as const;

for (const t of TEMAS) {
  test.describe(`WCAG 2.2 AA, tema ${t.nome}`, () => {
    for (const e of ESTADOS) {
      test(e.nome, async ({ page }) => {
        await abrir(page, e.caminho, { tema: t.tema, a11y: t.a11y });
        await e.preparo?.(page);
        expect(await violacoesWcag(page)).toEqual([]);
      });
    }
  });
}

test.describe("refluxo e texto grande", () => {
  for (const e of ESTADOS) {
    test(`${e.nome}: 320 px sem rolagem horizontal (1.4.10)`, async ({ page }) => {
      await page.setViewportSize({ width: 320, height: 800 });
      await abrir(page, e.caminho);
      await e.preparo?.(page);
      const sobra = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(sobra).toBe(0);
      expect(await violacoesWcag(page)).toEqual([]);
    });

    test(`${e.nome}: texto a 200% (1.4.4)`, async ({ page }) => {
      await abrir(page, e.caminho, { a11y: { tamanho: 200 } });
      await e.preparo?.(page);
      const sobra = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(sobra).toBe(0);
      expect(await violacoesWcag(page)).toEqual([]);
    });
  }
});

test.describe("teclado", () => {
  for (const caminho of ["/", "/raio-x?exemplo=R02", "/risco-cardiaco?exemplo=C01", "/modelos"]) {
    test(`${caminho}: o Tab percorre tudo e volta, com foco visível e nunca sob a barra`, async ({ page }) => {
      await abrir(page, caminho);
      if (caminho.includes("exemplo")) await page.locator("#frase-resultado, #zona-resultado").first().waitFor();
      await page.locator("body").click({ position: { x: 1, y: 1 } });
      const vistos = new Set<string>();
      const problemas: string[] = [];
      let voltou = false;
      for (let i = 0; i < 200 && !voltou; i++) {
        await page.keyboard.press("Tab");
        const r = await page.evaluate(() => {
          const el = document.activeElement as HTMLElement | null;
          if (!el || el === document.body) return null;
          const b = el.getBoundingClientRect();
          const barra = document.querySelector("header")!.getBoundingClientRect();
          const s = getComputedStyle(el);
          const contorno = (x: Element | null) => !!x && getComputedStyle(x).outlineStyle !== "none";
          const visivel =
            (s.outlineStyle !== "none" && parseFloat(s.outlineWidth) >= 2) ||
            contorno(el.closest("label")) ||
            contorno(el.closest(".entrada")) ||
            s.boxShadow !== "none";
          const sobBarra = s.position !== "fixed" && !el.closest("header") && b.bottom <= barra.bottom + 1;
          const chave = `${el.id || el.tagName}@${Math.round(b.top + scrollY)},${Math.round(b.left)}`;
          return { chave, visivel, sobBarra };
        });
        if (!r) continue;
        if (vistos.has(r.chave) && vistos.size > 3) voltou = true;
        vistos.add(r.chave);
        if (!r.visivel) problemas.push(`sem contorno: ${r.chave}`);
        if (r.sobBarra) problemas.push(`sob a barra: ${r.chave}`);
      }
      expect(voltou, "o Tab deve voltar ao começo (sem armadilha)").toBe(true);
      expect(problemas).toEqual([]);
    });
  }
});
