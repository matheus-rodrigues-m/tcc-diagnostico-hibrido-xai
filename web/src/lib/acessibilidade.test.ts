import { describe, expect, it } from "vitest";
import { aplicarPreferencias, CHAVE_ACESSIBILIDADE, lerPreferencias, PADRAO, TAMANHOS } from "./acessibilidade";
import { teclaDoAtalho } from "./atalhos";
import indexHtml from "../../index.html?raw";

/** Roda o script do index.html (o que aplica as preferências antes da primeira pintura). */
function scriptDoIndex(raiz: HTMLElement) {
  const codigo = /<script>([\s\S]*?)<\/script>/.exec(indexHtml)![1].replace("document.documentElement", "raiz");
  new Function("raiz", "localStorage", codigo)(raiz, localStorage);
}

describe("preferências de acessibilidade (7.9)", () => {
  it("valores estranhos no armazenamento voltam ao padrão, sem travar", () => {
    expect(lerPreferencias()).toEqual(PADRAO);
    localStorage.setItem(CHAVE_ACESSIBILIDADE, "{quebrado");
    expect(lerPreferencias()).toEqual(PADRAO);
    localStorage.setItem(CHAVE_ACESSIBILIDADE, JSON.stringify({ tamanho: 300, contraste: "sim", foco: true }));
    expect(lerPreferencias()).toEqual({ ...PADRAO, foco: true });
  });

  it("o script do index.html aplica exatamente os mesmos atributos que o app", () => {
    const casos = [
      PADRAO,
      { tamanho: 150, contraste: true, movimento: false, espacamento: true, fonte: false, foco: true },
      { tamanho: 200, contraste: false, movimento: true, espacamento: false, fonte: true, foco: false },
    ] as const;
    for (const p of casos) {
      localStorage.setItem(CHAVE_ACESSIBILIDADE, JSON.stringify(p));
      const peloApp = document.createElement("html");
      const peloIndex = document.createElement("html");
      aplicarPreferencias(lerPreferencias(), peloApp);
      scriptDoIndex(peloIndex);
      if (p.tamanho === 100) delete peloApp.dataset.tamanho; // 100% é o padrão do navegador
      expect({ ...peloIndex.dataset }).toEqual({ ...peloApp.dataset, ...(p.tamanho === 100 ? { tamanho: "100" } : {}) });
    }
  });

  it("tamanhos de 100% a 200% (WCAG 1.4.4)", () => {
    expect(TAMANHOS[0]).toBe(100);
    expect(TAMANHOS.at(-1)).toBe(200);
  });
});

describe("atalhos de teclado (7.9)", () => {
  const ev = (code: string, mods: Partial<KeyboardEvent> = {}) =>
    ({ altKey: true, ctrlKey: false, metaKey: false, shiftKey: false, code, ...mods }) as KeyboardEvent;

  it("Alt + número, pela tecla física (fileira de cima ou teclado numérico)", () => {
    expect(teclaDoAtalho(ev("Digit2"))?.destino).toBe("/raio-x");
    expect(teclaDoAtalho(ev("Numpad4"))?.destino).toBe("/modelos");
    expect(teclaDoAtalho(ev("Digit0"))?.destino).toBeNull();
  });

  it("sem Alt, com AltGr (Ctrl+Alt), Shift ou outras teclas, nada acontece", () => {
    expect(teclaDoAtalho(ev("Digit2", { altKey: false }))).toBeNull();
    expect(teclaDoAtalho(ev("Digit2", { ctrlKey: true }))).toBeNull();
    expect(teclaDoAtalho(ev("Digit2", { shiftKey: true }))).toBeNull();
    expect(teclaDoAtalho(ev("Digit5"))).toBeNull();
    expect(teclaDoAtalho(ev("KeyA"))).toBeNull();
  });
});
