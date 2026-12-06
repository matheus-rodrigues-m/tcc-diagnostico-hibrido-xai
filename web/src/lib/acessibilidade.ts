import { useCallback, useState } from "react";

// Preferências de acessibilidade (etapa 7.9; manual de identidade §11). Cada uma vira um atributo
// no <html>, e o CSS (app.css) reage a ele; nada depende de JavaScript depois de aplicado. A
// escolha fica só neste computador (D7.18), como o tema. O index.html aplica o que foi lembrado
// antes da primeira pintura, com a mesma chave e os mesmos atributos (sem "piscar").
export const CHAVE_ACESSIBILIDADE = "sl.acessibilidade";

/** Tamanho do texto em % da raiz (WCAG 1.4.4: até 200% sem perder conteúdo nem função). */
export const TAMANHOS = [100, 125, 150, 175, 200] as const;
export type Tamanho = (typeof TAMANHOS)[number];

export interface Preferencias {
  tamanho: Tamanho;
  /** temas próprios com texto ≥ 7:1 (WCAG 1.4.6), já gerados nos tokens */
  contraste: boolean;
  /** durações a zero e animações paradas, além do `prefers-reduced-motion` do sistema */
  movimento: boolean;
  /** valores do critério 1.4.12: entrelinha 1,5, parágrafo 2×, letras 0,12 em, palavras 0,16 em */
  espacamento: boolean;
  /** Atkinson Hyperlegible Next (Braille Institute), que distingue Il1 e O0 */
  fonte: boolean;
  /** contorno de foco mais largo e com halo (WCAG 2.4.7; 2.4.13 é AAA) */
  foco: boolean;
}

export const PADRAO: Preferencias = {
  tamanho: 100,
  contraste: false,
  movimento: false,
  espacamento: false,
  fonte: false,
  foco: false,
};

/** Atributo do <html> de cada preferência ligada (o tamanho sempre é aplicado). */
export const ATRIBUTOS = {
  contraste: ["contraste", "alto"],
  movimento: ["movimento", "reduzido"],
  espacamento: ["espacamento", "amplo"],
  fonte: ["fonte", "facilitada"],
  foco: ["foco", "reforcado"],
} as const satisfies Record<Exclude<keyof Preferencias, "tamanho">, readonly [string, string]>;

/** Lê o que foi lembrado; qualquer valor estranho volta ao padrão (nunca trava a página). */
export function lerPreferencias(): Preferencias {
  try {
    const bruto = JSON.parse(localStorage.getItem(CHAVE_ACESSIBILIDADE) ?? "{}") as Partial<Preferencias>;
    const p = { ...PADRAO };
    if (TAMANHOS.includes(bruto.tamanho as Tamanho)) p.tamanho = bruto.tamanho as Tamanho;
    for (const k of Object.keys(ATRIBUTOS) as (keyof typeof ATRIBUTOS)[]) {
      if (typeof bruto[k] === "boolean") p[k] = bruto[k];
    }
    return p;
  } catch {
    return { ...PADRAO };
  }
}

export function aplicarPreferencias(p: Preferencias, raiz: HTMLElement = document.documentElement) {
  raiz.dataset.tamanho = String(p.tamanho);
  for (const [k, [atributo, valor]] of Object.entries(ATRIBUTOS) as [keyof typeof ATRIBUTOS, readonly [string, string]][]) {
    if (p[k]) raiz.dataset[atributo] = valor;
    else delete raiz.dataset[atributo];
  }
}

function gravar(p: Preferencias) {
  try {
    localStorage.setItem(CHAVE_ACESSIBILIDADE, JSON.stringify(p));
  } catch {
    // navegação privada ou armazenamento bloqueado: a preferência vale só nesta página
  }
}

export function usePreferencias() {
  const [prefs, setPrefs] = useState<Preferencias>(lerPreferencias);
  const mudar = useCallback((parcial: Partial<Preferencias>) => {
    setPrefs((atual) => {
      const nova = { ...atual, ...parcial };
      aplicarPreferencias(nova);
      gravar(nova);
      return nova;
    });
  }, []);
  const restaurar = useCallback(() => mudar(PADRAO), [mudar]);
  const alterado = (Object.keys(PADRAO) as (keyof Preferencias)[]).some((k) => prefs[k] !== PADRAO[k]);
  return { prefs, mudar, restaurar, alterado };
}
