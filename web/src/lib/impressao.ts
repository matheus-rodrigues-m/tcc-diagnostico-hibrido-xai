import { useEffect } from "react";

// Resumo imprimível (7.11). Vale para o botão "Imprimir resumo" e para o Ctrl+P: antes de
// imprimir, a página passa ao tema claro (papel e PDF) e abre os detalhes marcados com
// data-abrir-ao-imprimir (detalhes técnicos, as 13 contribuições, a validação local), que
// registram os números; depois volta como estava. O que não deve ir ao papel tem a classe
// "nao-imprimir" (app.css).
export function useImpressao() {
  useEffect(() => {
    const raiz = document.documentElement;
    let temaAntes: string | undefined;
    let abertos: HTMLDetailsElement[] = [];
    function antes() {
      temaAntes = raiz.dataset.tema;
      raiz.dataset.tema = "claro";
      abertos = [...document.querySelectorAll<HTMLDetailsElement>("details[data-abrir-ao-imprimir]:not([open])")];
      for (const d of abertos) d.open = true;
    }
    function depois() {
      if (temaAntes) raiz.dataset.tema = temaAntes;
      for (const d of abertos) d.open = false;
      abertos = [];
    }
    window.addEventListener("beforeprint", antes);
    window.addEventListener("afterprint", depois);
    return () => {
      window.removeEventListener("beforeprint", antes);
      window.removeEventListener("afterprint", depois);
    };
  }, []);
}

/** Data e hora como no Brasil: "05/12/2026, 23:59". */
export function agora(d = new Date()): string {
  return d.toLocaleString("pt-BR", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit" });
}
