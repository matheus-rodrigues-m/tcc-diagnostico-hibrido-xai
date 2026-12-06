import { useEffect } from "react";

// Atalhos de teclado (etapa 7.9). Todos usam Alt: a WCAG 2.2 (2.1.4) só exige poder desligar ou
// remapear atalhos de uma tecla só, que atrapalham quem usa reconhecimento de voz; com modificador,
// não disparam por acaso. `event.code` (tecla física) para funcionar em qualquer layout de teclado;
// Ctrl+Alt (AltGr no teclado brasileiro) fica de fora, porque digita caracteres.
export const ATALHOS = [
  { tecla: "1", acao: "Início", destino: "/" },
  { tecla: "2", acao: "Raio-X", destino: "/raio-x" },
  { tecla: "3", acao: "Risco cardíaco", destino: "/risco-cardiaco" },
  { tecla: "4", acao: "Modelos e evidências", destino: "/modelos" },
  { tecla: "0", acao: "Abrir o menu de acessibilidade", destino: null },
] as const;

export function teclaDoAtalho(e: Pick<KeyboardEvent, "altKey" | "ctrlKey" | "metaKey" | "shiftKey" | "code">) {
  if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return null;
  const m = /^(?:Digit|Numpad)([0-4])$/.exec(e.code);
  return m ? (ATALHOS.find((a) => a.tecla === m[1]) ?? null) : null;
}

export function useAtalhos(navegar: (destino: string) => void, abrirMenu: () => void) {
  useEffect(() => {
    function aoTeclar(e: KeyboardEvent) {
      const a = teclaDoAtalho(e);
      if (!a) return;
      e.preventDefault();
      if (a.destino === null) abrirMenu();
      else navegar(a.destino);
    }
    window.addEventListener("keydown", aoTeclar);
    return () => window.removeEventListener("keydown", aoTeclar);
  }, [navegar, abrirMenu]);
}
