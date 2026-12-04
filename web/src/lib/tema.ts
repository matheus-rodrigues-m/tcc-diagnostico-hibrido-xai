import { useCallback, useState } from "react";

// Tema escuro por padrão (D7.20); a escolha fica só neste computador (D7.18).
export type Tema = "escuro" | "claro";
export const CHAVE_TEMA = "sl.tema";

export function temaAtual(): Tema {
  return document.documentElement.dataset.tema === "claro" ? "claro" : "escuro";
}

export function aplicarTema(tema: Tema) {
  document.documentElement.dataset.tema = tema;
  try {
    localStorage.setItem(CHAVE_TEMA, tema);
  } catch {
    // navegação privada ou armazenamento bloqueado: o tema vale só nesta sessão
  }
}

export function useTema() {
  const [tema, setTema] = useState<Tema>(temaAtual);
  const alternar = useCallback(() => {
    const novo: Tema = temaAtual() === "escuro" ? "claro" : "escuro";
    aplicarTema(novo);
    setTema(novo);
  }, []);
  return { tema, alternar };
}
