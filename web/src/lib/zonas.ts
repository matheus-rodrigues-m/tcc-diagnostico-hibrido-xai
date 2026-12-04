import type { Zona } from "./types";

// Faixas do risco cardíaco (etapa 2.4; Kuhn p. 254): azul · âmbar · vermelho (D7.21).
export const COR_ZONA: Record<Zona, string> = {
  "baixo risco": "bg-zona-baixo",
  indeterminado: "bg-zona-indeterminado",
  "alto risco": "bg-zona-alto",
};

export const TITULO_ZONA: Record<Zona, string> = {
  "baixo risco": "Baixo risco",
  indeterminado: "Risco indeterminado",
  "alto risco": "Alto risco",
};
