import type { ReactNode } from "react";
import { useTituloPagina } from "../lib/hooks";

/** Cabeçalho comum das páginas: título (também o da aba) e uma frase do que a página faz. */
export function CabecalhoPagina({ titulo, children }: { titulo: string; children?: ReactNode }) {
  useTituloPagina(titulo);
  return (
    <div className="mb-8 max-w-[65ch]">
      <h1>{titulo}</h1>
      {children && <p className="mt-2 text-texto-secundario">{children}</p>}
    </div>
  );
}
