import { maiuscula } from "../lib/format";
import type { Contribuicao } from "../lib/types";

/** Contribuições SHAP em barras divergentes a partir do zero (D3.8, D7.9). A direção também
 *  está no texto (▲ aumenta / ▼ diminui), nunca só na cor. `escala` = maior |log-odds| entre
 *  todas as contribuições, para o top-3 e a lista completa usarem a mesma régua. */
export function Contribuicoes({ itens, escala, rotulo }: { itens: Contribuicao[]; escala: number; rotulo: string }) {
  return (
    <ul className="grid gap-2" aria-label={rotulo}>
      {itens.map((c) => {
        const largura = `${(Math.abs(c.logodds) / (escala || 1)) * 50}%`;
        const aumenta = c.direction === "aumenta";
        return (
          <li key={c.feature} className="grid grid-cols-[1fr_5.5rem] items-center gap-x-3 gap-y-1 text-sm">
            <span className="col-span-2 min-w-0">
              <span className="font-medium">{maiuscula(c.label)}</span>
              <span className="text-texto-secundario">: {c.value}</span>
            </span>
            <span className="relative h-4" aria-hidden="true">
              <span className="absolute inset-y-[-3px] left-1/2 w-px bg-viz-eixo" />
              <span
                className={`absolute inset-y-0.5 ${aumenta ? "left-1/2 rounded-r bg-viz-aumenta" : "right-1/2 rounded-l bg-viz-diminui"}`}
                style={{ width: largura }}
              />
            </span>
            <span className="text-right text-xs text-texto-secundario">
              <span aria-hidden="true">{aumenta ? "▲ " : "▼ "}</span>
              {aumenta ? "aumenta" : "diminui"}
              <span className="sr-only"> o risco</span>
            </span>
          </li>
        );
      })}
    </ul>
  );
}
