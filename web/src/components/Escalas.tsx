import { formatarProbabilidade } from "../lib/format";
import type { Zona } from "../lib/types";
import { COR_ZONA } from "../lib/zonas";

const pct = (x: number) => `${Math.min(100, Math.max(0, x * 100))}%`;
const inteiro = (x: number) => `${Math.round(x * 100)}%`;

/** Probabilidade numa escala de 0 a 100% com o limiar marcado (princípio 1 da descoberta). */
export function EscalaProbabilidade({ p, limiar }: { p: number; limiar: number }) {
  const descricao =
    `Probabilidade ${formatarProbabilidade(p)} numa escala de 0 a 100%; ` +
    `limiar de decisão em ${inteiro(limiar)}, ${p >= limiar ? "acima" : "abaixo"} dele.`;
  return (
    <div role="img" aria-label={descricao} className="relative pt-6">
      <div className="relative h-2.5 rounded-pilula border border-borda bg-superficie-realce">
        <div className="absolute inset-y-0 left-0 rounded-pilula bg-texto-secundario" style={{ width: pct(p) }} />
      </div>
      <div className="absolute bottom-3 top-4 w-0.5 bg-texto" style={{ left: pct(limiar) }}>
        <span className="absolute bottom-full left-1/2 mb-0.5 -translate-x-1/2 whitespace-nowrap text-xs text-texto-secundario">
          limiar {inteiro(limiar)}
        </span>
      </div>
      <div className="mt-1.5 flex justify-between text-xs text-texto-terciario" aria-hidden="true">
        <span>0%</span>
        <span>100%</span>
      </div>
    </div>
  );
}

const FAIXAS: { zona: Zona; nome: string; cor: string }[] = [
  { zona: "baixo risco", nome: "Baixo", cor: COR_ZONA["baixo risco"] },
  { zona: "indeterminado", nome: "Indeterminado", cor: COR_ZONA.indeterminado },
  { zona: "alto risco", nome: "Alto", cor: COR_ZONA["alto risco"] },
];

/** Três faixas (zona equívoca, Kuhn p. 254) com os limites e um marcador no valor. */
export function EscalaFaixas({ p, tBaixo, tAlto, zona }: { p: number; tBaixo: number; tAlto: number; zona: Zona }) {
  const larguras = [tBaixo, tAlto - tBaixo, 1 - tAlto];
  const limites = [`< ${inteiro(tBaixo)}`, `${inteiro(tBaixo)}–${inteiro(tAlto)}`, `≥ ${inteiro(tAlto)}`];
  const descricao =
    `Probabilidade ${formatarProbabilidade(p)}: faixa ${FAIXAS.find((f) => f.zona === zona)?.nome.toLowerCase()}. ` +
    `Faixas: baixo abaixo de ${inteiro(tBaixo)}, indeterminado de ${inteiro(tBaixo)} a ${inteiro(tAlto)}, ` +
    `alto a partir de ${inteiro(tAlto)}.`;
  return (
    <div role="img" aria-label={descricao} className="relative pt-6">
      <div className="absolute top-0 grid -translate-x-1/2 justify-items-center" style={{ left: pct(p) }} aria-hidden="true">
        <span className="text-xs font-semibold">{formatarProbabilidade(p)}</span>
        <span className="h-0 w-0 border-x-[6px] border-t-[8px] border-x-transparent border-t-texto" />
      </div>
      <div className="flex h-3 gap-0.5 overflow-hidden rounded-pilula" aria-hidden="true">
        {FAIXAS.map((f, i) => (
          <div key={f.zona} className={`h-full ${f.cor}`} style={{ width: pct(larguras[i]) }} />
        ))}
      </div>
      <div
        className="mt-2 grid gap-0.5 text-xs"
        style={{ gridTemplateColumns: larguras.map((w) => `${Math.max(w, 0.12)}fr`).join(" ") }}
        aria-hidden="true"
      >
        {FAIXAS.map((f, i) => (
          <span
            key={f.zona}
            className={`${i === 2 ? "text-right" : ""} ${f.zona === zona ? "font-semibold text-texto" : "text-texto-secundario"}`}
          >
            {f.nome}
            <br />
            {limites[i]}
          </span>
        ))}
      </div>
    </div>
  );
}
