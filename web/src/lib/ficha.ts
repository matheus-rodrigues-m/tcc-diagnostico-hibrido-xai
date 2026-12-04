import { formatarNumero } from "./format";
import type { CampoNumero } from "./types";

// Regras da ficha cardíaca: leitura de números com vírgula e checagem de cada campo
// (erro impede o cálculo; aviso = extrapolação, descoberta §10).
export const NAO_INFORMADO = "nao-informado";

export function lerNumero(texto: string): number | null {
  const t = texto.trim().replace(",", ".");
  if (t === "" || !/^-?\d+(\.\d+)?$/.test(t)) return null;
  return Number(t);
}

/** Erro (impede o cálculo) e aviso (o cálculo sai com extrapolação) de um campo numérico. */
export function checarNumero(c: CampoNumero, texto: string): { erro?: string; aviso?: string } {
  const un = c.unidade ? ` ${c.unidade}` : "";
  if (texto.trim() === "") return { erro: "Informe o valor." };
  const v = lerNumero(texto);
  if (v === null) return { erro: "Use só números (vírgula para decimais)." };
  if (v < c.min || v > c.max) {
    return { erro: `Informe um valor entre ${formatarNumero(c.min)} e ${formatarNumero(c.max)}${un}.` };
  }
  const [lo, hi] = c.treino;
  if (v < lo || v > hi) {
    return {
      aviso: `Fora da faixa vista no treino (${formatarNumero(lo, c.passo < 1 ? 1 : 0)}–${formatarNumero(hi, c.passo < 1 ? 1 : 0)}${un}): a estimativa sairá com aviso de extrapolação.`,
    };
  }
  return {};
}
