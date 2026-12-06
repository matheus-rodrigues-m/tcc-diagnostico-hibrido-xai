// Números no padrão brasileiro (manual §10). A probabilidade segue D7.21: nunca "0%" nem
// "100%". A mesma regra existe em Python (inference/texts.format_probability), com os mesmos
// casos de teste dos dois lados.

export function formatarProbabilidade(p: number): string {
  if (p < 0.01) return "< 1%";
  if (p > 0.99) return "> 99%";
  return `${Math.floor(p * 100 + 0.5)}%`;
}

const decimais = (n: number) =>
  new Intl.NumberFormat("pt-BR", { minimumFractionDigits: n, maximumFractionDigits: n });

/** Contagem com o substantivo no número certo (7.11): 1 alerta, 2 alertas; com `nenhum`,
 * o zero sai por extenso ("nenhum alerta"), como se fala. */
export function contagem(n: number, singular: string, plural: string, nenhum?: string): string {
  if (n === 0 && nenhum) return nenhum;
  return `${n} ${n === 1 ? singular : plural}`;
}

/** Número com `casas` decimais e vírgula: 0,988 → "0,99". */
export function formatarNumero(x: number, casas = 0): string {
  return decimais(casas).format(x);
}

/** Proporção como porcentagem inteira (métricas dos modelos): 0,8547 → "85%". */
export function formatarPorcento(x: number): string {
  return `${Math.round(x * 100)}%`;
}

/** Trecho "mais distante que …" do domínio de aplicabilidade (7.8b), igual a
 * `xray_service.fmt_comparison`: 1 → "todas as radiografias"; 0,973 → "97,3% das radiografias". */
export function formatarComparacao(p: number): string {
  return p >= 0.9995 ? "todas as radiografias" : `${formatarNumero(p * 100, 1)}% das radiografias`;
}

/** Margem com sinal explícito: +22,31 / −0,64 (o sinal decide o resultado). */
export function formatarMargem(m: number): string {
  const s = formatarNumero(Math.abs(m), 2);
  return m >= 0 ? `+${s}` : `−${s}`;
}

/** "4 anos", "1 ano e 6 meses", "8 meses". */
export function formatarIdade(anos: number, meses = 0): string {
  const a = Math.floor(anos);
  const m = Math.round(meses);
  const pa = a === 1 ? "1 ano" : `${a} anos`;
  const pm = m === 1 ? "1 mês" : `${m} meses`;
  if (a === 0) return pm;
  if (m === 0) return pa;
  return `${pa} e ${pm}`;
}

/** Primeira letra maiúscula (frases do serviço chegam em minúscula). */
export function maiuscula(s: string): string {
  return s ? s.charAt(0).toLocaleUpperCase("pt-BR") + s.slice(1) : s;
}
