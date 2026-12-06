import { describe, expect, it } from "vitest";
import { contagem, formatarComparacao, formatarIdade, formatarMargem, formatarNumero, formatarProbabilidade, maiuscula } from "./format";

describe("formatarProbabilidade (D7.21: nunca 0% nem 100%)", () => {
  // os mesmos casos de tests/test_web_api.py::test_probability_is_never_shown_as_certain
  it.each([
    [0.0, "< 1%"],
    [0.0099, "< 1%"],
    [0.01, "1%"],
    [0.382, "38%"],
    [0.385, "39%"],
    [0.5, "50%"],
    [0.99, "99%"],
    [0.9901, "> 99%"],
    [1.0, "> 99%"],
  ])("%s → %s", (p, esperado) => {
    expect(formatarProbabilidade(p)).toBe(esperado);
  });
});

describe("números no padrão brasileiro", () => {
  it("usa vírgula decimal", () => {
    expect(formatarNumero(0.98788, 2)).toBe("0,99");
    expect(formatarNumero(2.3, 1)).toBe("2,3");
  });
  it("comparação do domínio igual à do serviço (xray_service.fmt_comparison)", () => {
    expect(formatarComparacao(1)).toBe("todas as radiografias");
    expect(formatarComparacao(0.973)).toBe("97,3% das radiografias");
  });
  it("margem com sinal explícito", () => {
    expect(formatarMargem(22.306)).toBe("+22,31");
    expect(formatarMargem(-0.6365)).toBe("−0,64");
  });
  it("idade por extenso", () => {
    expect(formatarIdade(4)).toBe("4 anos");
    expect(formatarIdade(1, 6)).toBe("1 ano e 6 meses");
    expect(formatarIdade(0, 8)).toBe("8 meses");
    expect(formatarIdade(0, 1)).toBe("1 mês");
  });
  it("primeira letra maiúscula", () => {
    expect(maiuscula("padrão compatível com pneumonia")).toBe("Padrão compatível com pneumonia");
    expect(maiuscula("")).toBe("");
  });
});

describe("contagem (7.11: sem plural com \"(s)\")", () => {
  it.each([
    [0, "0 alertas"],
    [1, "1 alerta"],
    [2, "2 alertas"],
  ])("%d → %s", (n, esperado) => expect(contagem(n, "alerta", "alertas")).toBe(esperado));
  it("zero por extenso, quando pedido", () => expect(contagem(0, "alerta", "alertas", "nenhum alerta")).toBe("nenhum alerta"));
});
