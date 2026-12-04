import { describe, expect, it } from "vitest";
import campos from "../test/dados/campos.json";
import { checarNumero, lerNumero } from "./ficha";
import type { CampoNumero, Campos } from "./types";

const campo = (k: string) => (campos as Campos).campos.find((c) => c.campo === k) as CampoNumero;

describe("ficha cardíaca: checagem de cada campo", () => {
  it("aceita vírgula decimal e recusa texto", () => {
    expect(lerNumero("2,3")).toBe(2.3);
    expect(lerNumero(" 145 ")).toBe(145);
    expect(lerNumero("abc")).toBeNull();
    expect(lerNumero("")).toBeNull();
  });

  it("campo vazio é erro", () => {
    expect(checarNumero(campo("age"), "").erro).toBe("Informe o valor.");
  });

  it("fora do limite rígido é erro (o cálculo não é feito)", () => {
    expect(checarNumero(campo("age"), "12").erro).toBe("Informe um valor entre 18 e 100 anos.");
    expect(checarNumero(campo("chol"), "900").erro).toMatch(/entre 80 e 700 mg\/dL/);
  });

  it("fora da faixa do treino é só aviso de extrapolação", () => {
    const r = checarNumero(campo("chol"), "600");
    expect(r.erro).toBeUndefined();
    expect(r.aviso).toMatch(/Fora da faixa vista no treino \(126–564 mg\/dL\)/);
  });

  it("decimal com uma casa no ST", () => {
    expect(checarNumero(campo("oldpeak"), "6,5").aviso).toMatch(/0,0–6,2 mm/);
    expect(checarNumero(campo("oldpeak"), "2,3")).toEqual({});
  });
});
