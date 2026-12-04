import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, MSG_SEM_SERVIDOR } from "./api";

function resposta(status: number, corpo: unknown) {
  return Promise.resolve(
    new Response(corpo === undefined ? "texto" : JSON.stringify(corpo), {
      status,
      headers: { "Content-Type": "application/json" },
    }),
  );
}

describe("erros da API viram mensagens em português", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("422 traz a mensagem e os campos do serviço", async () => {
    vi.stubGlobal("fetch", () => resposta(422, { mensagem: "idade: valor fora do intervalo aceito (18–100)", campos: ["age"] }));
    const e = await api.cardiaco({ age: 12 }).catch((x) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect(e.status).toBe(422);
    expect(e.message).toBe("idade: valor fora do intervalo aceito (18–100)");
    expect(e.campos).toEqual(["age"]);
  });

  it("servidor desligado diz como abrir a ferramenta", async () => {
    vi.stubGlobal("fetch", () => Promise.reject(new TypeError("Failed to fetch")));
    const e = await api.status().catch((x) => x);
    expect(e.status).toBe(0);
    expect(e.message).toBe(MSG_SEM_SERVIDOR);
  });

  it("resposta sem JSON (erro interno) não mostra texto técnico", async () => {
    vi.stubGlobal("fetch", () => resposta(500, undefined));
    const e = await api.status().catch((x) => x);
    expect(e.message).toMatch(/^Algo falhou no servidor local/);
    expect(e.message).not.toMatch(/500|Internal/);
  });

  it("413 e 503 têm mensagem própria quando o corpo não traz uma", async () => {
    vi.stubGlobal("fetch", () => resposta(413, {}));
    expect((await api.status().catch((x) => x)).message).toMatch(/até 50 MB/);
    vi.stubGlobal("fetch", () => resposta(503, null));
    expect((await api.status().catch((x) => x)).message).toMatch(/carregando/);
  });

  it("envia o raio-X como formulário com arquivo e idade", async () => {
    const chamada = vi.fn(() => resposta(200, { ok: true }));
    vi.stubGlobal("fetch", chamada);
    await api.raioX(new File(["x"], "r.png"), 4, 6);
    const [url, init] = chamada.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/raio-x");
    const fd = init.body as FormData;
    expect(fd.get("idade_anos")).toBe("4");
    expect(fd.get("idade_meses")).toBe("6");
    expect((fd.get("arquivo") as File).name).toBe("r.png");
  });
});
