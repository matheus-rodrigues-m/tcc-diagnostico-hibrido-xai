// Cliente da API local. Toda falha vira ApiError com uma mensagem em português que diz o que
// fazer (manual §10): a tela nunca mostra "erro 500" nem um texto técnico.
import type {
  Campos,
  Conteudo,
  DadosCardiacos,
  Exemplos,
  Hospitais,
  Modelos,
  PreviaArquivo,
  ResultadoCardiaco,
  ResultadoRaioX,
  Status,
} from "./types";

export const MSG_SEM_SERVIDOR =
  "Não foi possível falar com o servidor local. Confira se a ferramenta está aberta " +
  "(python -m tcc_diag.web) e tente de novo.";

const MSG_POR_STATUS: Record<number, string> = {
  413: "Arquivo grande demais. Envie um arquivo de até 50 MB.",
  503: "Os modelos ainda estão carregando. Tente de novo em alguns segundos.",
};
const MSG_GENERICA =
  "Algo falhou no servidor local. Tente de novo; se continuar, reinicie a ferramenta.";

export class ApiError extends Error {
  readonly status: number;
  readonly campos: string[];

  constructor(mensagem: string, status: number, campos: string[] = []) {
    super(mensagem);
    this.name = "ApiError";
    this.status = status;
    this.campos = campos;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let resposta: Response;
  try {
    resposta = await fetch(path, init);
  } catch {
    throw new ApiError(MSG_SEM_SERVIDOR, 0);
  }
  let corpo: unknown = null;
  try {
    corpo = await resposta.json();
  } catch {
    corpo = null;
  }
  if (!resposta.ok) {
    const c = (corpo ?? {}) as { mensagem?: unknown; campos?: unknown };
    const mensagem =
      typeof c.mensagem === "string" && c.mensagem
        ? c.mensagem
        : (MSG_POR_STATUS[resposta.status] ?? MSG_GENERICA);
    const campos = Array.isArray(c.campos) ? c.campos.map(String) : [];
    throw new ApiError(mensagem, resposta.status, campos);
  }
  if (corpo === null) throw new ApiError(MSG_GENERICA, resposta.status);
  return corpo as T;
}

function formulario(arquivo: File, extras: Record<string, string> = {}): FormData {
  const fd = new FormData();
  fd.append("arquivo", arquivo, arquivo.name);
  for (const [k, v] of Object.entries(extras)) fd.append(k, v);
  return fd;
}

export const api = {
  status: () => request<Status>("/api/status"),
  conteudo: () => request<Conteudo>("/api/conteudo"),
  campos: () => request<Campos>("/api/cardiaco/campos"),
  cardiaco: (dados: DadosCardiacos) =>
    request<ResultadoCardiaco>("/api/cardiaco", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(dados),
    }),
  previa: (arquivo: File) =>
    request<PreviaArquivo>("/api/raio-x/arquivo", { method: "POST", body: formulario(arquivo) }),
  raioX: (arquivo: File, anos: number, meses: number, hospital = "") =>
    request<ResultadoRaioX>("/api/raio-x", {
      method: "POST",
      body: formulario(arquivo, {
        idade_anos: String(anos),
        idade_meses: String(meses),
        ...(hospital ? { hospital } : {}),
      }),
    }),
  hospitais: () => request<Hospitais>("/api/hospitais"),
  modelos: () => request<Modelos>("/api/modelos"),
  ficha: (modulo: string) =>
    request<{ modulo: string; markdown: string }>(`/api/modelos/${encodeURIComponent(modulo)}/ficha`),
  exemplos: () => request<Exemplos>("/api/exemplos"),
  async arquivoExemplo(nome: string): Promise<File> {
    let r: Response;
    try {
      r = await fetch(`/api/exemplos/raio-x/${encodeURIComponent(nome)}`);
    } catch {
      throw new ApiError(MSG_SEM_SERVIDOR, 0);
    }
    if (!r.ok) throw new ApiError("Exemplo não encontrado.", r.status);
    const blob = await r.blob();
    return new File([blob], nome, { type: blob.type || "application/octet-stream" });
  },
};
