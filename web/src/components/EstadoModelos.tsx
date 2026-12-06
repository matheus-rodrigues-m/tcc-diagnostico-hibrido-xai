import * as Popover from "@radix-ui/react-popover";
import { CircleAlert, LoaderCircle } from "lucide-react";
import { useApp } from "../lib/app";
import { contagem } from "../lib/format";
import type { EstadoModelo } from "../lib/types";

// Pílula de estado na barra (heurística 1 da beta): carregando, prontos (GPU/CPU), indisponível
// ou servidor desligado. Clicar abre os detalhes, inclusive a integridade dos arquivos (D6.6).
const NOMES = { raio_x: "Raio-X", cardiaco: "Risco cardíaco" } as const;
const ESTADO: Record<EstadoModelo, string> = {
  carregando: "carregando…",
  pronto: "pronto",
  indisponivel: "indisponível",
};

export function EstadoModelos() {
  const { status, semServidor } = useApp();

  let tom = "neutro";
  let rotulo = "Conectando…";
  if (semServidor) {
    tom = "atencao";
    rotulo = "Servidor desligado";
  } else if (status) {
    const estados = Object.values(status.modelos);
    if (estados.includes("indisponivel")) {
      tom = "atencao";
      const fora = (Object.keys(status.modelos) as (keyof typeof NOMES)[])
        .filter((k) => status.modelos[k] === "indisponivel")
        .map((k) => NOMES[k]);
      rotulo = fora.length > 1 ? "Modelos indisponíveis" : `${fora[0]} indisponível`;
    } else if (estados.includes("carregando")) {
      rotulo = "Carregando modelos…";
    } else {
      tom = "sucesso";
      rotulo = `Modelos prontos${status.dispositivo ? ` (${status.dispositivo})` : ""}`;
    }
  }
  const estilo = {
    neutro: "bg-superficie-realce text-texto-secundario border-borda",
    sucesso: "bg-sucesso-fundo text-sucesso-texto border-sucesso-borda",
    atencao: "bg-atencao-fundo text-atencao-texto border-atencao-borda",
  }[tom];
  const carregando = tom === "neutro";

  return (
    <Popover.Root>
      <Popover.Trigger
        className={`inline-flex h-8 items-center gap-1.5 rounded-pilula border px-3 text-xs font-medium ${estilo}`}
        aria-label={`Estado dos modelos: ${rotulo}. Ver detalhes`}
      >
        {carregando ? (
          <LoaderCircle className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden="true" />
        ) : tom === "atencao" ? (
          <CircleAlert className="size-3.5" aria-hidden="true" />
        ) : (
          <span className="size-2 rounded-pilula bg-current" aria-hidden="true" />
        )}
        <span aria-live="polite" className="max-sm:sr-only">{rotulo}</span>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={8}
          className="z-50 w-80 rounded-cartao border border-borda bg-superficie-elevada p-4 text-sm shadow-flutuante"
        >
          <p className="font-semibold">Estado da ferramenta</p>
          {semServidor ? (
            <p className="mt-2 text-texto-secundario">
              O servidor local não responde. Abra a ferramenta com <code className="font-mono">python -m tcc_diag.web</code>;
              esta página volta sozinha quando ele responder.
            </p>
          ) : status ? (
            <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
              {(Object.keys(NOMES) as (keyof typeof NOMES)[]).map((k) => (
                <div key={k} className="contents">
                  <dt className="text-texto-secundario">{NOMES[k]}</dt>
                  <dd>
                    {ESTADO[status.modelos[k]]}
                    {status.erros[k] && <span className="block text-xs text-atencao-texto">{status.erros[k]}</span>}
                  </dd>
                </div>
              ))}
              <dt className="text-texto-secundario">Processamento</dt>
              <dd>{status.dispositivo === "GPU" ? "placa de vídeo (GPU)" : status.dispositivo === "CPU" ? "processador (CPU)" : "—"}</dd>
              <dt className="text-texto-secundario">Integridade</dt>
              <dd>
                {status.integridade_ok
                  ? "arquivos dos modelos conferidos"
                  : `${contagem(status.problemas_integridade.length, "problema", "problemas")}: ${status.problemas_integridade.join("; ")}`}
              </dd>
              <dt className="text-texto-secundario">Versão</dt>
              <dd>{status.versao}</dd>
            </dl>
          ) : (
            <p className="mt-2 text-texto-secundario">Conectando ao servidor local…</p>
          )}
          <Popover.Arrow className="fill-superficie-elevada" />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
