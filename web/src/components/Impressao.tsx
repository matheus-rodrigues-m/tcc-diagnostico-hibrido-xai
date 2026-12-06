import { Printer } from "lucide-react";
import { useApp } from "../lib/app";
import { agora } from "../lib/impressao";

/** Botão do resumo imprimível (7.11); o diálogo do navegador também salva em PDF. */
export function BotaoImprimir() {
  return (
    <button type="button" className="btn btn-secundario" onClick={() => window.print()}>
      <Printer className="size-4" aria-hidden="true" />
      Imprimir resumo
    </button>
  );
}

/** Cabeçalho que só aparece no papel: o que foi analisado, quando e com que versão. */
export function CabecalhoImpressao({ titulo, linhas }: { titulo: string; linhas: (string | null | undefined)[] }) {
  const { status } = useApp();
  return (
    <div className="hidden border-b border-borda pb-3 print:block">
      <p className="text-lg font-semibold">Segunda Leitura: {titulo}</p>
      <p className="text-sm text-texto-secundario">
        Impresso em {agora()}
        {status?.versao ? `, versão ${status.versao}` : ""}
      </p>
      {linhas.filter(Boolean).map((l) => (
        <p key={l} className="text-sm">
          {l}
        </p>
      ))}
    </div>
  );
}
