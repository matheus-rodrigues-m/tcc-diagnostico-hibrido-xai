import * as Popover from "@radix-ui/react-popover";
import { Accessibility, RotateCcw } from "lucide-react";
import { useId } from "react";
import { TAMANHOS, usePreferencias, type Preferencias } from "../lib/acessibilidade";
import { ATALHOS } from "../lib/atalhos";

// Menu de acessibilidade (etapa 7.9; manual de identidade §11, descoberta §11). Controles nativos
// (radio e checkbox) dentro de fieldsets: o leitor de tela anuncia o grupo, o estado e a descrição.
const OPCOES: { chave: Exclude<keyof Preferencias, "tamanho">; rotulo: string; descricao: string }[] = [
  { chave: "contraste", rotulo: "Alto contraste", descricao: "Texto com contraste de pelo menos 7:1, nos dois temas." },
  { chave: "movimento", rotulo: "Reduzir movimento", descricao: "Sem animações nem transições." },
  { chave: "espacamento", rotulo: "Espaçamento amplo", descricao: "Mais espaço entre linhas, letras, palavras e parágrafos." },
  { chave: "fonte", rotulo: "Fonte de leitura facilitada", descricao: "Atkinson Hyperlegible, que distingue letras parecidas (Il1, O0)." },
  { chave: "foco", rotulo: "Foco reforçado", descricao: "Contorno mais grosso no elemento que recebe o teclado." },
];

export function MenuAcessibilidade({ aberto, aoMudar }: { aberto: boolean; aoMudar: (aberto: boolean) => void }) {
  const { prefs, mudar, restaurar, alterado } = usePreferencias();
  const id = useId();
  return (
    <Popover.Root open={aberto} onOpenChange={aoMudar}>
      <Popover.Trigger className="btn btn-icone" aria-label="Acessibilidade" title="Acessibilidade (Alt+0)">
        <Accessibility className="size-5" strokeWidth={1.75} aria-hidden="true" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={8}
          collisionPadding={16}
          aria-labelledby={`${id}-titulo`}
          className="z-50 grid max-h-[calc(100dvh-5rem)] w-[22rem] max-w-[calc(100vw-2rem)] gap-5 overflow-y-auto rounded-cartao border border-borda bg-superficie-elevada p-4 text-sm shadow-flutuante"
        >
          <h2 id={`${id}-titulo`} className="text-base">
            Acessibilidade
          </h2>

          <fieldset className="grid gap-2">
            <legend className="mb-2 font-medium">Tamanho do texto</legend>
            <div className="flex flex-wrap gap-1.5">
              {TAMANHOS.map((t) => (
                <label key={t} className="opcao-segmento">
                  <input
                    type="radio"
                    name={`${id}-tamanho`}
                    value={t}
                    checked={prefs.tamanho === t}
                    onChange={() => mudar({ tamanho: t })}
                    className="sr-only"
                  />
                  <span>{t}%</span>
                </label>
              ))}
            </div>
          </fieldset>

          <fieldset className="grid gap-3">
            <legend className="mb-2 font-medium">Leitura e visualização</legend>
            {OPCOES.map((o) => (
              <label key={o.chave} className="flex cursor-pointer items-start gap-3">
                <input
                  type="checkbox"
                  checked={prefs[o.chave]}
                  onChange={(e) => mudar({ [o.chave]: e.target.checked })}
                  aria-labelledby={`${id}-${o.chave}-rotulo`}
                  aria-describedby={`${id}-${o.chave}`}
                  className="mt-0.5 size-5 shrink-0 accent-[var(--cor-marca-fundo)]"
                />
                <span className="grid gap-0.5">
                  <span id={`${id}-${o.chave}-rotulo`} className="font-medium">
                    {o.rotulo}
                  </span>
                  <span id={`${id}-${o.chave}`} className="text-xs text-texto-secundario">
                    {o.descricao}
                  </span>
                </span>
              </label>
            ))}
          </fieldset>

          <section aria-labelledby={`${id}-atalhos`} className="grid gap-2 border-t border-borda pt-4">
            <h3 id={`${id}-atalhos`} className="text-sm font-medium">
              Atalhos de teclado
            </h3>
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
              {ATALHOS.map((a) => (
                <div key={a.tecla} className="contents">
                  <dt>
                    <kbd className="rounded-controle border border-borda-forte px-1.5 font-mono text-xs">Alt</kbd>
                    {" + "}
                    <kbd className="rounded-controle border border-borda-forte px-1.5 font-mono text-xs">{a.tecla}</kbd>
                  </dt>
                  <dd className="text-texto-secundario">{a.acao}</dd>
                </div>
              ))}
            </dl>
          </section>

          <div className="border-t border-borda pt-4">
            <button type="button" className="btn btn-secundario w-full" onClick={restaurar} disabled={!alterado}>
              <RotateCcw className="size-4" aria-hidden="true" />
              Restaurar o padrão
            </button>
            <p className="mt-2 text-xs text-texto-terciario">As escolhas ficam só neste computador.</p>
          </div>
          <Popover.Arrow className="fill-superficie-elevada" />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
