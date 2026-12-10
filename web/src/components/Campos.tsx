import * as Popover from "@radix-ui/react-popover";
import * as RadioGroup from "@radix-ui/react-radio-group";
import * as Select from "@radix-ui/react-select";
import { Check, ChevronDown, CircleAlert, CircleHelp } from "lucide-react";
import { NAO_INFORMADO } from "../lib/ficha";
import { formatarNumero, maiuscula } from "../lib/format";
import type { Campo, CampoNumero } from "../lib/types";

// Campos da ficha cardíaca (manual §9; descoberta §10): rótulo visível, unidade à direita, faixa
// do treino à vista, ajuda por campo e validação ao sair do campo. Categorias pelo nome (D3.19).

function Ajuda({ campo }: { campo: Campo }) {
  return (
    <Popover.Root>
      <Popover.Trigger
        type="button"
        className="grid size-6 place-items-center rounded-controle text-texto-terciario hover:bg-superficie-realce hover:text-texto"
        aria-label={`O que é: ${campo.rotulo}`}
      >
        <CircleHelp className="size-4" strokeWidth={1.75} aria-hidden="true" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          side="top"
          align="end"
          sideOffset={6}
          className="z-50 max-w-xs rounded-cartao border border-borda bg-superficie-elevada p-3 text-sm shadow-flutuante"
        >
          <p className="font-semibold">{campo.rotulo}</p>
          <p className="mt-1 text-texto-secundario">{campo.ajuda}</p>
          <Popover.Arrow className="fill-superficie-elevada" />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

function Rotulo({ campo, htmlFor, id }: { campo: Campo; htmlFor?: string; id?: string }) {
  return (
    <div className="flex min-h-6 items-center justify-between gap-2">
      {htmlFor ? (
        <label htmlFor={htmlFor} className="text-sm font-medium">
          {campo.rotulo}
          {campo.opcional && <span className="font-normal text-texto-secundario"> (opcional)</span>}
        </label>
      ) : (
        <span id={id} className="text-sm font-medium">
          {campo.rotulo}
          {campo.opcional && <span className="font-normal text-texto-secundario"> (opcional)</span>}
        </span>
      )}
      <Ajuda campo={campo} />
    </div>
  );
}

function Retorno({ id, erro, aviso, dica }: { id: string; erro?: string; aviso?: string; dica?: string }) {
  if (erro) {
    return (
      <p id={id} className="flex gap-1.5 text-sm text-alerta-texto">
        <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
        {erro}
      </p>
    );
  }
  if (aviso) {
    return (
      <p id={id} className="flex gap-1.5 text-sm text-atencao-texto">
        <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
        {aviso}
      </p>
    );
  }
  // sem erro, aviso nem dica: elemento vazio, para que o aria-describedby do campo nunca aponte
  // para um id inexistente (7.9; axe aria-valid-attr-value)
  return dica ? (
    <p id={id} className="text-xs text-texto-terciario">
      {dica}
    </p>
  ) : (
    <span id={id} hidden />
  );
}

export function CampoNumerico({
  campo,
  valor,
  erro,
  aviso,
  onChange,
  onBlur,
}: {
  campo: CampoNumero;
  valor: string;
  erro?: string;
  aviso?: string;
  onChange: (v: string) => void;
  onBlur: () => void;
}) {
  const id = `campo-${campo.campo}`;
  const casas = campo.passo < 1 ? 1 : 0;
  const un = campo.unidade ? ` ${campo.unidade}` : "";
  return (
    <div className="grid content-start gap-1.5">
      <Rotulo campo={campo} htmlFor={id} />
      <div className="entrada" data-invalido={!!erro}>
        <input
          id={id}
          name={campo.campo}
          inputMode={casas ? "decimal" : "numeric"}
          autoComplete="off"
          value={valor}
          onChange={(e) => onChange(e.target.value)}
          onBlur={onBlur}
          aria-invalid={!!erro}
          aria-describedby={`${id}-retorno`}
        />
        {campo.unidade && <span className="unidade">{campo.unidade}</span>}
      </div>
      {/* espaço de duas linhas: o aviso "fora da faixa" (que aparece ao sair do campo) não
          empurra a linha de baixo no meio de um clique (achado pelo teste de ponta a ponta, 7.10) */}
      <div className="min-h-[2lh] text-sm">
        <Retorno
          id={`${id}-retorno`}
          erro={erro}
          aviso={aviso}
          dica={`Faixa vista no treino: ${formatarNumero(campo.treino[0], casas)}–${formatarNumero(campo.treino[1], casas)}${un}`}
        />
      </div>
    </div>
  );
}

export function CampoOpcoes({
  campo,
  valor,
  erro,
  onChange,
}: {
  campo: Extract<Campo, { tipo: "opcoes" }>;
  valor: string;
  erro?: string;
  onChange: (v: string) => void;
}) {
  const id = `campo-${campo.campo}`;
  const rotuloId = `${id}-rotulo`;

  // até 2 opções: todas à vista (botões de opção); mais que isso: lista
  if (campo.opcoes.length <= 2 && !campo.opcional) {
    return (
      <div className="grid content-start gap-1.5">
        <Rotulo campo={campo} id={rotuloId} />
        <RadioGroup.Root
          id={id}
          value={valor}
          onValueChange={onChange}
          aria-labelledby={rotuloId}
          aria-describedby={`${id}-retorno`}
          aria-invalid={!!erro}
          orientation="horizontal"
          className={`grid grid-cols-2 overflow-hidden rounded-controle border ${erro ? "border-alerta-borda" : "border-borda-forte"}`}
        >
          {campo.opcoes.map((o, i) => (
            <RadioGroup.Item
              key={o.valor}
              value={String(o.valor)}
              className={`min-h-[var(--layout-alvo-minimo)] bg-superficie-elevada px-3 text-sm text-texto-secundario data-[state=checked]:bg-marca-suave data-[state=checked]:font-semibold data-[state=checked]:text-texto data-[state=checked]:shadow-[inset_0_-2px_0_var(--cor-marca)] ${i ? "border-l border-borda-forte" : ""}`}
            >
              {maiuscula(o.rotulo)}
            </RadioGroup.Item>
          ))}
        </RadioGroup.Root>
        <Retorno id={`${id}-retorno`} erro={erro} />
      </div>
    );
  }

  const opcoes = campo.opcional
    ? [{ valor: NAO_INFORMADO, rotulo: "Não informado" }, ...campo.opcoes.map((o) => ({ valor: String(o.valor), rotulo: maiuscula(o.rotulo) }))]
    : campo.opcoes.map((o) => ({ valor: String(o.valor), rotulo: maiuscula(o.rotulo) }));

  return (
    <div className="grid content-start gap-1.5">
      <Rotulo campo={campo} htmlFor={id} />
      {/* sempre controlado: "" mostra o "Escolha…"; com undefined o Radix passava a guardar a
          opção anterior e o "Limpar ficha" deixava a lista preenchida só na tela */}
      <Select.Root value={valor} onValueChange={onChange} name={campo.campo}>
        <Select.Trigger
          id={id}
          aria-invalid={!!erro}
          aria-describedby={`${id}-retorno`}
          className={`entrada items-center justify-between px-3 text-left data-[placeholder]:text-texto-terciario`}
          data-invalido={!!erro}
        >
          <Select.Value placeholder="Escolha…" />
          <Select.Icon>
            <ChevronDown className="size-4 text-texto-secundario" aria-hidden="true" />
          </Select.Icon>
        </Select.Trigger>
        <Select.Portal>
          <Select.Content
            position="popper"
            sideOffset={4}
            className="z-50 max-h-[var(--radix-select-content-available-height)] min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-cartao border border-borda bg-superficie-elevada shadow-flutuante"
          >
            <Select.Viewport className="p-1">
              {opcoes.map((o) => (
                <Select.Item
                  key={o.valor}
                  value={o.valor}
                  className="relative flex min-h-9 cursor-pointer select-none items-center rounded-controle py-1.5 pl-8 pr-3 text-sm outline-none data-[highlighted]:bg-superficie-realce data-[state=checked]:font-semibold"
                >
                  <Select.ItemIndicator className="absolute left-2">
                    <Check className="size-4 text-marca" aria-hidden="true" />
                  </Select.ItemIndicator>
                  <Select.ItemText>{o.rotulo}</Select.ItemText>
                </Select.Item>
              ))}
            </Select.Viewport>
          </Select.Content>
        </Select.Portal>
      </Select.Root>
      <Retorno id={`${id}-retorno`} erro={erro} />
    </div>
  );
}
