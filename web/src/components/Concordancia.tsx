import { CircleCheck, CircleX } from "lucide-react";

/** As 3 redes do conjunto (D5.27): cada ícone diz se a rede concorda com a leitura do conjunto
 * (margem média). Tudo no limiar do módulo, onde o erro com desacordo foi medido, mesmo quando o
 * hospital tem limiar próprio (D7.39); sem hospital, essa leitura é o resultado da tela. */
export function Concordancia({
  margens,
  margem,
  limiar = 0,
  noLimiarDoModulo = false,
}: {
  margens: number[];
  margem: number;
  limiar?: number;
  noLimiarDoModulo?: boolean;
}) {
  const positivo = margem >= limiar;
  const concordam = margens.map((m) => m >= limiar === positivo);
  const discordantes = concordam.filter((c) => !c).length;
  const frase =
    (discordantes === 0
      ? `As ${margens.length} redes concordam`
      : `${discordantes} das ${margens.length} redes ${discordantes === 1 ? "discorda" : "discordam"}`) +
    (noLimiarDoModulo ? " no limiar do módulo" : "");
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <span className="inline-flex gap-1" aria-hidden="true">
        {concordam.map((c, i) =>
          c ? (
            <CircleCheck key={i} className="size-4 text-texto" strokeWidth={1.75} />
          ) : (
            <CircleX key={i} className="size-4 text-atencao-icone" strokeWidth={1.75} />
          ),
        )}
      </span>
      <p className="text-sm">
        <span className="font-semibold">{frase}</span>
        <span className="text-texto-secundario"> (treinadas com sementes diferentes)</span>
      </p>
    </div>
  );
}
