import { CircleAlert, Info, ShieldCheck, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import type { Alerta } from "../lib/types";

// Alerta (em destaque) × nota (discreta), D7.8 e manual §4.3. O nível nunca depende só da cor:
// cada um tem ícone próprio e título.
export type Nivel = "alerta" | "atencao" | "nota" | "sucesso";

const ICONE = { alerta: TriangleAlert, atencao: CircleAlert, nota: Info, sucesso: ShieldCheck };

const ESTILO: Record<Nivel, string> = {
  alerta: "bg-alerta-fundo border-alerta-borda",
  atencao: "bg-atencao-fundo border-atencao-borda",
  nota: "bg-transparent border-borda border-l-nota-borda",
  sucesso: "bg-sucesso-fundo border-sucesso-borda",
};
const COR_ICONE: Record<Nivel, string> = {
  alerta: "text-alerta-icone",
  atencao: "text-atencao-icone",
  nota: "text-nota-icone",
  sucesso: "text-sucesso-icone",
};
const COR_TITULO: Record<Nivel, string> = {
  alerta: "text-alerta-texto",
  atencao: "text-atencao-texto",
  nota: "text-texto",
  sucesso: "text-sucesso-texto",
};
// leitores de tela: alerta e atenção são anunciados com o nível por extenso
const ROTULO: Record<Nivel, string> = {
  alerta: "Alerta",
  atencao: "Atenção",
  nota: "Nota",
  sucesso: "Confirmação",
};

export function Mensagem({
  nivel,
  titulo,
  children,
  papel,
}: {
  nivel: Nivel;
  titulo?: string;
  children?: ReactNode;
  papel?: "alert" | "status";
}) {
  const Icone = ICONE[nivel];
  return (
    <div
      role={papel}
      className={`grid grid-cols-[auto_1fr] gap-3 rounded-cartao border border-l-4 px-4 py-3 ${ESTILO[nivel]}`}
    >
      <Icone className={`mt-0.5 size-5 ${COR_ICONE[nivel]}`} strokeWidth={1.75} aria-hidden="true" />
      <div className="min-w-0 text-sm">
        <span className="sr-only">{ROTULO[nivel]}: </span>
        {titulo && <p className={`font-semibold ${COR_TITULO[nivel]}`}>{titulo}</p>}
        {children && (
          <div className={nivel === "nota" ? "text-texto-secundario" : "text-texto"}>{children}</div>
        )}
      </div>
    </div>
  );
}

export function ListaAlertas({ alertas }: { alertas: Alerta[] }) {
  if (!alertas.length) return null;
  return (
    <ul className="grid gap-2" aria-label="Alertas do resultado">
      {alertas.map((a) => (
        <li key={a.texto}>
          <Mensagem nivel={a.nivel} titulo={a.titulo}>
            <p>{a.texto}</p>
          </Mensagem>
        </li>
      ))}
    </ul>
  );
}
