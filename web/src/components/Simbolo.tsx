// Símbolo da Segunda Leitura (manual §2): duas leituras que se sobrepõem; a interseção leva a
// cor da marca. Traço em currentColor, para seguir o tema.
export function Simbolo({ tamanho = 28, className = "" }: { tamanho?: number; className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      width={tamanho}
      height={tamanho}
      aria-hidden="true"
      focusable="false"
      className={className}
    >
      <path d="M16 7.94A9 9 0 0 1 16 24.06A9 9 0 0 1 16 7.94Z" fill="var(--cor-marca-fundo)" />
      <circle cx="12" cy="16" r="9" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx="20" cy="16" r="9" fill="none" stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}
