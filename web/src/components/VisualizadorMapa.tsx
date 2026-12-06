import * as Slider from "@radix-ui/react-slider";
import { Eye, EyeOff } from "lucide-react";
import { useState } from "react";

/** Radiografia com o mapa de evidência por cima (D5.43, D7.9): opacidade ajustável,
 *  alternância para ver só a imagem e a legenda fixa do serviço. */
export function VisualizadorMapa({ imagem, mapa, legenda }: { imagem: string; mapa: string | null; legenda: string }) {
  const [opacidade, setOpacidade] = useState(100);
  const [mostrar, setMostrar] = useState(true);
  const visivel = mapa !== null && mostrar;

  return (
    // 7.11: o nome da figura é só o título; sem isso, o leitor de tela lia a legenda inteira,
    // com os controles ("Opacidade 100% Ver só a radiografia…")
    <figure className="grid gap-4 sm:grid-cols-[minmax(0,18rem)_1fr]" aria-labelledby="titulo-mapa">
      <div className="relative aspect-square w-full overflow-hidden rounded-controle border border-borda bg-[black]">
        <img src={imagem} alt="Radiografia enviada, reduzida para 256 × 256 pixels" className="absolute inset-0 size-full" />
        {mapa && (
          <img
            src={mapa}
            alt=""
            className="absolute inset-0 size-full"
            style={{ opacity: visivel ? opacidade / 100 : 0 }}
            data-testid="camada-mapa"
          />
        )}
      </div>
      <figcaption className="grid content-start gap-3 text-sm">
        <p id="titulo-mapa" className="font-semibold">
          Mapa de evidência
        </p>
        {mapa ? (
          <>
            <div>
              <div className="rampa-mapa h-3 rounded-pilula border border-borda" aria-hidden="true" />
              <div className="mt-1 flex justify-between text-xs text-texto-terciario" aria-hidden="true">
                <span>pouca</span>
                <span>muita</span>
              </div>
            </div>
            <div className="nao-imprimir flex items-center gap-3">
              <span id="rotulo-opacidade" className="text-xs text-texto-secundario">
                Opacidade
              </span>
              <Slider.Root
                className="relative flex h-5 flex-1 touch-none select-none items-center"
                value={[opacidade]}
                onValueChange={([v]) => setOpacidade(v)}
                min={0}
                max={100}
                step={5}
                disabled={!mostrar}
              >
                <Slider.Track className="relative h-1.5 grow rounded-pilula bg-superficie-realce">
                  <Slider.Range className="absolute h-full rounded-pilula bg-marca-fundo" />
                </Slider.Track>
                <Slider.Thumb
                  className="block size-4 rounded-pilula border-2 border-marca-fundo bg-superficie-elevada"
                  aria-labelledby="rotulo-opacidade"
                  aria-valuetext={`${opacidade}%`}
                />
              </Slider.Root>
            </div>
            <button
              type="button"
              className="nao-imprimir btn btn-secundario justify-self-start"
              aria-pressed={!mostrar}
              onClick={() => setMostrar((m) => !m)}
            >
              {mostrar ? <EyeOff className="size-4" aria-hidden="true" /> : <Eye className="size-4" aria-hidden="true" />}
              {mostrar ? "Ver só a radiografia" : "Mostrar o mapa"}
            </button>
          </>
        ) : null}
        <p className="text-xs text-texto-secundario">{legenda}</p>
      </figcaption>
    </figure>
  );
}
