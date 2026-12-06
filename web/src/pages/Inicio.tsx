import { BookOpenCheck, HeartPulse, ScanLine } from "lucide-react";
import { Link } from "react-router";
import { Simbolo } from "../components/Simbolo";
import { useTituloPagina } from "../lib/hooks";

// Início (descoberta §11): o que a ferramenta faz, um cartão por módulo, como usar, os limites
// principais à vista e exemplos para experimentar.
const MODULOS = [
  {
    para: "/raio-x",
    Icone: ScanLine,
    titulo: "Radiografia de tórax",
    texto:
      "Envie a radiografia e informe a idade. Em crianças, sinaliza padrão compatível com " +
      "pneumonia; em adultos, opacidade pulmonar.",
    acao: "Analisar radiografia",
    exemplo: "/raio-x?exemplo=R02",
  },
  {
    para: "/risco-cardiaco",
    Icone: HeartPulse,
    titulo: "Risco cardíaco",
    texto:
      "Preencha a ficha de um adulto encaminhado para investigação de dor torácica. Estima a " +
      "probabilidade de doença coronariana.",
    acao: "Calcular risco",
    exemplo: "/risco-cardiaco?exemplo=C01",
  },
];

const PASSOS = [
  ["Envie o exame ou preencha a ficha", "A imagem e os dados ficam só neste computador; nada é gravado."],
  ["Leia o resultado junto com os limites", "A probabilidade vem numa escala, com os alertas de validade ao lado."],
  ["Decida com o quadro clínico", "A ferramenta é uma segunda leitura: a primeira, e a decisão, são suas."],
];

const LIMITES = [
  "O módulo pediátrico foi validado só em crianças de 1 a 5 anos de um hospital chinês; num teste externo deixou passar 91% das pneumonias. Por isso, radiografias diferentes das do treino saem como inconclusivas; mesmo assim, um resultado negativo não exclui pneumonia.",
  "O módulo adulto detecta opacidade pulmonar, que também aparece em outras doenças: não é diagnóstico de pneumonia.",
  "O risco cardíaco vem de 303 pacientes encaminhados para cateterismo (Cleveland, 1981–1984). Baixo risco não exclui doença de um vaso.",
];

export function Inicio() {
  useTituloPagina("");
  return (
    <div className="grid gap-12">
      <section aria-labelledby="titulo-inicio" className="grid gap-8">
        <div className="flex items-start gap-4">
          <Simbolo tamanho={52} className="mt-1 hidden shrink-0 sm:block" />
          <div className="max-w-[60ch]">
            <h1 id="titulo-inicio">Uma segunda leitura para a radiografia de tórax e o risco cardíaco</h1>
            <p className="mt-3 text-texto-secundario">
              Modelos treinados e validados num trabalho acadêmico, com os limites mostrados junto de cada
              resultado. Apoio à decisão: nunca substitui o exame nem o julgamento clínico.
            </p>
          </div>
        </div>

        <ul className="grid gap-4 md:grid-cols-2">
          {MODULOS.map(({ para, Icone, titulo, texto, acao, exemplo }) => (
            <li key={para} className="cartao flex flex-col gap-4 p-6">
              <div className="flex items-center gap-3">
                <span className="grid size-10 place-items-center rounded-controle bg-marca-suave text-marca">
                  <Icone className="size-5" strokeWidth={1.75} aria-hidden="true" />
                </span>
                <h2 className="text-xl">{titulo}</h2>
              </div>
              <p className="text-texto-secundario">{texto}</p>
              <div className="mt-auto flex flex-wrap items-center gap-3">
                <Link to={para} className="btn btn-primario">
                  {acao}
                </Link>
                {/* 7.11: os dois links tinham o mesmo nome para o leitor de tela (WCAG 2.4.9) */}
                <Link to={exemplo} className="btn btn-discreto" aria-label={`Ver com um exemplo: ${titulo.toLocaleLowerCase("pt-BR")}`}>
                  Ver com um exemplo
                </Link>
              </div>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="titulo-como" className="grid gap-4">
        <h2 id="titulo-como" className="text-xl">Como usar</h2>
        <ol className="grid gap-4 md:grid-cols-3">
          {PASSOS.map(([titulo, texto], i) => (
            <li key={titulo} className="flex gap-3">
              <span
                className="grid size-7 shrink-0 place-items-center rounded-pilula border border-borda-forte text-sm font-semibold"
                aria-hidden="true"
              >
                {i + 1}
              </span>
              <div>
                <p className="font-semibold">{titulo}</p>
                <p className="mt-1 text-sm text-texto-secundario">{texto}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="titulo-limites" className="cartao grid gap-4 p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 id="titulo-limites" className="text-xl">Antes de usar</h2>
          <Link to="/modelos" className="inline-flex items-center gap-2 text-sm font-medium text-marca underline underline-offset-4">
            <BookOpenCheck className="size-4" strokeWidth={1.75} aria-hidden="true" />
            Ver o desempenho e as fichas dos modelos
          </Link>
        </div>
        <ul className="grid gap-3 md:grid-cols-3">
          {LIMITES.map((t) => (
            <li key={t} className="border-l-2 border-borda-forte pl-3 text-sm text-texto-secundario">
              {t}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
