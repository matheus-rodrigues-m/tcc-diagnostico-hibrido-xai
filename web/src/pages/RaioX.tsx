import { FileImage, Info, LoaderCircle, RotateCcw, ScanLine, Upload } from "lucide-react";
import { useEffect, useRef, useState, type DragEvent, type FormEvent } from "react";
import { useSearchParams } from "react-router";
import { Concordancia } from "../components/Concordancia";
import { EscalaProbabilidade } from "../components/Escalas";
import { ListaAlertas, Mensagem } from "../components/Mensagem";
import { BotaoImprimir, CabecalhoImpressao } from "../components/Impressao";
import { CabecalhoPagina } from "../components/Pagina";
import { VisualizadorMapa } from "../components/VisualizadorMapa";
import { api, ApiError } from "../lib/api";
import { useApp } from "../lib/app";
import {
  contagem,
  formatarComparacao,
  formatarIdade,
  formatarMargem,
  formatarNumero,
  formatarProbabilidade,
  maiuscula,
} from "../lib/format";
import { useCarga, useFocoAoMontar } from "../lib/hooks";
import type { ExemploRaioX, Hospital, ModuloRaioX, PreviaArquivo, ResultadoRaioX } from "../lib/types";

// Tela de raio-X (descoberta §10 e §11): envio + idade à esquerda; resultado com os limites à
// direita. A idade decide o módulo (D5.67: < 18 anos → pediátrico).
const IDADE_ADULTO = 18;
const ACEITOS = ".dcm,.dicom,image/png,image/jpeg,application/dicom";
const CHAVE_HOSPITAL = "sl.hospital";
const NOME_MODULO: Record<ModuloRaioX, string> = { pediatrico: "pediátrico", adulto: "adulto" };

function lerHospital(): string {
  try {
    return localStorage.getItem(CHAVE_HOSPITAL) ?? "";
  } catch {
    return "";
  }
}

/** O que acontece com o módulo da idade no hospital escolhido (7.8c.2, D7.34). */
function ajudaHospital(h: Hospital | undefined, modulo: ModuloRaioX | null): string {
  if (!h) return "Sem hospital, valem o limiar e a probabilidade do treino do módulo.";
  if (!modulo) return "Informe a idade para ver como este hospital usa o módulo.";
  const v = h.modulos.find((m) => m.modulo === modulo);
  if (!v) {
    return `Este hospital não tem validação local do módulo ${NOME_MODULO[modulo]}: valem o limiar e a probabilidade do treino.`;
  }
  return v.usar
    ? `Validação local de ${formatarData(v.validado_em)}: o limiar e a probabilidade são os deste hospital.`
    : `A validação local reprovou o módulo ${NOME_MODULO[modulo]} neste hospital: nenhuma leitura será mostrada.`;
}

function formatarData(iso: string): string {
  const [a, m, d] = iso.split("-");
  return `${d}/${m}/${a}`;
}

type Fase =
  | { tipo: "vazio" }
  | { tipo: "analisando" }
  | { tipo: "resultado"; r: ResultadoRaioX; idade: string }
  | { tipo: "erro"; mensagem: string };

function validarIdade(anos: string, meses: string): { anos?: string; meses?: string } {
  const erros: { anos?: string; meses?: string } = {};
  const a = Number(anos.replace(",", "."));
  if (anos.trim() === "" || !Number.isInteger(a) || a < 0 || a > 120) {
    erros.anos = "Informe a idade em anos completos, de 0 a 120.";
  }
  const m = meses.trim() === "" ? 0 : Number(meses);
  if (!Number.isInteger(m) || m < 0 || m > 11) erros.meses = "Meses: de 0 a 11.";
  return erros;
}

export function RaioX() {
  const [arquivo, setArquivo] = useState<File | null>(null);
  const [previa, setPrevia] = useState<PreviaArquivo | null>(null);
  const [lendo, setLendo] = useState(false);
  const [erroArquivo, setErroArquivo] = useState<string | null>(null);
  const [anos, setAnos] = useState("");
  const [meses, setMeses] = useState("");
  const [tocouIdade, setTocouIdade] = useState(false);
  const [arrastando, setArrastando] = useState(false);
  const [fase, setFase] = useState<Fase>({ tipo: "vazio" });
  const [anuncio, setAnuncio] = useState("");
  const entrada = useRef<HTMLInputElement>(null);
  const exemplos = useCarga(api.exemplos);
  const hospitais = useCarga(api.hospitais);
  const [hospital, setHospital] = useState(lerHospital);
  const [parametros, setParametros] = useSearchParams();
  const exemploPedido = useRef(parametros.get("exemplo"));

  const errosIdade = validarIdade(anos, meses);
  const idadeOk = !errosIdade.anos && !errosIdade.meses;
  const idadeNum = idadeOk ? Number(anos) + (meses ? Number(meses) : 0) / 12 : null;
  const modulo: ModuloRaioX | null = idadeNum === null ? null : idadeNum < IDADE_ADULTO ? "pediatrico" : "adulto";
  const listaHospitais = hospitais.estado === "pronto" ? hospitais.dados.hospitais : [];
  const hospitalEscolhido = listaHospitais.find((h) => h.id === hospital);
  // hospital lembrado que não existe mais (perfil removido) → volta para "nenhum"
  const hospitalEnviado = hospitalEscolhido ? hospital : "";

  function escolherHospital(id: string) {
    setHospital(id);
    try {
      if (id) localStorage.setItem(CHAVE_HOSPITAL, id);
      else localStorage.removeItem(CHAVE_HOSPITAL);
    } catch {
      /* armazenamento indisponível: a escolha vale só nesta página */
    }
  }

  async function escolher(f: File) {
    setArquivo(null);
    setPrevia(null);
    setErroArquivo(null);
    setFase({ tipo: "vazio" });
    setLendo(true);
    try {
      const p = await api.previa(f);
      setArquivo(f);
      setPrevia(p);
    } catch (e) {
      setErroArquivo(e instanceof Error ? e.message : String(e));
    } finally {
      setLendo(false);
    }
  }

  async function analisar(f = arquivo, a = anos, m = meses) {
    if (!f) return;
    const erros = validarIdade(a, m);
    if (erros.anos || erros.meses) {
      setTocouIdade(true);
      document.getElementById(erros.anos ? "idade-anos" : "idade-meses")?.focus();
      return;
    }
    setFase({ tipo: "analisando" });
    setAnuncio("Analisando a radiografia…");
    try {
      const r = await api.raioX(f, Number(a), m ? Number(m) : 0, hospitalEnviado);
      setFase({ tipo: "resultado", r, idade: formatarIdade(Number(a), m ? Number(m) : 0) });
      setAnuncio(
        r.status === "inconclusivo" || r.probability === null
          ? `Análise concluída: ${maiuscula(r.output_text)}. ${contagem(r.alertas.length, "alerta", "alertas", "nenhum alerta")}.`
          : `Análise concluída: ${maiuscula(r.output_text)}, probabilidade ${formatarProbabilidade(r.probability)}. ` +
              `${contagem(r.alertas.length, "alerta", "alertas", "nenhum alerta")}.`,
      );
    } catch (e) {
      const mensagem = e instanceof ApiError || e instanceof Error ? e.message : String(e);
      setFase({ tipo: "erro", mensagem });
      setAnuncio(`Não foi possível analisar: ${mensagem}`);
    }
  }

  async function usarExemplo(ex: ExemploRaioX) {
    setErroArquivo(null);
    try {
      const f = await api.arquivoExemplo(ex.arquivo);
      await escolher(f);
      const a = String(ex.idade_anos);
      const m = ex.idade_meses ? String(ex.idade_meses) : "";
      setAnos(a);
      setMeses(m);
      await analisar(f, a, m);
    } catch (e) {
      setErroArquivo(e instanceof Error ? e.message : String(e));
    }
  }

  // exemplo pedido pelo endereço (?exemplo=R02), vindo do Início
  useEffect(() => {
    const id = exemploPedido.current;
    if (!id || exemplos.estado !== "pronto") return;
    exemploPedido.current = null; // consumido uma vez só
    setParametros({}, { replace: true });
    const ex = exemplos.dados.raio_x.find((e) => e.id === id);
    if (ex) void usarExemplo(ex);
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- dispara só quando os exemplos chegam
  }, [exemplos.estado]);

  function recomecar() {
    setArquivo(null);
    setPrevia(null);
    setErroArquivo(null);
    setAnos("");
    setMeses("");
    setTocouIdade(false);
    setFase({ tipo: "vazio" });
    setAnuncio("Pronto para uma nova análise.");
    requestAnimationFrame(() => document.getElementById("escolher-arquivo")?.focus());
  }

  function soltar(e: DragEvent) {
    e.preventDefault();
    setArrastando(false);
    const f = e.dataTransfer.files[0];
    if (f) void escolher(f);
  }

  function enviar(e: FormEvent) {
    e.preventDefault();
    void analisar();
  }

  const motivoBloqueio = !arquivo
    ? "Envie uma radiografia para analisar."
    : !idadeOk
      ? "Informe a idade para analisar."
      : null;
  const usarIdadeDicom = () => {
    if (previa?.idade_dicom == null) return;
    const a = Math.floor(previa.idade_dicom);
    const m = Math.round((previa.idade_dicom - a) * 12);
    setAnos(String(m === 12 ? a + 1 : a));
    setMeses(m === 12 || m === 0 ? "" : String(m));
    setTocouIdade(true);
  };

  return (
    <div>
      <CabecalhoPagina titulo="Radiografia de tórax">
        Em crianças, sinaliza padrão compatível com pneumonia; em adultos, opacidade pulmonar. O módulo é
        escolhido pela idade.
      </CabecalhoPagina>

      <p className="sr-only" aria-live="polite" role="status">
        {anuncio}
      </p>

      <div className="grade-pagina grid grid-cols-1 items-start gap-6 lg:grid-cols-[minmax(19rem,23rem)_1fr]">
        {/* ---------------------------------------------------------- exame */}
        <form className="nao-imprimir cartao grid gap-6 p-5" onSubmit={enviar} noValidate aria-labelledby="titulo-exame">
          <h2 id="titulo-exame" className="text-lg">
            Exame
          </h2>

          <div className="grid gap-2">
            <input
              ref={entrada}
              id="arquivo"
              type="file"
              accept={ACEITOS}
              className="sr-only"
              tabIndex={-1}
              aria-hidden="true"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void escolher(f);
                e.target.value = "";
              }}
            />
            {previa && arquivo ? (
              <div className="flex items-center gap-3 rounded-controle border border-borda bg-superficie-elevada p-2">
                <img src={previa.imagem} alt="Pré-visualização da radiografia" className="size-20 rounded-controle bg-[black]" />
                <div className="min-w-0 flex-1 text-sm">
                  <p className="truncate font-medium" title={arquivo.name}>
                    {arquivo.name}
                  </p>
                  <p className="text-xs text-texto-secundario">
                    {previa.formato === "dicom" ? "DICOM" : "Imagem"}, {previa.largura} × {previa.altura} px
                  </p>
                  <button
                    id="escolher-arquivo"
                    type="button"
                    className="mt-1 inline-flex min-h-6 items-center text-xs font-medium text-marca underline underline-offset-4"
                    onClick={() => entrada.current?.click()}
                  >
                    Trocar arquivo
                  </button>
                </div>
              </div>
            ) : (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setArrastando(true);
                }}
                onDragLeave={() => setArrastando(false)}
                onDrop={soltar}
                data-arrastando={arrastando}
                className="grid place-items-center gap-2 rounded-cartao border-[1.5px] border-dashed border-borda-forte bg-superficie-elevada px-4 py-7 text-center data-[arrastando=true]:border-marca data-[arrastando=true]:bg-marca-suave"
              >
                {lendo ? (
                  <LoaderCircle className="size-7 animate-spin text-texto-secundario motion-reduce:animate-none" aria-hidden="true" />
                ) : (
                  <Upload className="size-7 text-texto-secundario" strokeWidth={1.75} aria-hidden="true" />
                )}
                <p className="text-sm">
                  <span className="font-semibold">Arraste a radiografia aqui</span> ou
                </p>
                <button
                  id="escolher-arquivo"
                  type="button"
                  className="btn btn-secundario"
                  onClick={() => entrada.current?.click()}
                  disabled={lendo}
                >
                  <FileImage className="size-4" aria-hidden="true" />
                  {lendo ? "Lendo o arquivo…" : "Escolher arquivo"}
                </button>
                <p className="text-xs text-texto-terciario">JPEG, PNG ou DICOM, até 50 MB. A imagem não sai deste computador.</p>
              </div>
            )}
            {erroArquivo && (
              <Mensagem nivel="alerta" titulo="Não foi possível usar este arquivo" papel="alert">
                <p>{erroArquivo}</p>
              </Mensagem>
            )}
          </div>

          <fieldset className="grid gap-2">
            <legend className="mb-2 text-sm font-medium">Idade do paciente</legend>
            {previa?.idade_dicom != null && (
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-controle bg-superficie-realce px-3 py-2 text-sm">
                <span>O cabeçalho DICOM indica {formatarNumero(previa.idade_dicom, previa.idade_dicom % 1 ? 1 : 0)} anos.</span>
                <button type="button" className="font-medium text-marca underline underline-offset-4" onClick={usarIdadeDicom}>
                  Usar esta idade
                </button>
              </div>
            )}
            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-1">
                <label htmlFor="idade-anos" className="text-xs text-texto-secundario">
                  Anos
                </label>
                <div className="entrada" data-invalido={tocouIdade && !!errosIdade.anos}>
                  <input
                    id="idade-anos"
                    inputMode="numeric"
                    autoComplete="off"
                    value={anos}
                    onChange={(e) => setAnos(e.target.value)}
                    onBlur={() => setTocouIdade(true)}
                    aria-invalid={tocouIdade && !!errosIdade.anos}
                    aria-describedby="idade-ajuda idade-erro"
                  />
                  <span className="unidade">anos</span>
                </div>
              </div>
              <div className="grid gap-1">
                <label htmlFor="idade-meses" className="text-xs text-texto-secundario">
                  Meses (opcional)
                </label>
                <div className="entrada" data-invalido={tocouIdade && !!errosIdade.meses}>
                  <input
                    id="idade-meses"
                    inputMode="numeric"
                    autoComplete="off"
                    value={meses}
                    onChange={(e) => setMeses(e.target.value)}
                    onBlur={() => setTocouIdade(true)}
                    aria-invalid={tocouIdade && !!errosIdade.meses}
                    aria-describedby="idade-ajuda idade-erro"
                  />
                  <span className="unidade">meses</span>
                </div>
              </div>
            </div>
            <p id="idade-erro" className="text-sm text-alerta-texto" aria-live="polite">
              {tocouIdade ? (errosIdade.anos ?? errosIdade.meses ?? "") : ""}
            </p>
            <p id="idade-ajuda" className="text-xs text-texto-terciario">
              {modulo === "pediatrico"
                ? `Módulo pediátrico (menor de ${IDADE_ADULTO} anos), validado de 1 a 5 anos.`
                : modulo === "adulto"
                  ? `Módulo adulto (${IDADE_ADULTO} anos ou mais).`
                  : `A idade escolhe o módulo: pediátrico abaixo de ${IDADE_ADULTO} anos, adulto a partir daí.`}
            </p>
          </fieldset>

          {listaHospitais.length > 0 && (
            <div className="grid gap-2">
              <label htmlFor="hospital" className="text-sm font-medium">
                Hospital
              </label>
              <div className="entrada">
                <select
                  id="hospital"
                  className="truncate"
                  value={hospitalEnviado}
                  onChange={(e) => escolherHospital(e.target.value)}
                  aria-describedby="hospital-ajuda"
                >
                  <option value="">Nenhum (limiar do treino)</option>
                  {listaHospitais.map((h) => (
                    <option key={h.id} value={h.id}>
                      {h.nome}
                    </option>
                  ))}
                </select>
              </div>
              <p id="hospital-ajuda" className="text-xs text-texto-terciario">
                {ajudaHospital(hospitalEscolhido, modulo)}
              </p>
            </div>
          )}

          <div className="grid gap-2">
            {/* um embaixo do outro: lado a lado, com texto a 200%, o principal invadia o vizinho
                (axe target-size, WCAG 2.5.8) */}
            <div className="grid gap-2">
              <button
                type="submit"
                className="btn btn-primario w-full"
                disabled={!!motivoBloqueio || fase.tipo === "analisando"}
                aria-describedby="motivo-bloqueio"
              >
                <ScanLine className="size-4" aria-hidden="true" />
                {fase.tipo === "analisando" ? "Analisando…" : "Analisar radiografia"}
              </button>
              {/* arquivo, idade e resultado; o hospital fica (é da instalação, lembrado entre visitas) */}
              <button type="button" className="btn btn-secundario w-full" onClick={recomecar} disabled={fase.tipo === "analisando"}>
                <RotateCcw className="size-4" aria-hidden="true" />
                Limpar campos
              </button>
            </div>
            <p id="motivo-bloqueio" className="text-xs text-texto-secundario">
              {motivoBloqueio ?? ""}
            </p>
          </div>

          {exemplos.estado === "pronto" && exemplos.dados.raio_x.length > 0 && (
            <details className="group border-t border-borda pt-4">
              <summary className="cursor-pointer text-sm font-medium text-texto-secundario hover:text-texto">
                Experimentar com um exemplo público (Kermany)
              </summary>
              <ul className="mt-3 grid gap-1">
                {exemplos.dados.raio_x.map((ex) => (
                  <li key={ex.id}>
                    <button
                      type="button"
                      className="w-full rounded-controle px-2 py-1.5 text-left text-sm hover:bg-superficie-realce"
                      onClick={() => void usarExemplo(ex)}
                    >
                      <span className="font-medium">{ex.id}</span>
                      <span className="text-texto-secundario">
                        {" "}
                        ({formatarIdade(ex.idade_anos, ex.idade_meses)}): {ex.descricao}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </form>

        {/* ---------------------------------------------------------- resultado */}
        <section aria-labelledby="titulo-resultado" aria-busy={fase.tipo === "analisando"} className="min-w-0">
          <h2 id="titulo-resultado" className="sr-only">
            Resultado
          </h2>
          {fase.tipo === "vazio" && (
            <div className="cartao grid min-h-72 place-items-center p-8 text-center">
              <div className="max-w-sm">
                <p className="font-semibold">O resultado aparece aqui</p>
                <p className="mt-1 text-sm text-texto-secundario">
                  Envie uma radiografia e informe a idade. Você verá a probabilidade, o mapa de evidência e os limites do
                  módulo usado.
                </p>
              </div>
            </div>
          )}
          {fase.tipo === "analisando" && (
            <div className="cartao grid min-h-72 place-items-center p-8 text-center">
              <div className="grid justify-items-center gap-3">
                <LoaderCircle className="size-8 animate-spin text-marca motion-reduce:animate-none" aria-hidden="true" />
                <p className="font-semibold">Analisando com as 3 redes…</p>
                <p className="text-sm text-texto-secundario">Leva poucos segundos.</p>
              </div>
            </div>
          )}
          {fase.tipo === "erro" && (
            <Mensagem nivel="alerta" titulo="Não foi possível analisar" papel="alert">
              <p>{fase.mensagem}</p>
            </Mensagem>
          )}
          {fase.tipo === "resultado" && (
            <ResultadoCartao r={fase.r} idade={fase.idade} arquivo={arquivo?.name} onNova={recomecar} />
          )}
        </section>
      </div>
    </div>
  );
}

function ResultadoCartao({
  r,
  idade,
  arquivo,
  onNova,
}: {
  r: ResultadoRaioX;
  idade: string;
  arquivo?: string;
  onNova: () => void;
}) {
  const tituloRef = useFocoAoMontar<HTMLHeadingElement>();
  const { conteudo } = useApp();
  const modulo = r.module === "pediatrico" ? "Módulo pediátrico" : "Módulo adulto";
  const dicom = Object.entries(r.image_info.dicom ?? {}).filter(([, v]) => v !== null && v !== "");
  if (
    r.status === "nao_usar" ||
    r.probability === null ||
    r.margin === null ||
    r.positive === null ||
    r.domain === null
  ) {
    return <ResultadoNaoUsar r={r} idade={idade} arquivo={arquivo} modulo={modulo} onNova={onNova} tituloRef={tituloRef} />;
  }
  const inconclusivo = r.status === "inconclusivo";
  const limiarMargem = r.threshold ?? 0;
  const limiarModulo = r.module_threshold ?? 0;
  const limiarP = r.limiar_probabilidade ?? 0.5;
  const local = r.site?.perfil_usado ? r.site : null;
  const leitura = (
    <>
      <EscalaProbabilidade p={r.probability} limiar={limiarP} />
      <Concordancia margens={r.seed_margins} margem={r.margin} limiar={limiarModulo} noLimiarDoModulo={local !== null} />
    </>
  );
  // sem mapa (as 3 redes sem evidência da classe positiva, D5.43): o texto do serviço diz isso,
  // em vez da legenda de um mapa que não está na tela (achado pelo teste de ponta a ponta, 7.10)
  const legendaMapa = r.mapa ? r.gradcam.legend : (conteudo?.gradcam_nulo ?? "Nenhuma evidência localizada.");
  const mapa = <VisualizadorMapa imagem={r.imagem} mapa={r.mapa} legenda={legendaMapa} />;
  const notas = r.notes.length > 0 && (
    <ul className="grid gap-2" aria-label="Notas">
      {r.notes.map((n) => (
        <li key={n} className="flex gap-2 text-sm text-texto-secundario">
          <Info className="mt-0.5 size-4 shrink-0 text-nota-icone" strokeWidth={1.75} aria-hidden="true" />
          <span>{n}</span>
        </li>
      ))}
    </ul>
  );
  // D7.29 (fora do domínio, detector aprovado) × D7.30 (negativo do pediátrico com detector reprovado)
  const foraDoDominio = r.domain.decides && !r.domain.inside;
  return (
    <article className="cartao grid gap-6 p-5 sm:p-6" aria-labelledby="frase-resultado">
      <CabecalhoImpressao
        titulo="resumo da radiografia de tórax"
        linhas={[arquivo && `Arquivo: ${arquivo}`, `Idade: ${idade}`, r.site && `Hospital: ${r.site.nome}`]}
      />
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <p className="text-xs text-texto-secundario">
            {modulo}, escolhido pela idade ({idade})
          </p>
          {r.site && (
            <p className="text-xs text-texto-secundario">
              {local ? `Limiar e probabilidade de ${r.site.nome} (validação local)` : `Hospital: ${r.site.nome}, sem validação local deste módulo`}
            </p>
          )}
          <h3 id="frase-resultado" ref={tituloRef} tabIndex={-1} className="mt-1 text-xl outline-none">
            {maiuscula(r.output_text)}
          </h3>
        </div>
        {!inconclusivo && (
          <div className="text-right">
            <p className="text-2xl font-semibold leading-none">{formatarProbabilidade(r.probability)}</p>
            <p className="mt-1 text-xs text-texto-secundario">probabilidade</p>
          </div>
        )}
      </div>

      {inconclusivo ? (
        <>
          <ListaAlertas alertas={r.alertas} />
          {/* D7.29: a leitura da rede continua acessível, fechada e marcada como não validada */}
          <details className="nao-imprimir rounded-controle border border-borda p-4">
            <summary className="cursor-pointer text-sm font-medium">Ver a leitura da rede (não validada)</summary>
            <div className="mt-4 grid gap-6">
              <p className="text-sm">
                A rede indicou <strong>{r.network_text}</strong>, com probabilidade calculada de{" "}
                {formatarProbabilidade(r.probability)}.{" "}
                {foraDoDominio
                  ? "Essa leitura não tem desempenho conhecido em radiografias como esta e não deve ser usada para decidir."
                  : "Esse negativo não serve para descartar pneumonia: num hospital externo, o módulo deixou passar 91% das " +
                    "pneumonias, e a ferramenta não consegue reconhecer quando a radiografia vem de outro hospital."}
              </p>
              {leitura}
              {mapa}
              {notas}
            </div>
          </details>
        </>
      ) : (
        <>
          {leitura}
          <ListaAlertas alertas={r.alertas} />
          {mapa}
          {notas}
        </>
      )}

      <details className="border-t border-borda pt-4" data-abrir-ao-imprimir>
        <summary className="cursor-pointer text-sm font-medium text-texto-secundario hover:text-texto">
          Detalhes técnicos
        </summary>
        <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1.5 text-sm">
          <dt className="text-texto-secundario">Margem do conjunto</dt>
          <dd>
            <span className="font-mono">{formatarMargem(r.margin)}</span> (positivo a partir de{" "}
            <span className="font-mono">{formatarMargem(limiarMargem)}</span>, que equivale a{" "}
            {formatarProbabilidade(limiarP)}
            {local ? `, limiar de ${local.nome}` : ", limiar do treino"})
          </dd>
          <dt className="text-texto-secundario">Margem de cada rede</dt>
          <dd className="font-mono">{r.seed_margins.map(formatarMargem).join("  ")}</dd>
          <dt className="text-texto-secundario">Semelhança com o treino</dt>
          <dd>
            {r.domain.inside ? "dentro do domínio" : "fora do domínio"}: escore{" "}
            <span className="font-mono">{formatarNumero(r.domain.score, 2)}</span> (limiar{" "}
            <span className="font-mono">{formatarNumero(r.domain.threshold, 2)}</span>; mais distante do treino que{" "}
            {formatarComparacao(r.domain.percentile)} de validação)
            {!r.domain.decides && (
              <span className="block text-texto-secundario">
                Só informativo: este detector foi reprovado no teste pré-registrado (não reconheceu as radiografias de
                outro hospital) e não muda o resultado.
              </span>
            )}
          </dd>
          {local?.monitoramento && (
            <>
              <dt className="text-texto-secundario">Monitoramento</dt>
              <dd>
                {contagem(local.monitoramento.exames, "exame", "exames")} deste módulo em {local.nome} desde que a
                ferramenta foi aberta; janela atual:{" "}
                {contagem(local.monitoramento.janela_atual.positivos, "positivo", "positivos")} em{" "}
                {local.monitoramento.janela_atual.exames}. A cada {local.monitoramento.janela} exames, a validação local
                espera de {local.monitoramento.faixa_esperada[0]} a {local.monitoramento.faixa_esperada[1]} positivos.
              </dd>
            </>
          )}
          <dt className="text-texto-secundario">Arquivo</dt>
          <dd>
            {r.image_info.formato === "dicom" ? "DICOM" : "imagem"}, {r.image_info.largura} × {r.image_info.altura} px
            (proporção {formatarNumero(r.image_info.proporcao, 2)})
          </dd>
          {dicom.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-texto-secundario">DICOM: {k}</dt>
              <dd>{String(v)}</dd>
            </div>
          ))}
        </dl>
      </details>

      <div className="nao-imprimir flex flex-wrap gap-3 border-t border-borda pt-4">
        <button type="button" className="btn btn-secundario" onClick={onNova}>
          <RotateCcw className="size-4" aria-hidden="true" />
          Nova análise
        </button>
        <BotaoImprimir />
      </div>
    </article>
  );
}

/** Perfil do hospital reprovou o módulo (D7.34): sem probabilidade, mapa nem leitura da rede. */
function ResultadoNaoUsar({
  r,
  idade,
  arquivo,
  modulo,
  onNova,
  tituloRef,
}: {
  r: ResultadoRaioX;
  idade: string;
  arquivo?: string;
  modulo: string;
  onNova: () => void;
  tituloRef: React.RefObject<HTMLHeadingElement | null>;
}) {
  const v = r.site?.resumo;
  return (
    <article className="cartao grid gap-6 p-5 sm:p-6" aria-labelledby="frase-resultado">
      <CabecalhoImpressao
        titulo="resumo da radiografia de tórax"
        linhas={[arquivo && `Arquivo: ${arquivo}`, `Idade: ${idade}`, r.site && `Hospital: ${r.site.nome}`]}
      />
      <div className="min-w-0">
        <p className="text-xs text-texto-secundario">
          {modulo}, escolhido pela idade ({idade})
        </p>
        <h3 id="frase-resultado" ref={tituloRef} tabIndex={-1} className="mt-1 text-xl outline-none">
          {maiuscula(r.output_text)}
        </h3>
      </div>
      <ListaAlertas alertas={r.alertas} />
      <p className="text-sm text-texto-secundario">
        A ferramenta não calcula a leitura quando a validação local mostra que o módulo não funciona no hospital: um
        resultado nessas condições poderia ser tomado como válido. Leia a radiografia sem o apoio deste módulo.
      </p>
      {v && (
        <details className="border-t border-borda pt-4" data-abrir-ao-imprimir>
          <summary className="cursor-pointer text-sm font-medium text-texto-secundario hover:text-texto">
            Validação local em {r.site?.nome}
          </summary>
          <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1.5 text-sm">
            <dt className="text-texto-secundario">Data</dt>
            <dd>{formatarData(v.validado_em)}</dd>
            <dt className="text-texto-secundario">Amostra</dt>
            <dd>
              {v.n} radiografias, {v.positivos} com o achado
            </dd>
            <dt className="text-texto-secundario">AUC</dt>
            <dd>{formatarNumero(v.auc, 3)} (o mínimo para servir é 0,90)</dd>
            <dt className="text-texto-secundario">No limiar local</dt>
            <dd>
              sensibilidade {formatarNumero(v.sensibilidade, 2)} e especificidade {formatarNumero(v.especificidade, 2)}{" "}
              (o mínimo é 0,85 e 0,70)
            </dd>
          </dl>
        </details>
      )}
      <div className="nao-imprimir flex flex-wrap gap-3 border-t border-borda pt-4">
        <button type="button" className="btn btn-secundario" onClick={onNova}>
          <RotateCcw className="size-4" aria-hidden="true" />
          Nova análise
        </button>
        <BotaoImprimir />
      </div>
    </article>
  );
}
