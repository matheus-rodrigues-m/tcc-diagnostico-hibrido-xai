import { Calculator, Info, LoaderCircle, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router";
import { CampoNumerico, CampoOpcoes } from "../components/Campos";
import { checarNumero, lerNumero, NAO_INFORMADO } from "../lib/ficha";
import { Contribuicoes } from "../components/Contribuicoes";
import { EscalaFaixas } from "../components/Escalas";
import { ListaAlertas, Mensagem } from "../components/Mensagem";
import { BotaoImprimir, CabecalhoImpressao } from "../components/Impressao";
import { CabecalhoPagina } from "../components/Pagina";
import { api, ApiError } from "../lib/api";
import { contagem, formatarProbabilidade } from "../lib/format";
import { useCarga, useFocoAoMontar } from "../lib/hooks";
import type { Campo, DadosCardiacos, ExemploCardiaco, ResultadoCardiaco } from "../lib/types";
import { COR_ZONA, TITULO_ZONA } from "../lib/zonas";

// Tela de risco cardíaco (descoberta §10 e §11): ficha em 4 grupos à esquerda; resultado fixo à
// direita. Sem fluoroscopia ou cintilografia, o serviço usa o modelo reduzido (2.5b, D3.12).

type Valores = Record<string, string>;
type Fase =
  | { tipo: "vazio" }
  | { tipo: "calculando" }
  | { tipo: "resultado"; r: ResultadoCardiaco; dados: string }
  | { tipo: "erro"; mensagem: string };

function paraDados(campos: Campo[], valores: Valores): DadosCardiacos {
  const dados: DadosCardiacos = {};
  for (const c of campos) {
    const v = valores[c.campo] ?? "";
    if (c.tipo === "numero") dados[c.campo] = lerNumero(v);
    else dados[c.campo] = v === "" || v === NAO_INFORMADO ? null : Number(v);
  }
  return dados;
}

function deDados(campos: Campo[], dados: DadosCardiacos): Valores {
  const valores: Valores = {};
  for (const c of campos) {
    const v = dados[c.campo];
    valores[c.campo] =
      v === null || v === undefined ? (c.opcional ? NAO_INFORMADO : "") : c.tipo === "numero" ? String(v).replace(".", ",") : String(v);
  }
  return valores;
}

function validar(campos: Campo[], valores: Valores): Record<string, string> {
  const erros: Record<string, string> = {};
  for (const c of campos) {
    const v = valores[c.campo] ?? "";
    if (c.tipo === "numero") {
      const { erro } = checarNumero(c, v);
      if (erro) erros[c.campo] = erro;
    } else if (!c.opcional && v === "") {
      erros[c.campo] = "Escolha uma opção.";
    }
  }
  return erros;
}

export function RiscoCardiaco() {
  const campos = useCarga(api.campos);
  const exemplos = useCarga(api.exemplos);
  const [valores, setValores] = useState<Valores>({});
  const [tocados, setTocados] = useState<Set<string>>(new Set());
  const [errosServidor, setErrosServidor] = useState<Record<string, string>>({});
  const [fase, setFase] = useState<Fase>({ tipo: "vazio" });
  const [anuncio, setAnuncio] = useState("");
  const [parametros, setParametros] = useSearchParams();
  const exemploPedido = useRef(parametros.get("exemplo"));

  const lista = useMemo(() => (campos.estado === "pronto" ? campos.dados.campos : []), [campos]);
  const grupos = campos.estado === "pronto" ? campos.dados.grupos : [];
  const erros = useMemo(() => validar(lista, valores), [lista, valores]);
  const dadosAtuais = JSON.stringify(paraDados(lista, valores));
  const semExames = lista.length > 0 && ["ca", "thal"].some((k) => !valores[k] || valores[k] === NAO_INFORMADO);

  const erroVisivel = (k: string) => errosServidor[k] ?? (tocados.has(k) ? erros[k] : undefined);
  const mudar = (k: string, v: string) => {
    setValores((s) => ({ ...s, [k]: v }));
    setErrosServidor((s) => {
      const resto = { ...s };
      delete resto[k];
      return resto;
    });
  };
  const tocar = (k: string) => setTocados((s) => new Set(s).add(k));

  async function calcular(vals = valores) {
    const e = validar(lista, vals);
    if (Object.keys(e).length) {
      setTocados(new Set(lista.map((c) => c.campo)));
      const primeiro = lista.find((c) => e[c.campo]);
      setAnuncio(`Revise ${contagem(Object.keys(e).length, "campo", "campos")} antes de calcular.`);
      if (primeiro) document.getElementById(`campo-${primeiro.campo}`)?.focus();
      return;
    }
    const dados = paraDados(lista, vals);
    setFase({ tipo: "calculando" });
    setAnuncio("Calculando o risco…");
    try {
      const r = await api.cardiaco(dados);
      setFase({ tipo: "resultado", r, dados: JSON.stringify(dados) });
      setAnuncio(
        `Resultado: ${TITULO_ZONA[r.zone]}, probabilidade ${formatarProbabilidade(r.probability)}. ${contagem(r.alertas.length, "alerta", "alertas", "nenhum alerta")}.`,
      );
    } catch (err) {
      const mensagem = err instanceof Error ? err.message : String(err);
      if (err instanceof ApiError && err.campos.length) {
        const partes = mensagem.split("; ");
        const porCampo: Record<string, string> = {};
        err.campos.forEach((c, i) => (porCampo[c] = partes[i] ?? mensagem));
        setErrosServidor(porCampo);
      }
      setFase({ tipo: "erro", mensagem });
      setAnuncio(`Não foi possível calcular: ${mensagem}`);
    }
  }

  function preencher(ex: ExemploCardiaco) {
    const v = deDados(lista, ex.dados);
    setValores(v);
    setTocados(new Set());
    setErrosServidor({});
    void calcular(v);
  }

  function limpar() {
    setValores({});
    setTocados(new Set());
    setErrosServidor({});
    setFase({ tipo: "vazio" });
    setAnuncio("Ficha limpa.");
    requestAnimationFrame(() => document.getElementById(`campo-${lista[0]?.campo}`)?.focus());
  }

  useEffect(() => {
    const id = exemploPedido.current;
    if (!id || exemplos.estado !== "pronto" || campos.estado !== "pronto") return;
    exemploPedido.current = null; // consumido uma vez só
    setParametros({}, { replace: true });
    const ex = exemplos.dados.cardiaco.find((e) => e.id === id);
    if (ex) preencher(ex);
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- dispara só quando ficha e exemplos chegam
  }, [exemplos.estado, campos.estado]);

  function enviar(e: FormEvent) {
    e.preventDefault();
    void calcular();
  }

  return (
    <div>
      <CabecalhoPagina titulo="Risco cardíaco">
        Estima a probabilidade de doença coronariana (estenose acima de 50% em pelo menos um vaso) em adultos
        encaminhados para investigação.
      </CabecalhoPagina>
      <p className="sr-only" aria-live="polite" role="status">
        {anuncio}
      </p>

      {campos.estado === "carregando" && <p className="text-texto-secundario">Carregando a ficha…</p>}
      {campos.estado === "erro" && (
        <Mensagem nivel="alerta" titulo="Não foi possível carregar a ficha" papel="alert">
          <p>{campos.erro.message}</p>
          <button type="button" className="btn btn-secundario mt-2" onClick={campos.recarregar}>
            Tentar de novo
          </button>
        </Mensagem>
      )}

      {campos.estado === "pronto" && (
        <div className="grade-pagina grid grid-cols-1 items-start gap-6 lg:grid-cols-[1fr_minmax(21rem,26rem)]">
          <form onSubmit={enviar} noValidate className="nao-imprimir grid gap-5" aria-label="Ficha do paciente">
            {grupos.map((g) => (
              <fieldset key={g} className="cartao grid gap-4 p-5">
                <legend className="float-left mb-1 text-lg font-semibold">{g}</legend>
                <div className="clear-both grid gap-x-5 gap-y-4 sm:grid-cols-2">
                  {lista
                    .filter((c) => c.grupo === g)
                    .map((c) =>
                      c.tipo === "numero" ? (
                        <CampoNumerico
                          key={c.campo}
                          campo={c}
                          valor={valores[c.campo] ?? ""}
                          erro={erroVisivel(c.campo)}
                          aviso={tocados.has(c.campo) ? checarNumero(c, valores[c.campo] ?? "").aviso : undefined}
                          onChange={(v) => mudar(c.campo, v)}
                          onBlur={() => tocar(c.campo)}
                        />
                      ) : (
                        <CampoOpcoes
                          key={c.campo}
                          campo={c}
                          valor={valores[c.campo] ?? (c.opcional ? NAO_INFORMADO : "")}
                          erro={erroVisivel(c.campo)}
                          onChange={(v) => {
                            mudar(c.campo, v);
                            tocar(c.campo);
                          }}
                        />
                      ),
                    )}
                </div>
                {g === grupos[grupos.length - 1] && semExames && (
                  <Mensagem nivel="nota">
                    <p>
                      Sem a fluoroscopia e a cintilografia, a estimativa usa o modelo reduzido, menos preciso. Se os exames
                      existirem, informe-os.
                    </p>
                  </Mensagem>
                )}
              </fieldset>
            ))}

            <div className="flex flex-wrap items-center gap-3">
              <button type="submit" className="btn btn-primario" disabled={fase.tipo === "calculando"}>
                <Calculator className="size-4" aria-hidden="true" />
                {fase.tipo === "calculando" ? "Calculando…" : "Calcular risco"}
              </button>
              <button type="button" className="btn btn-secundario" onClick={limpar}>
                <RotateCcw className="size-4" aria-hidden="true" />
                Limpar ficha
              </button>
            </div>

            {exemplos.estado === "pronto" && exemplos.dados.cardiaco.length > 0 && (
              <details className="border-t border-borda pt-4">
                <summary className="cursor-pointer text-sm font-medium text-texto-secundario hover:text-texto">
                  Preencher com um exemplo público (Cleveland)
                </summary>
                <ul className="mt-3 grid gap-1 sm:grid-cols-2">
                  {exemplos.dados.cardiaco.map((ex) => (
                    <li key={ex.id}>
                      <button
                        type="button"
                        className="w-full rounded-controle px-2 py-1.5 text-left text-sm hover:bg-superficie-realce"
                        onClick={() => preencher(ex)}
                      >
                        <span className="font-medium">{ex.id}</span>
                        <span className="text-texto-secundario">: {ex.titulo}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </form>

          <section aria-labelledby="titulo-resultado-c" aria-busy={fase.tipo === "calculando"} className="min-w-0 lg:sticky lg:top-20">
            <h2 id="titulo-resultado-c" className="sr-only">
              Resultado
            </h2>
            {fase.tipo === "vazio" && (
              <div className="cartao grid min-h-60 place-items-center p-8 text-center">
                <div className="max-w-xs">
                  <p className="font-semibold">O resultado aparece aqui</p>
                  <p className="mt-1 text-sm text-texto-secundario">
                    Preencha a ficha e calcule. Você verá a probabilidade, a faixa de risco e o que mais pesou na estimativa.
                  </p>
                </div>
              </div>
            )}
            {fase.tipo === "calculando" && (
              <div className="cartao grid min-h-60 place-items-center p-8">
                <LoaderCircle className="size-8 animate-spin text-marca motion-reduce:animate-none" aria-hidden="true" />
              </div>
            )}
            {fase.tipo === "erro" && (
              <Mensagem nivel="alerta" titulo="Não foi possível calcular" papel="alert">
                <p>{fase.mensagem}</p>
              </Mensagem>
            )}
            {fase.tipo === "resultado" && (
              <ResultadoCartao key={fase.dados} r={fase.r} desatualizado={fase.dados !== dadosAtuais} onRecalcular={() => void calcular()} />
            )}
          </section>
        </div>
      )}
    </div>
  );
}

function ResultadoCartao({
  r,
  desatualizado,
  onRecalcular,
}: {
  r: ResultadoCardiaco;
  desatualizado: boolean;
  onRecalcular: () => void;
}) {
  const tituloRef = useFocoAoMontar<HTMLHeadingElement>();
  const escala = Math.max(...r.contributions.map((c) => Math.abs(c.logodds)));
  const notas = Object.values(r.notes);
  return (
    <article className="cartao grid gap-5 p-5" aria-labelledby="zona-resultado">
      <CabecalhoImpressao
        titulo="resumo do risco cardíaco"
        linhas={[
          desatualizado ? "Atenção: a ficha mudou depois deste cálculo; este resultado é da ficha anterior." : null,
          `Os ${r.contributions.length} dados usados estão em "Todas as contribuições".`,
        ]}
      />
      {desatualizado && (
        <Mensagem nivel="atencao" titulo="A ficha mudou depois do cálculo">
          <p>Este resultado é da ficha anterior.</p>
          <button type="button" className="btn btn-secundario mt-2" onClick={onRecalcular}>
            Calcular de novo
          </button>
        </Mensagem>
      )}
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-xs text-texto-secundario">
            {r.model === "completo" ? "Modelo completo, com os 13 dados" : "Modelo reduzido, sem fluoroscopia e cintilografia"}
          </p>
          <h3 id="zona-resultado" ref={tituloRef} tabIndex={-1} className="mt-1 text-xl outline-none">
            {TITULO_ZONA[r.zone]}
          </h3>
        </div>
        <div className="text-right">
          <p className="text-destaque font-semibold tracking-[-0.02em]">{formatarProbabilidade(r.probability)}</p>
          <p className="mt-1 text-xs text-texto-secundario">probabilidade de doença</p>
        </div>
      </div>

      <EscalaFaixas p={r.probability} tBaixo={r.t_low} tAlto={r.t_high} zona={r.zone} />
      {/* a frase da faixa só aparece quando diz mais que o título (indeterminado) */}
      {r.zone_text.toLocaleLowerCase("pt-BR") !== TITULO_ZONA[r.zone].toLocaleLowerCase("pt-BR") && (
        <p className="flex items-center gap-2 rounded-controle bg-superficie-realce px-3 py-2 text-sm">
          <span className={`size-3 shrink-0 rounded-[3px] ${COR_ZONA[r.zone]}`} aria-hidden="true" />
          {r.zone_text}.
        </p>
      )}

      <ListaAlertas alertas={r.alertas} />

      <div className="grid gap-3">
        <h4 className="text-sm font-semibold">O que mais pesou nesta estimativa</h4>
        <Contribuicoes itens={r.top3} escala={escala} rotulo="Três maiores contribuições" />
        <p className="text-xs text-texto-terciario">{r.explanation_caption}</p>
      </div>

      <details className="border-t border-borda pt-4" data-abrir-ao-imprimir>
        <summary className="cursor-pointer text-sm font-medium text-texto-secundario hover:text-texto">
          Ver as {r.contributions.length} contribuições
        </summary>
        <div className="mt-4 grid gap-4">
          <Contribuicoes itens={r.contributions} escala={escala} rotulo="Todas as contribuições" />
          {notas.length > 0 && (
            <ul className="grid gap-2" aria-label="Notas sobre as contribuições">
              {notas.map((n) => (
                <li key={n} className="flex gap-2 text-sm text-texto-secundario">
                  <Info className="mt-0.5 size-4 shrink-0 text-nota-icone" strokeWidth={1.75} aria-hidden="true" />
                  <span>{n}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </details>
      <div className="nao-imprimir border-t border-borda pt-4">
        <BotaoImprimir />
      </div>
    </article>
  );
}
