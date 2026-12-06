import * as Tabs from "@radix-ui/react-tabs";
import { HeartPulse, ScanLine } from "lucide-react";
import { useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Mensagem } from "../components/Mensagem";
import { CabecalhoPagina } from "../components/Pagina";
import { api } from "../lib/api";
import { useApp } from "../lib/app";
import { formatarNumero, formatarPorcento, maiuscula } from "../lib/format";
import { useCarga } from "../lib/hooks";
import type { Modulo } from "../lib/types";

// Modelos e evidências (descoberta §10; Abgrall et al. 2024, Tab. 1): para quem cada módulo
// serve, desempenho, limites, fichas completas versionadas (D6.5), explicações (D3.15, D5.43) e
// integridade dos arquivos (D6.6).
const NOME_CURTO: Record<Modulo["id"], string> = {
  raiox_pediatrico: "Raio-X pediátrico",
  raiox_adulto: "Raio-X adulto",
  cardiaco_completo: "Cardíaco completo",
  cardiaco_reduzido: "Cardíaco reduzido",
};

/** Texto curto com **negrito** em markdown, sem parágrafo em volta. */
function Inline({ texto }: { texto: string }) {
  return <Markdown components={{ p: ({ children }) => <>{children}</> }}>{texto}</Markdown>;
}

function CartaoModulo({ m, onFicha }: { m: Modulo; onFicha: () => void }) {
  const Icone = m.tipo === "raio-x" ? ScanLine : HeartPulse;
  const d = m.desempenho;
  return (
    <article className="cartao flex flex-col gap-4 p-5" aria-labelledby={`mod-${m.id}`}>
      <div className="flex items-start gap-3">
        <span className="grid size-9 shrink-0 place-items-center rounded-controle bg-marca-suave text-marca">
          <Icone className="size-5" strokeWidth={1.75} aria-hidden="true" />
        </span>
        <div>
          <h3 id={`mod-${m.id}`} className="text-base">
            {NOME_CURTO[m.id]}
          </h3>
          <p className="text-xs text-texto-secundario">{m.titulo}</p>
        </div>
      </div>
      <dl className="grid gap-3 text-sm">
        <div>
          <dt className="font-medium">Para quem</dt>
          <dd className="text-texto-secundario">{maiuscula(m.para_quem)}</dd>
        </div>
        <div>
          <dt className="font-medium">Desempenho</dt>
          <dd>
            <span className="grid grid-cols-3 gap-2 py-1">
              {[
                ["AUC", formatarNumero(d.auc, 2)],
                ["Sensibilidade", d.sensibilidade == null ? "—" : formatarPorcento(d.sensibilidade)],
                ["Especificidade", d.especificidade == null ? "—" : formatarPorcento(d.especificidade)],
              ].map(([k, v]) => (
                <span key={k} className="rounded-controle bg-superficie-realce px-2 py-1.5">
                  <span className="block text-lg font-semibold leading-tight">{v}</span>
                  <span className="block text-xs text-texto-secundario">{k}</span>
                </span>
              ))}
            </span>
            <span className="text-xs text-texto-terciario">{maiuscula(d.conjunto)}</span>
          </dd>
        </div>
        <div>
          <dt className="font-medium">Principais limites</dt>
          <dd>
            <ul className="mt-1 grid gap-1 text-texto-secundario">
              {m.limites.map((l) => (
                <li key={l} className="border-l-2 border-borda-forte pl-2">
                  <Inline texto={l} />
                </li>
              ))}
            </ul>
          </dd>
        </div>
        <div>
          <dt className="font-medium">Não usar</dt>
          <dd>
            <ul className="mt-1 grid gap-1 text-texto-secundario">
              {m.nao_usar.map((l) => (
                <li key={l} className="border-l-2 border-alerta-borda pl-2">
                  <Inline texto={l} />
                </li>
              ))}
            </ul>
          </dd>
        </div>
      </dl>
      <button type="button" className="btn btn-secundario mt-auto self-start" onClick={onFicha}>
        Ler a ficha completa
      </button>
    </article>
  );
}

function Ficha({ id }: { id: string }) {
  const ficha = useCarga(() => api.ficha(id));
  if (ficha.estado === "carregando") return <p className="text-sm text-texto-secundario">Carregando a ficha…</p>;
  if (ficha.estado === "erro")
    return (
      <Mensagem nivel="alerta" titulo="Não foi possível carregar a ficha">
        <p>{ficha.erro.message}</p>
      </Mensagem>
    );
  return (
    <div className="prosa">
      <Markdown remarkPlugins={[remarkGfm]} components={COMPONENTES_FICHA}>
        {ficha.dados.markdown}
      </Markdown>
    </div>
  );
}

export function Modelos() {
  const modelos = useCarga(api.modelos);
  const { status } = useApp();
  const [aba, setAba] = useState<Modulo["id"]>("raiox_pediatrico");

  const abrirFicha = (id: Modulo["id"]) => {
    setAba(id);
    requestAnimationFrame(() => {
      const el = document.getElementById("fichas");
      // "reduzir movimento" (sistema ou menu da 7.9) → sem rolagem animada
      const reduzir =
        document.documentElement.dataset.movimento === "reduzido" ||
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      el?.scrollIntoView({ behavior: reduzir ? "auto" : "smooth", block: "start" });
      document.querySelector<HTMLElement>(`[data-aba="${id}"]`)?.focus();
    });
  };

  return (
    <div className="grid grid-cols-1 gap-12">
      <div>
        <CabecalhoPagina titulo="Modelos e evidências">
          Para quem cada módulo foi feito, como se saiu nos testes e onde não deve ser usado. Os números vêm dos arquivos
          versionados de cada modelo.
        </CabecalhoPagina>
        {status &&
          (status.integridade_ok ? (
            <Mensagem nivel="sucesso" titulo="Integridade conferida">
              <p>Os arquivos dos 4 modelos batem com o SHA-256 registrado no índice.</p>
            </Mensagem>
          ) : (
            <Mensagem nivel="alerta" titulo="Problema de integridade nos modelos">
              <ul>
                {status.problemas_integridade.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </Mensagem>
          ))}
      </div>

      {modelos.estado === "carregando" && <p className="text-texto-secundario">Carregando os modelos…</p>}
      {modelos.estado === "erro" && (
        <Mensagem nivel="alerta" titulo="Não foi possível carregar os modelos" papel="alert">
          <p>{modelos.erro.message}</p>
        </Mensagem>
      )}

      {modelos.estado === "pronto" && (
        <>
          <section aria-labelledby="titulo-modulos" className="grid grid-cols-1 gap-4">
            <h2 id="titulo-modulos" className="text-xl">
              Os quatro módulos
            </h2>
            <div className="grid gap-4 md:grid-cols-2">
              {modelos.dados.modulos.map((m) => (
                <CartaoModulo key={m.id} m={m} onFicha={() => abrirFicha(m.id)} />
              ))}
            </div>
          </section>

          <section id="fichas" aria-labelledby="titulo-fichas" className="grid grid-cols-1 scroll-mt-20 gap-4">
            <h2 id="titulo-fichas" className="text-xl">
              Fichas completas
            </h2>
            <Tabs.Root value={aba} onValueChange={(v) => setAba(v as Modulo["id"])} className="cartao">
              <Tabs.List aria-label="Ficha do módulo" className="flex overflow-x-auto border-b border-borda px-2">
                {modelos.dados.modulos.map((m) => (
                  <Tabs.Trigger
                    key={m.id}
                    data-aba={m.id}
                    value={m.id}
                    className="whitespace-nowrap border-b-2 border-transparent px-3 py-3 text-sm font-medium text-texto-secundario hover:text-texto data-[state=active]:border-marca data-[state=active]:text-texto"
                  >
                    {NOME_CURTO[m.id]}
                  </Tabs.Trigger>
                ))}
              </Tabs.List>
              {modelos.dados.modulos.map((m) => (
                <Tabs.Content key={m.id} value={m.id} className="p-5 sm:p-6">
                  <Ficha id={m.id} />
                </Tabs.Content>
              ))}
            </Tabs.Root>
          </section>

          <section aria-labelledby="titulo-explicacoes" className="grid grid-cols-1 gap-6">
            <h2 id="titulo-explicacoes" className="text-xl">
              Como ler as explicações
            </h2>
            <div className="grid gap-4 lg:grid-cols-2">
              <article className="cartao grid content-start gap-3 p-5 text-sm">
                <h3 className="text-base">Cardíaco: o SHAP conferido pelo LIME</h3>
                <p className="text-texto-secundario">
                  A explicação da tela é o SHAP exato da regressão logística. O LIME, um método independente, foi aplicado
                  aos 303 pacientes como validação cruzada:
                </p>
                <ul className="grid gap-1 text-texto-secundario">
                  <li>
                    Ordem global das variáveis: Spearman <strong className="text-texto">{formatarNumero(modelos.dados.lime.spearman_global, 2)}</strong> entre os
                    dois métodos.
                  </li>
                  <li>
                    Sinal das 3 maiores contribuições: igual em{" "}
                    <strong className="text-texto">{formatarPorcento(modelos.dados.lime.sinal_top3_igual)}</strong> dos pacientes.
                  </li>
                  <li>
                    Variável principal: igual em só{" "}
                    <strong className="text-texto">{formatarPorcento(modelos.dados.lime.principal_igual)}</strong>. O LIME padrão aponta
                    "vasos" como principal em {formatarPorcento(modelos.dados.lime.lime_principal_vasos)} dos pacientes, porque a
                    vizinhança que ele amostra é quase global.
                  </li>
                </ul>
                <p>Por isso a tela mostra as 3 maiores contribuições, sem eleger um fator principal.</p>
              </article>
              <article className="cartao grid content-start gap-3 p-5 text-sm">
                <h3 className="text-base">Raio-X: o que o mapa de evidência mostra e o que não mostra</h3>
                <ul className="grid gap-2 text-texto-secundario">
                  <li>
                    <strong className="text-texto">Muda quando os pesos da rede são trocados por aleatórios</strong> (teste de
                    sanidade aprovado): depende do que a rede aprendeu.
                  </li>
                  <li>
                    <strong className="text-texto">Pode parecer plausível mesmo quando a decisão veio do enquadramento:</strong> com
                    faixas cinza fora dos pulmões, a especificidade da rede de referência caiu de 0,99 para 0,25, e o mapa
                    continuou apontando para os pulmões.
                  </li>
                  <li>
                    <strong className="text-texto">Um segundo método (oclusão por borramento)</strong> concorda só moderadamente
                    (Spearman ≈ 0,3). Os dois põem a evidência nos pulmões, e nenhum revela o atalho do enquadramento.
                  </li>
                  <li>
                    <strong className="text-texto">Redes diferentes dão mapas diferentes</strong> para a mesma imagem
                    (concordância 0,45–0,48): o mapa explica o modelo, não a doença.
                  </li>
                </ul>
              </article>
            </div>
            {modelos.dados.figuras.length > 0 && (
              <div className="grid gap-4 md:grid-cols-2">
                {modelos.dados.figuras.map((f) => (
                  <figure key={f.nome} className="cartao overflow-hidden">
                    <img
                      src={`/api/figuras/${f.nome}`}
                      alt={f.legenda}
                      loading="lazy"
                      className="w-full bg-[white]"
                    />
                    <figcaption className="border-t border-borda px-4 py-2 text-xs text-texto-secundario">{f.legenda}</figcaption>
                  </figure>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

/** A ficha (markdown) começa em "#": dentro da seção "Fichas completas" (h2), os títulos descem
 * dois níveis, para a página ter um só h1 e a hierarquia que o leitor de tela usa (7.11). */
const COMPONENTES_FICHA = {
  table: TabelaRolavel,
  h1: ({ children }: { children?: React.ReactNode }) => <h3>{children}</h3>,
  h2: ({ children }: { children?: React.ReactNode }) => <h4>{children}</h4>,
  h3: ({ children }: { children?: React.ReactNode }) => <h5>{children}</h5>,
};

/** Tabela larga das fichas: rola dentro do próprio quadro (WCAG 1.4.10 admite rolagem em
 * tabelas) e o quadro recebe o foco, para rolar também pelo teclado (2.1.1; 7.9). */
function TabelaRolavel({ children }: { children?: React.ReactNode }) {
  return (
    <div className="tabela-rolavel" tabIndex={0} role="region" aria-label="Tabela (role para os lados para ver todas as colunas)">
      <table>{children}</table>
    </div>
  );
}
