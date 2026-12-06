import { BookOpenCheck, HeartPulse, House, Moon, ScanLine, Sun } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { useApp } from "../lib/app";
import { useAtalhos } from "../lib/atalhos";
import { useImpressao } from "../lib/impressao";
import { useTema } from "../lib/tema";
import { EstadoModelos } from "./EstadoModelos";
import { MenuAcessibilidade } from "./MenuAcessibilidade";
import { Simbolo } from "./Simbolo";

// Arquitetura da informação (descoberta §11): barra com marca, 4 destinos, estado dos modelos,
// tema e acessibilidade (7.9); rodapé fixo e discreto com o aviso "apoio à decisão, não
// diagnóstico". Atalhos Alt+1…4 (páginas) e Alt+0 (menu de acessibilidade).
const DESTINOS = [
  { para: "/", rotulo: "Início", Icone: House },
  { para: "/raio-x", rotulo: "Raio-X", Icone: ScanLine },
  { para: "/risco-cardiaco", rotulo: "Risco cardíaco", Icone: HeartPulse },
  { para: "/modelos", rotulo: "Modelos e evidências", curto: "Modelos", Icone: BookOpenCheck },
];

const AVISO_PADRAO =
  "Apoio à decisão, não diagnóstico. Ferramenta acadêmica (TCC, UFSJ), sem registro na ANVISA; " +
  "a decisão clínica é do profissional que interpreta o exame.";

function BotaoTema() {
  const { tema, alternar } = useTema();
  const rotulo = tema === "escuro" ? "Usar tema claro" : "Usar tema escuro";
  const Icone = tema === "escuro" ? Sun : Moon;
  return (
    <button type="button" className="btn btn-icone" onClick={alternar} aria-label={rotulo} title={rotulo}>
      <Icone className="size-5" strokeWidth={1.75} aria-hidden="true" />
    </button>
  );
}

export function Layout() {
  const { status, conteudo } = useApp();
  const local = useLocation();
  const principal = useRef<HTMLElement>(null);
  const primeiraVez = useRef(true);
  const navegar = useNavigate();
  const [menuAberto, setMenuAberto] = useState(false);
  const irPara = useCallback((destino: string) => void navegar(destino), [navegar]);
  const abrirMenu = useCallback(() => setMenuAberto(true), []);
  useAtalhos(irPara, abrirMenu);
  useImpressao();

  // ao trocar de página, o foco vai para o conteúdo (leitor de tela anuncia a página nova)
  useEffect(() => {
    if (primeiraVez.current) {
      primeiraVez.current = false;
      return;
    }
    principal.current?.focus();
    window.scrollTo(0, 0);
  }, [local.pathname]);

  return (
    <div className="flex min-h-dvh flex-col">
      <a
        href="#conteudo"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-3 focus:z-50 focus:rounded-controle focus:bg-marca-fundo focus:px-4 focus:py-2 focus:text-marca-texto"
      >
        Pular para o conteúdo
      </a>
      <header className="nao-imprimir sticky top-0 z-40 border-b border-borda bg-superficie">
        <div className="barra-topo mx-auto flex max-w-[var(--layout-largura-conteudo)] flex-wrap items-center gap-x-6 px-4 sm:px-6 md:h-14 md:flex-nowrap">
          <Link to="/" className="flex h-14 shrink-0 items-center gap-2.5 font-semibold tracking-[-0.01em] text-texto">
            <Simbolo />
            <span>Segunda Leitura</span>
          </Link>
          <nav aria-label="Principal" className="barra-nav order-last -mx-4 h-11 w-[calc(100%+2rem)] overflow-x-auto border-t border-borda px-1 md:order-none md:mx-0 md:h-full md:w-auto md:min-w-0 md:flex-1 md:border-t-0 md:px-0">
            <ul className="flex h-full items-stretch gap-1">
              {DESTINOS.map(({ para, rotulo, curto, Icone }) => (
                <li key={para} className="flex">
                  <NavLink
                    to={para}
                    end={para === "/"}
                    aria-label={curto ? rotulo : undefined}
                    className={({ isActive }) =>
                      `flex items-center gap-2 whitespace-nowrap border-b-2 px-2.5 text-sm font-medium sm:px-3 ${
                        isActive
                          ? "border-marca text-texto"
                          : "border-transparent text-texto-secundario hover:text-texto"
                      }`
                    }
                  >
                    {/* 7.11: no celular, só o nome (os 4 destinos cabem na barra) */}
                    <Icone className="size-4 max-sm:hidden" strokeWidth={1.75} aria-hidden="true" />
                    {/* 7.11: no celular o rótulo longo saía cortado da barra; o curto cabe, e o
                        nome acessível continua o completo */}
                    {curto ? (
                      <>
                        <span className="max-sm:hidden">{rotulo}</span>
                        <span className="sm:hidden">{curto}</span>
                      </>
                    ) : (
                      <span>{rotulo}</span>
                    )}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
          <div className="barra-acoes ml-auto flex shrink-0 items-center gap-2 md:ml-0">
            <EstadoModelos />
            <BotaoTema />
            <MenuAcessibilidade aberto={menuAberto} aoMudar={setMenuAberto} />
          </div>
        </div>
      </header>

      <main
        id="conteudo"
        ref={principal}
        tabIndex={-1}
        className="mx-auto w-full max-w-[var(--layout-largura-conteudo)] flex-1 px-4 py-8 outline-none sm:px-6"
      >
        <Outlet />
      </main>

      <footer className="border-t border-borda bg-superficie">
        <div className="mx-auto flex max-w-[var(--layout-largura-conteudo)] flex-wrap items-baseline justify-between gap-x-6 gap-y-1 px-4 py-3 text-xs text-texto-secundario sm:px-6">
          <p>{conteudo?.aviso ?? AVISO_PADRAO}</p>
          <p className="text-texto-terciario">Versão {status?.versao ?? "—"}</p>
        </div>
      </footer>
    </div>
  );
}
