import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, ApiError } from "./api";
import { Ctx } from "./app";
import type { Conteudo, Status } from "./types";

// Estado dos modelos sempre visível (heurística 1 da beta): consulta /api/status a cada 1,5 s
// enquanto algo carrega ou o servidor não responde; depois, a cada 30 s.
const RAPIDO_MS = 1500;
const LENTO_MS = 30000;

export function ProvedorApp({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [semServidor, setSemServidor] = useState(false);
  const [conteudo, setConteudo] = useState<Conteudo | null>(null);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    let vivo = true;
    const consultar = async () => {
      let espera = LENTO_MS;
      try {
        const s = await api.status();
        if (!vivo) return;
        setStatus(s);
        setSemServidor(false);
        if (Object.values(s.modelos).includes("carregando")) espera = RAPIDO_MS;
        if (!conteudoCarregado.current) {
          api.conteudo().then((c) => {
            if (vivo) {
              conteudoCarregado.current = true;
              setConteudo(c);
            }
          }, () => undefined);
        }
      } catch (e) {
        if (!vivo) return;
        setSemServidor(e instanceof ApiError && e.status === 0);
        espera = RAPIDO_MS;
      }
      if (vivo) timer.current = window.setTimeout(consultar, espera);
    };
    const conteudoCarregado = { current: false };
    void consultar();
    return () => {
      vivo = false;
      window.clearTimeout(timer.current);
    };
  }, []);

  return <Ctx.Provider value={{ status, semServidor, conteudo }}>{children}</Ctx.Provider>;
}
