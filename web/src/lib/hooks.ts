import { useCallback, useEffect, useRef, useState } from "react";

export type Carga<T> =
  | { estado: "carregando"; dados?: undefined; erro?: undefined }
  | { estado: "pronto"; dados: T; erro?: undefined }
  | { estado: "erro"; dados?: undefined; erro: Error };

/** Busca dados ao montar (e de novo com `recarregar`); ignora respostas de buscas antigas. */
export function useCarga<T>(buscar: () => Promise<T>): Carga<T> & { recarregar: () => void } {
  const [carga, setCarga] = useState<Carga<T>>({ estado: "carregando" });
  const [versao, setVersao] = useState(0);
  const buscarRef = useRef(buscar);

  useEffect(() => {
    buscarRef.current = buscar;
  });

  useEffect(() => {
    let vivo = true;
    buscarRef.current().then(
      (dados) => vivo && setCarga({ estado: "pronto", dados }),
      (erro: Error) => vivo && setCarga({ estado: "erro", erro }),
    );
    return () => {
      vivo = false;
    };
  }, [versao]);

  const recarregar = useCallback(() => {
    setCarga({ estado: "carregando" });
    setVersao((v) => v + 1);
  }, []);
  return { ...carga, recarregar };
}

/** Título da aba por página (WCAG 2.4.2). */
export function useTituloPagina(titulo: string) {
  useEffect(() => {
    document.title = titulo ? `${titulo} · Segunda Leitura` : "Segunda Leitura";
  }, [titulo]);
}

/** Foca o elemento ao montar: o título de um resultado novo recebe o foco (o leitor de tela lê o
 *  resultado e o teclado continua dali). Ao montar, e não por temporizador, para não falhar
 *  quando o navegador demora a desenhar. */
export function useFocoAoMontar<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  useEffect(() => {
    ref.current?.focus();
  }, []);
  return ref;
}
