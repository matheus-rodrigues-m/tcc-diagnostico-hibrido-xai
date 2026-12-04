"""Inicia a ferramenta localmente (etapa 7.6): API + interface web num só processo.

Uso:
    python -m tcc_diag.web                 # http://127.0.0.1:8000 e abre o navegador
    python -m tcc_diag.web --porta 8080 --sem-navegador
    python -m tcc_diag.web --cpu           # força a CPU

Escuta só em 127.0.0.1 por padrão: a ferramenta roda no próprio computador, sem expor nada à
rede (D7.18). `--rede` permite uso a partir de outros computadores da rede do hospital.
"""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from tcc_diag.web.api import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--porta", type=int, default=8000)
    ap.add_argument("--cpu", action="store_true", help="não usar a GPU")
    ap.add_argument("--rede", action="store_true",
                    help="aceitar conexões de outros computadores (0.0.0.0)")
    ap.add_argument("--sem-navegador", action="store_true")
    a = ap.parse_args()
    host = "0.0.0.0" if a.rede else "127.0.0.1"
    url = f"http://127.0.0.1:{a.porta}"
    if not a.sem_navegador:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Ferramenta de apoio ao diagnóstico em {url} (Ctrl+C para encerrar)")
    uvicorn.run(create_app("cpu" if a.cpu else "auto"), host=host, port=a.porta,
                log_level="warning")


if __name__ == "__main__":
    main()
