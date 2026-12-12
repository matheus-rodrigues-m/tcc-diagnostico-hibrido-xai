"""Refaz o registro visual da versão 1.0: prints, resumos em PDF e comparações com a beta.

Uso:
    python scripts/prints_versao_1_0.py            # servidor na GPU, como os prints de 2026-12-10
    python scripts/prints_versao_1_0.py --cpu
    python scripts/prints_versao_1_0.py --alta     # só as telas 04 e 14, com o dobro de pixels
    python scripts/prints_versao_1_0.py --alta --tema claro   # as mesmas, no tema claro

Sobe o servidor local numa porta própria, espera os modelos, chama `prints_versao_1_0.mjs`
(Playwright + Edge: 21 prints e 2 resumos em PDF em `docs/versao_1_0/`), desliga o servidor e
monta as comparações lado a lado com a beta (`comparacao_04/05/14.png`). Os prints da beta
(`docs/versao_beta_streamlit/`, Streamlit) não são refeitos: são o registro do "antes".
Com `--alta`, grava só as telas 04 e 14 com o dobro de pixels em `docs/versao_1_0/alta_resolucao/`:
são as capturas da interface das figuras do texto (etapa 8.2), que pedem 300 dpi em 16 cm.
Com `--tema claro`, as telas saem no tema claro (para documento impresso em fundo branco) e
vão para `docs/versao_1_0/alta_resolucao_claro/` (com `--alta`) ou `docs/versao_1_0/tema_claro/`.
Requer o Edge instalado e `npm install` em `web/`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

from tcc_diag.paths import PROJECT_ROOT

OUT = PROJECT_ROOT / "docs" / "versao_1_0"
BETA = PROJECT_ROOT / "docs" / "versao_beta_streamlit"
CASOS = PROJECT_ROOT / "casos_teste"
PORTA = 8765

# comparações: cada lado com 900 px de largura, corte em 1.300 px de altura, título em cima
COMPARACOES = ("04_raio_x_pneumonia", "05_raio_x_falso_positivo_nota", "14_cardiaco_resultado")
LADO, VAO, TOPO, ALTURA = 900, 30, 60, 1300
TITULOS = ("Beta (Streamlit, 7.4)", "Versão 1.0 (web, 7.13)")
FONTE = "C:/Windows/Fonts/segoeuib.ttf"


def esperar_modelos(timeout: float = 300) -> str:
    """Espera o servidor responder com os dois módulos prontos; devolve o dispositivo."""
    fim = time.monotonic() + timeout
    while time.monotonic() < fim:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORTA}/api/status", timeout=5) as r:
                st = json.load(r)
            if set(st["modelos"].values()) == {"pronto"}:
                return st["dispositivo"]
            if "indisponivel" in st["modelos"].values():
                raise SystemExit(f"modelos indisponíveis: {st['erros']}")
        except OSError:
            pass  # servidor ainda subindo
        time.sleep(2)
    raise SystemExit("o servidor não ficou pronto a tempo")


def comparacoes() -> None:
    fonte = ImageFont.truetype(FONTE, 34)
    for nome in COMPARACOES:
        lados = []
        for pasta in (BETA, OUT):
            im = Image.open(pasta / f"{nome}.png").convert("RGB")
            im = im.resize((LADO, round(im.height * LADO / im.width)), Image.LANCZOS)
            lados.append(im.crop((0, 0, LADO, min(im.height, ALTURA))))
        tela = Image.new("RGB", (2 * LADO + VAO, TOPO + max(i.height for i in lados)), "white")
        d = ImageDraw.Draw(tela)
        for k, (im, titulo) in enumerate(zip(lados, TITULOS, strict=True)):
            x = k * (LADO + VAO)
            tela.paste(im, (x, TOPO))
            d.text((x + 10, 12), titulo, fill="black", font=fonte)
        destino = OUT / f"comparacao_{nome[:2]}.png"
        tela.save(destino, optimize=True)
        print(destino.name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu", action="store_true", help="servidor na CPU (padrão: GPU)")
    ap.add_argument("--alta", action="store_true",
                    help="só as telas 04 e 14, com o dobro de pixels")
    ap.add_argument("--tema", choices=("escuro", "claro"), default="escuro",
                    help="tema da interface nas capturas (padrão: escuro, o da ferramenta)")
    args = ap.parse_args()

    cmd = [sys.executable, "-m", "tcc_diag.web", "--porta", str(PORTA), "--sem-navegador"]
    servidor = subprocess.Popen(cmd + (["--cpu"] if args.cpu else []), cwd=PROJECT_ROOT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        print("servidor:", esperar_modelos())
        escala, telas = ("2", "04,14") if args.alta else ("1", "")
        if args.tema == "claro":
            saida = OUT / ("alta_resolucao_claro" if args.alta else "tema_claro")
        else:
            saida = OUT / "alta_resolucao" if args.alta else OUT
        saida.mkdir(exist_ok=True)
        subprocess.run(["node", str(PROJECT_ROOT / "scripts" / "prints_versao_1_0.mjs"),
                        str(saida), str(CASOS), str(PORTA), escala, telas, args.tema], check=True)
    finally:
        servidor.terminate()
        servidor.wait(timeout=30)
    if not args.alta and args.tema == "escuro":
        comparacoes()
    return 0


if __name__ == "__main__":
    sys.exit(main())
