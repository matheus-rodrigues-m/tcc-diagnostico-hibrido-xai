"""Utilitários de relatório comuns aos notebooks (etapa 6.1).

Estas funções estavam copiadas em todos os 33 notebooks da Fase A (`savefig` e `fmt` em todos,
`born` em 7). Cópias divergem com o tempo (*glue code*, Sculley et al. 2015, p. 5): já havia duas
versões de `savefig`. Os notebooks já executados ficam como estão (são o registro dos resultados);
os novos (Fase 8) importam daqui.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from tcc_diag.paths import FIGURES_DIR, TABLES_DIR

# paleta dos notebooks: normal / pneumonia (ou classe positiva) / alternativa; tinta e grade
C_N, C_P, C_ALT = "#257de0", "#f47230", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "font.size": 9,
}


def apply_style() -> None:
    """Estilo único das figuras (300 dpi ao salvar; sem bordas superiores e direitas)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)


def savefig(fig, name: str, directory: Path = FIGURES_DIR, final: bool = False) -> Path:
    """Salva `name`.png em reports/figures (300 dpi) e informa o caminho.

    `final=True` (figuras do texto, etapa 8.2): sem recorte justo, para a largura impressa ser
    exatamente a da figura (16 cm = largura do texto), e também em PDF vetorial para o LaTeX.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    if final:
        import matplotlib.pyplot as plt

        with plt.rc_context({"savefig.bbox": "standard"}):  # bbox_inches=None cairia no "tight"
            fig.savefig(path, dpi=300)
            fig.savefig(path.with_suffix(".pdf"))
    else:
        fig.savefig(path)
    print(f"figura salva: reports/figures/{path.name}" + (" (+ .pdf)" if final else ""))
    return path


# ---- padrão das figuras do texto (etapa 8.2) -------------------------------------------------
# A4 com margens da ABNT NBR 14724 (3 cm à esquerda, 2 cm à direita): 16 cm de largura útil.
LARGURA_CM = 16.0
# paleta validada pelo validador da skill de visualização (daltonismo em todos os pares,
# separação para visão normal e contraste ≥ 3:1 sobre branco); a forma do marcador repete a
# informação, para a impressão em tons de cinza
CAT3 = ("#257de0", "#e0661f", "#1a9e77")
# um tom em dois níveis (antes → depois), validado como escala ordinal
PAR_ORDINAL = ("#6aa3e6", "#174f97")


def cm(largura: float, altura: float) -> tuple[float, float]:
    """Tamanho da figura em centímetros (o matplotlib usa polegadas)."""
    return largura / 2.54, altura / 2.54


def virgula(ax, eixos: str = "xy") -> None:
    """Vírgula decimal nos números dos eixos pedidos (o matplotlib usa ponto).

    Use `eixos="x"` quando o eixo y tem nomes (gráfico de floresta): o formatador substituiria
    os rótulos por números.
    """
    from matplotlib.ticker import FuncFormatter

    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    for e in eixos:
        (ax.xaxis if e == "x" else ax.yaxis).set_major_formatter(f)


def fmt(v: float, nd: int = 3) -> str:
    """Número com vírgula decimal (padrão do texto em português)."""
    return f"{v:.{nd}f}".replace(".", ",")


def born(path: Path | str) -> datetime:
    """Momento de criação do arquivo (no Windows, `st_ctime`); usado para conferir a ordem
    pré-registro → leitura do teste."""
    st = os.stat(path)
    return datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_ctime))


def fmt_ci(est: float, lo: float | None, hi: float | None, nd: int = 3) -> str:
    """Estimativa com IC, como no texto: "0,974 (0,960–0,985)"; sem IC, só a estimativa."""
    if lo is None or hi is None:
        return fmt(est, nd)
    return f"{fmt(est, nd)} ({fmt(lo, nd)}–{fmt(hi, nd)})"


def save_table(df, name: str, caption: str, label: str,
               directory: Path = TABLES_DIR) -> tuple[Path, Path]:
    """Grava uma tabela final do TCC em CSV e em LaTeX (booktabs), com legenda e rótulo.

    O CSV fica em `directory/name.csv`; o LaTeX em `directory/latex/name.tex`, pronto para
    `\\input{}` (requer `\\usepackage{booktabs,adjustbox}`). O texto é escapado (&, %, _ …).
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "latex").mkdir(exist_ok=True)
    csv = directory / f"{name}.csv"
    df.to_csv(csv, index=False, encoding="utf-8")
    tex = directory / "latex" / f"{name}.tex"
    body = df.to_latex(index=False, escape=True, column_format="l" * df.shape[1])
    # adjustbox: tabela larga encolhe até caber na página; a estreita fica do tamanho natural
    tex.write_text(_latex_unicode(
        "\\begin{table}[htbp]\n\\centering\n\\small\n"
        f"\\caption{{{_latex_escape(caption)}}}\n\\label{{{label}}}\n"
        "\\begin{adjustbox}{max width=\\textwidth}\n"
        f"{body}\\end{{adjustbox}}\n\\end{{table}}\n"), encoding="utf-8")
    return csv, tex


# símbolos que o pdfLaTeX (abnTeX2) não aceita direto; acentos e travessões ficam (inputenc)
_LATEX_UNICODE = {
    "Δ": r"$\Delta$", "ρ": r"$\rho$", "φ": r"$\varphi$", "Σ": r"$\Sigma$", "×": r"$\times$",
    "≥": r"$\geq$", "≤": r"$\leq$", "≈": r"$\approx$", "↔": r"$\leftrightarrow$",
    "→": r"$\rightarrow$", "−": r"$-$", "·": r"$\cdot$", "√": r"$\surd$", "…": r"\dots{}",
    "₀": r"$_0$", "⁻": r"$^{-}$", "⁶": r"$^{6}$", "²": r"\textsuperscript{2}",
    "ᵃ": r"\textsuperscript{a}",
}
LATEX_OK = set("áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ–—")


def _latex_unicode(s: str) -> str:
    """Troca os símbolos fora do alcance do `inputenc` pelos comandos LaTeX equivalentes."""
    for a, b in _LATEX_UNICODE.items():
        s = s.replace(a, b)
    return s


def _latex_escape(s: str) -> str:
    """Escapa o texto da legenda (o corpo da tabela é escapado pelo próprio pandas)."""
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s
