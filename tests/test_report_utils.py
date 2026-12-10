"""Etapa 6.1: utilitários movidos dos notebooks para src/ (report.py e tabular.median_params)."""

import json
from pathlib import Path

import pandas as pd

from tcc_diag import report as RP
from tcc_diag.paths import METRICS_DIR
from tcc_diag.tabular.evaluation import median_params


def test_fmt_and_born(tmp_path):
    assert RP.fmt(0.8461) == "0,846" and RP.fmt(1.5, 1) == "1,5"
    p = tmp_path / "a.txt"
    p.write_text("x")
    assert RP.born(p).year >= 2026


def test_savefig_and_style(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RP.apply_style()
    assert plt.rcParams["savefig.dpi"] == 300 and not plt.rcParams["axes.spines.top"]
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    out = RP.savefig(fig, "teste", directory=tmp_path)
    plt.close(fig)
    assert out == tmp_path / "teste.png" and out.stat().st_size > 0


def test_median_params_types():
    folds = pd.DataFrame({"params": [json.dumps(d) for d in (
        {"C": 0.1, "depth": 3, "bal": True, "k": "rbf"},
        {"C": 1.0, "depth": 5, "bal": True, "k": "rbf"},
        {"C": 10.0, "depth": 4, "bal": False, "k": "lin"})]})
    assert median_params(folds) == {"C": 1.0, "depth": 4, "bal": True, "k": "rbf"}
    assert isinstance(median_params(folds)["depth"], int)


def test_median_params_on_real_folds():
    files = sorted(Path(METRICS_DIR).glob("tab_folds_*.csv"))
    for f in files:
        out = median_params(pd.read_csv(f))
        assert isinstance(out, dict)


def test_fmt_ci():
    """Fase 8: estimativa (IC) com vírgula decimal e travessão, como no texto do TCC."""
    assert RP.fmt_ci(0.97398, 0.95997, 0.98521) == "0,974 (0,960–0,985)"
    assert RP.fmt_ci(0.5, None, None) == "0,500"
    assert RP.fmt_ci(0.0912, 0.05, 0.14, nd=2) == "0,09 (0,05–0,14)"


def test_save_table_writes_csv_and_booktabs_latex(tmp_path):
    df = pd.DataFrame({"modelo": ["LR & cia", "RF_1"],
                       "AUC (IC 95%)": ["0,913 (0,874–0,951)", "0,910"]})
    csv, tex = RP.save_table(df, "99_teste", "Título com 50% de acerto", "tab:teste",
                             directory=tmp_path)
    assert pd.read_csv(csv).equals(df)
    t = tex.read_text(encoding="utf-8")
    assert tex.parent.name == "latex" and r"\toprule" in t and r"\bottomrule" in t
    assert r"\begin{adjustbox}{max width=\textwidth}" in t and r"\end{adjustbox}" in t
    assert r"\caption{Título com 50\% de acerto}" in t and r"\label{tab:teste}" in t
    assert r"LR \& cia" in t and r"RF\_1" in t and "0,913 (0,874–0,951)" in t


def test_save_table_latex_has_no_symbol_pdflatex_rejects(tmp_path):
    """Os .tex compilam no pdfLaTeX do abnTeX2: só acentos e travessões ficam como Unicode."""
    df = pd.DataFrame({"Δ AUC ≥ 0,8": ["ρ × φ₀ ≈ 10⁻⁶ ᵃ", "−0,01 · √p ↔ R²"]})
    _, tex = RP.save_table(df, "99_simbolos", "Concordância ≥ 0,9 (Δ)", "tab:s", directory=tmp_path)
    t = tex.read_text(encoding="utf-8")
    assert r"$\Delta$ AUC $\geq$ 0,8" in t and r"$\rho$ $\times$ $\varphi$$_0$" in t
    assert {c for c in t if ord(c) > 127} <= RP.LATEX_OK
