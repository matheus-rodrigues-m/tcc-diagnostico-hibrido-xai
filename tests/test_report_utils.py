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
