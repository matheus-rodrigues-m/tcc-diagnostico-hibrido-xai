"""Etapa 1.1 — o resumo da EDA (reports/metrics/01_eda_resumo.json) é coerente com o dado bruto.

Pré-requisito: executar notebooks/01_tab_eda_clinica.ipynb, por exemplo
`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_tab_eda_clinica.ipynb`.
"""

from __future__ import annotations

import json

import pytest
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import FIGURES_DIR, METRICS_DIR, TABLES_DIR
from tcc_diag.tabular.data import load_cleveland_raw

SUMMARY = METRICS_DIR / "01_eda_resumo.json"
pytestmark = pytest.mark.skipif(not SUMMARY.is_file(), reason="Execute antes o notebook 01")


@pytest.fixture(scope="module")
def s() -> dict:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def raw():
    df = load_cleveland_raw()
    return df, (df["num"] > 0).astype(int)


def test_target_matches_raw(s, raw):
    df, y = raw
    assert (s["n"], s["n_neg"], s["n_pos"]) == (len(df), int((y == 0).sum()), int(y.sum()))
    assert s["prevalence"] == pytest.approx(y.mean(), abs=1e-4)


def test_same_sample_as_detrano_table1(s):
    """Idade, % homens, % doença, % MVD e PAS batem com Detrano 1989, Tab. I (±0,6)."""
    diffs = [row["Diferença"] for row in s["detrano_table1_check"].values()]
    assert len(diffs) == 5 and all(abs(d) <= 0.6 for d in diffs)


def test_missingness_documented(s):
    m = s["missingness"]
    assert (m["rows_with_missing"], m["ca"], m["thal"]) == (6, 4, 2)
    assert (m["pos_among_missing"], m["neg_among_missing"]) == (2, 4)
    assert m["fisher_p"] > 0.05  # sem evidência de ausência informativa
    assert m["indicator_freq_ratio"] > 20  # indicador seria NZV (Kuhn p.44-45)


def test_no_nzv_no_collinearity_one_rare_level(s):
    assert not any(s["near_zero_variance"].values())
    assert abs(s["max_abs_spearman"]["rho"]) < 0.75
    assert s["rare_levels"] == {"restecg": {"1": 4}}


def test_univariate_auc_reproducible(s, raw):
    df, y = raw
    assert s["univariate_auc"]["oldpeak"] == pytest.approx(roc_auc_score(y, df.oldpeak), abs=1e-4)
    auc_thalach = 1 - roc_auc_score(y, df.thalach)  # orientada: menor FC = mais doença
    assert s["univariate_auc"]["thalach"] == pytest.approx(auc_thalach, abs=1e-4)


def test_no_implausible_values(s):
    assert sum(s["implausible_counts"].values()) == 0


def test_decisions_registered(s):
    assert [d["id"] for d in s["decisions"]] == [f"D1.{i}" for i in range(1, 10)]
    assert all(d["fonte"] for d in s["decisions"])


def test_artifacts_exist():
    figs = [
        "alvo_distribuicao",
        "numericas_por_classe",
        "categoricas_prevalencia",
        "spearman_preditores",
        "associacao_univariada",
    ]
    assert all((FIGURES_DIR / f"01_{f}.png").is_file() for f in figs)
    assert (TABLES_DIR / "01_tabela1_caracteristicas.csv").is_file()
    assert (TABLES_DIR / "01_associacao_univariada.csv").is_file()
