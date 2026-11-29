"""Etapa 3.5 — ALE e PDP: correção num modelo aditivo conhecido e efeitos por categoria."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcc_diag.tabular import effects as FX


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x1 = rng.normal(50, 10, 500)
    x2 = 0.8 * (x1 - 50) + rng.normal(0, 4, 500)  # fortemente correlacionada com x1
    return pd.DataFrame({"x1": x1, "x2": x2})


def additive(X):
    return 0.03 * X["x1"].to_numpy() + np.sin(X["x2"].to_numpy() / 5)


def test_ale_equals_pdp_up_to_a_constant_in_an_additive_model(data):
    ale = FX.ale_1d(additive, data, "x1", n_bins=8)
    pdp = FX.pdp_1d(additive, data, "x1", ale["x"])
    a, p = ale["ale"].to_numpy(), pdp["pdp"].to_numpy()
    np.testing.assert_allclose(a - a[0], p - p[0], atol=1e-12)
    # e reproduz a função verdadeira: inclinação 0,03
    np.testing.assert_allclose(np.diff(a) / np.diff(ale["x"]), 0.03, atol=1e-12)


def test_ale_is_centered_and_counts_all_rows(data):
    ale = FX.ale_1d(additive, data, "x2", n_bins=10)
    n = ale["n"].to_numpy()[1:]
    mid = (ale["ale"].to_numpy()[:-1] + ale["ale"].to_numpy()[1:]) / 2
    assert n.sum() == len(data)
    assert abs((mid * n).sum() / n.sum()) < 1e-12


def test_ale_avoids_the_pdp_extrapolation_bias(data):
    # o modelo só "vê" x1 através de uma região fora dos dados (x1 alto e x2 muito baixo)
    def f(X):
        x1, x2 = X["x1"].to_numpy(), X["x2"].to_numpy()
        return np.where((x1 > 60) & (x2 < -10), 5.0, 0.0)

    ale = FX.ale_1d(f, data, "x1", n_bins=10)
    pdp = FX.pdp_1d(f, data, "x1", ale["x"])
    assert np.ptp(ale["ale"]) < 0.5  # quase nenhum paciente real nessa região
    assert np.ptp(pdp["pdp"]) > 2 * np.ptp(ale["ale"])  # a PDP inventa um efeito


def test_category_effects():
    X = pd.DataFrame({"cp": [1, 1, 4, 4, 4]})
    y = pd.Series([0, 1, 1, 1, 0])
    phi = pd.DataFrame({"cp": [-0.5, -0.5, 0.7, 0.7, 0.7]})
    g = FX.category_effects(phi, X, y, "cp")
    assert g.loc[1, "n"] == 2 and g.loc[4, "prevalencia"] == pytest.approx(2 / 3)
    assert g.loc[4, "shap_medio"] == pytest.approx(0.7)


def test_notebook_06b_results():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "06b_interpretacao_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 06b para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"])
    assert s["idade"]["caminho"]["só idade"] > 0  # associação marginal positiva
    assert {d["id"] for d in s["decisions"]} == {"D3.17", "D3.18", "D3.19", "D3.20"}
