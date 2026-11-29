"""Etapa 3.4 — LIME: preenchimento neutro, verdade plantada, determinismo e medidas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcc_diag.tabular import lime_explain as L
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.final_model import train_final_model
from tcc_diag.tabular.models import LR
from tcc_diag.tabular.preprocessing import FEATURES, make_xy


@pytest.fixture(scope="module")
def xy():
    return make_xy(load_cleveland_raw())


class ThalOnly:
    """Modelo com verdade conhecida: o risco depende só da cintilografia (thal = 7)."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(X["thal"].to_numpy() == 7, 0.9, 0.1)


def test_fill_for_lime_does_not_change_the_prediction(xy):
    X, y = xy
    assert X.isna().any().any()
    model, _ = train_final_model(LR, X, y, n_trials=3)
    Xf = L.fill_for_lime(X, X)
    assert not Xf.isna().any().any()
    np.testing.assert_allclose(model.predict_proba(Xf), model.predict_proba(X), atol=1e-15)


def test_lime_recovers_a_planted_explanation(xy):
    X, _ = xy
    row = int(X.index[(X["thal"] == 7).to_numpy()][0])
    r = L.explain(ThalOnly(), X, X.loc[row], L.LimeConfig(), seed=0, row=row)
    w = pd.Series({f: r[f] for f in FEATURES})
    assert w.abs().idxmax() == "thal" and w["thal"] > 0.5
    assert w.drop("thal").abs().max() < 0.02
    assert r["score"] > 0.99 and r["local_pred"] == pytest.approx(0.9, abs=0.02)


def test_lime_is_deterministic_per_seed_and_varies_between_seeds(xy):
    X, _ = xy
    model = ThalOnly()
    a = L.explain(model, X, X.loc[0], L.LimeConfig(num_samples=500), seed=3, row=0)
    b = L.explain(model, X, X.loc[0], L.LimeConfig(num_samples=500), seed=3, row=0)
    c = L.explain(model, X, X.loc[0], L.LimeConfig(num_samples=500), seed=4, row=0)
    assert a == b and a != c


def test_run_grid_shape(xy):
    X, _ = xy
    cfgs = [L.LimeConfig(num_samples=300), L.LimeConfig(width_factor=2.0, num_samples=300)]
    g = L.run_grid(ThalOnly(), X.iloc[:4], cfgs, seeds=[0, 1])
    assert len(g) == 4 * 2 * 2
    assert set(FEATURES) <= set(g.columns) and g["row"].nunique() == 4
    assert np.allclose(g["pred"], ThalOnly().predict_proba(X.iloc[g["row"]]))


def test_stability_and_agreement_measures():
    w = np.array([0.5, -0.4, 0.3, 0.2, 0.1, 0.0, 0.0])
    s = L.seed_stability(np.vstack([w, w, w]))
    assert s == {"jaccard": 1.0, "same_top1": 1.0, "sign_flip": 0}
    flipped = w.copy()
    flipped[0] = -0.1  # a variável 0 continua no top-3 médio, mas troca de sinal
    assert L.seed_stability(np.vstack([w, flipped]))["sign_flip"] == 1
    a = L.agreement(w, w)
    assert a["kendall_tau"] == pytest.approx(1.0) and a["jaccard_top3"] == 1.0
    assert a["sign_agree_top3"] == 1.0
    assert L.agreement(-w, w)["sign_agree_top3"] == 0.0
    assert L.jaccard(frozenset({1, 2}), frozenset({2, 3})) == pytest.approx(1 / 3)


def test_effective_sample_size_grows_with_kernel_width(xy):
    X, _ = xy
    ess = [L.effective_sample_size(X, X.loc[5], L.LimeConfig(width_factor=c, num_samples=1000),
                                   seed=0, row=5) for c in (0.1, 0.75, 5.0)]
    assert 1 <= ess[0] < ess[1] < ess[2] <= 1000
    assert ess[2] > 990  # kernel muito largo: praticamente todas as amostras pesam igual


def test_notebook_06_results():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "06_lime_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 06 para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"])
    assert s["estabilidade"]["2"]["jaccard_medio"] >= 0.7  # meta do plano (configuração padrão)
    assert {d["id"] for d in s["decisions"]} == {"D3.13", "D3.14", "D3.15", "D3.16"}
