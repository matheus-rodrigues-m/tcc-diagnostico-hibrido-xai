"""Etapa 3.1 — SHAP exato: acurácia local, saída recalibrada, agrupamento e estabilidade."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from tcc_diag.tabular import explain as E
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.final_model import train_final_model
from tcc_diag.tabular.models import LR, SPECS
from tcc_diag.tabular.preprocessing import FEATURES, make_xy


@pytest.fixture(scope="module")
def xy():
    return make_xy(load_cleveland_raw())


@pytest.fixture(scope="module")
def final_lr(xy):
    X, y = xy
    model, _ = train_final_model(LR, X, y, n_trials=5)
    return model


def test_lr_shap_is_exact_and_matches_definition(xy, final_lr):
    X, _ = xy
    phi, base, margin = E.lr_shap(final_lr.pipeline, X, X)
    assert E.additivity_error(phi, base, margin) < 1e-10
    coef = final_lr.pipeline.named_steps["model"].coef_[0]
    Z = final_lr.pipeline.named_steps["prep"].transform(X)
    np.testing.assert_allclose(phi.to_numpy(), (Z - Z.mean()).to_numpy() * coef, atol=1e-12)
    # o valor base é a margem média no conjunto de referência
    assert base == pytest.approx(margin.mean(), abs=1e-10)


def test_recalibrated_shap_explains_the_tool_output(xy, final_lr):
    """A soma do SHAP recalibrado = logit da probabilidade que a ferramenta mostra."""
    X, _ = xy
    phi, base, margin = E.lr_shap(final_lr.pipeline, X, X, recalibrator=final_lr.recalibrator)
    assert E.additivity_error(phi, base, margin) < 1e-10
    np.testing.assert_allclose(margin, logit(final_lr.predict_proba(X)), atol=1e-9)


def test_grouping_preserves_additivity(xy, final_lr):
    X, _ = xy
    phi, base, margin = E.lr_shap(final_lr.pipeline, X, X)
    g = E.group_by_feature(phi)
    assert list(g.columns) == FEATURES
    assert E.additivity_error(g, base, margin) < 1e-10


def test_catboost_interventional_shap_is_exact_and_ignores_labels(xy):
    X, y = xy
    pipe = SPECS["cat"].build({"iterations": 80, "depth": 3}).fit(X, y)
    bg = X.sample(60, random_state=0)
    phi1, base1, m1 = E.catboost_shap(pipe, X, bg, y_background=y.loc[bg.index])
    phi2, base2, _ = E.catboost_shap(pipe, X, bg, y_background=1 - y.loc[bg.index])
    assert E.additivity_error(phi1, base1, m1) < 1e-6
    pd.testing.assert_frame_equal(phi1, phi2)
    iv = E.catboost_interactions(pipe, X.head(20))
    assert iv.shape == (20, 13, 13)
    np.testing.assert_allclose(iv, np.transpose(iv, (0, 2, 1)), atol=1e-9)  # matriz simétrica


def test_rank_stability():
    imp = pd.DataFrame([[3, 2, 1], [3, 2, 1], [3, 2, 1]], columns=list("abc"))
    r = E.rank_stability(imp)
    assert r["rho_median"] == pytest.approx(1) and r["kendall_w"] == pytest.approx(1)
    rev = pd.DataFrame([[3, 2, 1], [1, 2, 3]], columns=list("abc"))
    assert E.rank_stability(rev)["rho_min"] == pytest.approx(-1)


def test_notebook_05_results():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "05_shap_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 05 para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"])
    assert s["top3"]["LR"] == s["top3"]["CatBoost"] == ["ca", "thal", "cp"]
    assert all(v["rho_median"] >= 0.8 for v in s["estabilidade"].values())
