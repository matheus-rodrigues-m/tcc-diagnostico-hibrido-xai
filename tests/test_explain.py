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


# ------------------------------------------------------------------ etapa 3.2


def test_permutation_shap_matches_exact_linear_shap(xy):
    """Na LR (aditiva), o método de permutação reproduz o Linear SHAP exato."""
    X, y = xy
    pipe = SPECS["lr"].build({"C": 0.2}).fit(X, y)
    bg = X.sample(40, random_state=0)
    phi_p, base_p, m_p = E.permutation_shap(pipe, X.head(15), bg)
    phi_e, base_e, m_e = E.lr_shap(pipe, X.head(15), bg)
    assert E.additivity_error_vec(phi_p, base_p, m_p) < 1e-10
    np.testing.assert_allclose(phi_p.to_numpy(), E.group_by_feature(phi_e).to_numpy(), atol=1e-9)
    np.testing.assert_allclose(m_p, m_e, atol=1e-9)


@pytest.mark.parametrize(("name", "tol"), [("lgbm", 1e-6), ("xgb", 1e-5)])
def test_tree_shap_additivity(xy, name, tol):
    """XGBoost guarda valores em float32: tolerância de 1e-5 (aritmética da biblioteca)."""
    X, y = xy
    pipe = SPECS[name].build({"n_estimators": 60}).fit(X, y)
    phi, base, margin = E.tree_shap(pipe, X, X.sample(50, random_state=0))
    assert E.additivity_error(phi, base, margin) < tol


def test_topk_agreement():
    a = pd.DataFrame(np.tile(np.arange(13, dtype=float), (4, 1)), columns=FEATURES)
    r = E.topk_agreement(a, a.copy(), k=3)
    assert (r["jaccard_topk"] == 1).all() and (r["same_top1"] == 1).all()
    assert np.allclose(r["spearman"], 1)
    reversed_order = pd.DataFrame(a.to_numpy()[:, ::-1], columns=FEATURES)
    r2 = E.topk_agreement(a, reversed_order, k=3)
    assert (r2["jaccard_topk"] == 0).all()


def test_notebook_05b_results():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "05b_shap_modelos_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 05b para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"])
    assert s["global"]["kendall_w"] > 0.85


def test_format_value_and_out_of_fold_case(xy):
    import json

    from tcc_diag.paths import METRICS_DIR
    from tcc_diag.tabular.nested_cv import outer_splits

    expected = {("cp", 4.0): "assintomática", ("thal", 7): "defeito reversível",
                ("chol", 243.0): "243 mg/dL", ("oldpeak", 1.9): "1,9 mm",
                ("ca", np.nan): "não informado", ("ca", 2.0): "2 vasos",
                ("ca", 1.0): "1 vaso"}  # fmt: skip
    for (feat, value), text in expected.items():
        assert E.format_value(feat, value) == text
    assert set(E.FEATURE_LABELS) == set(FEATURES)
    X, y = xy
    s = outer_splits(y)[0]
    params = json.loads(pd.read_csv(METRICS_DIR / "tab_folds_lr.csv")["params"].iloc[0])
    r = E.out_of_fold_case(LR, X, y, s, params, s.test[:4])
    assert np.abs(r["phi"].sum(axis=1).to_numpy() + r["base"] - r["margin"]).max() < 1e-10
    assert 0 < r["t_low"] < r["t_high"] < 1
    with pytest.raises(ValueError):
        E.out_of_fold_case(LR, X, y, s, params, s.train[:2])


def test_notebook_05c_results():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "05c_casos_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 05c para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"])
    assert set(s["casos"]) == {"VP", "VN", "FN", "FP", "IND"}
