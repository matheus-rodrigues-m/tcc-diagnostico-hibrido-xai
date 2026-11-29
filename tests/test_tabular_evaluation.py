"""Etapa 2.4 — limiares, calibração, recalibração e predições internas sem vazamento."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.evaluation import (
    LogisticRecalibrator,
    calibration_slope_intercept,
    inner_oof_predictions,
    reliability_table,
    sensitivity_threshold,
    specificity_threshold,
    youden_threshold,
)
from tcc_diag.tabular.models import LR
from tcc_diag.tabular.nested_cv import outer_splits
from tcc_diag.tabular.preprocessing import make_xy


@pytest.fixture
def sim():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 4000)
    p = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p)
    return y, p


def test_thresholds_meet_targets(sim):
    y, p = sim
    for target in (0.8, 0.9, 0.95):
        t = sensitivity_threshold(y, p, target)
        assert (p[y == 1] >= t).mean() >= target
        # é o maior limiar possível: subir um pouco já viola a meta
        assert (p[y == 1] >= np.nextafter(t, 1)).mean() < target
        t2 = specificity_threshold(y, p, target)
        assert (p[y == 0] < t2).mean() >= target
        assert (p[y == 0] < np.nextafter(t2, 0)).mean() < target


def test_youden_maximizes_j(sim):
    y, p = sim
    t = youden_threshold(y, p)

    def j(th):
        return (p[y == 1] >= th).mean() + (p[y == 0] < th).mean() - 1

    assert all(j(t) >= j(th) - 1e-12 for th in np.linspace(0.05, 0.95, 91))


def test_calibration_of_perfect_and_distorted_predictions(sim):
    y, p = sim
    c = calibration_slope_intercept(y, p)
    assert c["slope"] == pytest.approx(1, abs=0.1) and abs(c["citl"]) < 0.1
    extreme = 1 / (1 + np.exp(-2 * np.log(p / (1 - p))))  # sobreajuste: logit dobrado
    assert calibration_slope_intercept(y, extreme)["slope"] == pytest.approx(0.5, abs=0.07)
    high = np.clip(p + 0.1, 0, 0.999)
    assert calibration_slope_intercept(y, high)["citl"] < -0.2  # risco superestimado


def test_recalibrator_fixes_slope_and_group_offset(sim):
    y, p = sim
    rng = np.random.default_rng(1)
    g = rng.integers(0, 2, len(y))
    distorted = 1 / (1 + np.exp(-(2 * np.log(p / (1 - p)) + 0.8 * (g == 0))))
    r = LogisticRecalibrator().fit(distorted, y)
    assert calibration_slope_intercept(y, r.transform(distorted))["slope"] == pytest.approx(
        1, abs=0.05
    )
    rg = LogisticRecalibrator().fit(distorted, y, group=g)
    fixed = rg.transform(distorted, group=g)
    for k in (0, 1):
        assert abs(calibration_slope_intercept(y[g == k], fixed[g == k])["citl"]) < 0.15
    with pytest.raises(ValueError):
        rg.transform(distorted)


def test_reliability_table(sim):
    y, p = sim
    t = reliability_table(y, p, n_bins=10)
    assert len(t) == 10 and t["n"].sum() == len(y)
    assert np.all(t["lo"] <= t["obs"]) and np.all(t["obs"] <= t["hi"])
    assert np.allclose(t["pred"], t["obs"], atol=0.07)


def test_inner_oof_never_touches_outer_test():
    X, y = make_xy(load_cleveland_raw())
    splits = outer_splits(y)[:2]
    folds = pd.DataFrame({
        "repeat": [s.repeat for s in splits], "fold": [s.fold for s in splits],
        "params": ['{"C": 0.2, "penalty": "l2", "yeo_johnson": false}'] * 2,
    })  # fmt: skip
    oof = inner_oof_predictions(LR, X, y, splits, folds, n_jobs=1)
    for s in splits:
        part = oof[(oof["repeat"] == s.repeat) & (oof["fold"] == s.fold)]
        assert set(part["row"]) == set(s.train) and not set(part["row"]) & set(s.test)
        assert part["proba"].between(0, 1).all()
    again = inner_oof_predictions(LR, X, y, splits, folds, n_jobs=2)
    pd.testing.assert_frame_equal(oof, again)


def test_notebook_04a_results():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "04a_overfitting_calibracao_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 04a para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"])
    lr = {r["variante"]: r for r in s["calibracao"] if r["modelo"] == "LR"}
    assert lr["sem recalibração"]["CITL mulheres"] < -0.3  # superestimação feminina reproduzida
    assert abs(lr["Platt + sexo"]["CITL mulheres"]) < 0.15  # corrigida pela recalibração


def test_bias_variance_identity_and_ordering():
    """loss = viés² + variância (exato); modelo mais regularizado tem menos variância."""
    from tcc_diag.tabular.evaluation import bias_variance_squared
    from tcc_diag.tabular.models import build_lr

    X, y = make_xy(load_cleveland_raw())
    kw = {"n_splits": 5, "n_repeats": 4, "n_jobs": 2}
    soft = bias_variance_squared(lambda: build_lr({"C": 100.0}), X, y, **kw)
    hard = bias_variance_squared(lambda: build_lr({"C": 0.005}), X, y, **kw)
    for r in (soft, hard):
        assert r["loss"] == pytest.approx(r["bias2"] + r["variance"], rel=1e-12)
        assert not np.isnan(r["predictions"]).any()
    assert hard["variance"] < soft["variance"] and hard["bias2"] > soft["bias2"]


def test_notebook_04e_bias_variance():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "04e_vies_variancia_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 04e para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"])
    d = s["decomposicao"]
    assert d["LR"]["variância"] < d["XGBoost"]["variância"]  # LR é o modelo mais estável
