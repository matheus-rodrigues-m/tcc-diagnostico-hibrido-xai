"""Etapa 2.5 — modelo cardíaco final: reprodutibilidade, integridade do artefato e comportamento."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from tcc_diag.paths import HEART_MODELS_DIR
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.final_model import ZONES, load_model, train_final_model
from tcc_diag.tabular.models import LR
from tcc_diag.tabular.preprocessing import make_xy

ARTIFACT = HEART_MODELS_DIR / "heart_lr.joblib"
MANIFEST = HEART_MODELS_DIR / "manifest.json"
GOLDEN = HEART_MODELS_DIR / "golden_predictions.csv"


@pytest.fixture(scope="module")
def xy():
    return make_xy(load_cleveland_raw())


@pytest.fixture(scope="module")
def retrained(xy):
    X, y = xy
    model, _ = train_final_model(LR, X, y)
    return model


@pytest.fixture(scope="module")
def manifest():
    if not MANIFEST.is_file():
        pytest.skip("execute scripts/train_heart_final.py")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_retraining_reproduces_golden_predictions(xy, retrained, manifest):
    """Paridade: o script de treino, rodado de novo, reproduz as predições versionadas."""
    X, _ = xy
    golden = pd.read_csv(GOLDEN)
    np.testing.assert_allclose(
        retrained.predict_proba_raw(X), golden["proba_raw"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(retrained.predict_proba(X), golden["proba"], rtol=0, atol=1e-12)
    assert list(retrained.predict_zone(X)) == list(golden["zone"])
    assert retrained.params == manifest["hyperparameters"]
    assert retrained.t_low == pytest.approx(manifest["thresholds"]["t_low"], abs=1e-15)


def test_artifact_integrity_and_reload(xy, manifest):
    if not ARTIFACT.is_file():
        pytest.skip("artefato fora do git: execute scripts/train_heart_final.py")
    X, _ = xy
    model = load_model(ARTIFACT, expected_sha256=manifest["artifact"]["sha256"])
    golden = pd.read_csv(GOLDEN)
    np.testing.assert_array_equal(model.predict_proba(X), golden["proba"].to_numpy())
    with pytest.raises(ValueError):
        load_model(ARTIFACT, expected_sha256="0" * 64)


def test_load_rejects_foreign_objects(tmp_path):
    p = tmp_path / "x.joblib"
    joblib.dump({"não": "é modelo"}, p)
    with pytest.raises(TypeError):
        load_model(p)


def test_zones_and_binary_follow_thresholds(xy, retrained):
    X, _ = xy
    p = retrained.predict_proba(X)
    z = retrained.predict_zone(X)
    assert set(z) <= set(ZONES) and 0 < retrained.t_low < 0.5 < retrained.t_high < 1
    assert np.all(z[p < retrained.t_low] == "baixo risco")
    assert np.all(z[p >= retrained.t_high] == "alto risco")
    assert np.array_equal(retrained.predict(X), (p >= 0.5).astype(int))
    assert np.all((p > 0) & (p < 1))


def test_input_validation(xy, retrained):
    X, _ = xy
    with pytest.raises(ValueError):
        retrained.predict_proba(X.drop(columns=["ca"]))
    bad = X.head(3).copy()
    bad.loc[bad.index[0], "sex"] = 2
    with pytest.raises(ValueError):
        retrained.predict_proba(bad)
    # colunas extras e fora de ordem são aceitas (seleção por nome)
    shuffled = X.head(5)[list(reversed(X.columns))].assign(extra=1)
    np.testing.assert_allclose(
        retrained.predict_proba(shuffled), retrained.predict_proba(X.head(5))
    )


@pytest.mark.parametrize(
    ("feature", "delta", "direction"),
    [("ca", 2, +1), ("oldpeak", 2.0, +1), ("thalach", -40, +1), ("exang", 1, +1)],
)
def test_clinically_plausible_directions(xy, retrained, feature, delta, direction):
    """Plausibilidade: mais vasos com contraste, depressão de ST maior, FC máxima menor e angina
    no esforço aumentam o risco (Detrano et al. 1989; EDA da etapa 1.1)."""
    X, _ = xy
    base = X[X["exang"] == 0].head(30) if feature == "exang" else X.head(30)
    moved = base.copy()
    moved[feature] = moved[feature] + delta
    diff = retrained.predict_proba(moved) - retrained.predict_proba(base)
    assert np.all(np.sign(diff[np.abs(diff) > 1e-12]) == direction)


# ------------------------------------------------------------------ etapa 2.5b: modelo reduzido

MANIFEST_RED = HEART_MODELS_DIR / "manifest_reduzido.json"
GOLDEN_RED = HEART_MODELS_DIR / "golden_predictions_reduzido.csv"


@pytest.fixture(scope="module")
def reduced(xy):
    from tcc_diag.tabular.models import LR_RED, REDUCED_EXCLUDE

    X, y = xy
    feats = tuple(c for c in X.columns if c not in REDUCED_EXCLUDE)
    model, _ = train_final_model(LR_RED, X, y, features=feats)
    return model


def test_reduced_reproduces_golden_and_ignores_ca_thal(xy, reduced):
    if not MANIFEST_RED.is_file():
        pytest.skip("execute scripts/train_heart_final.py --modelo reduzido")
    X, _ = xy
    man = json.loads(MANIFEST_RED.read_text(encoding="utf-8"))
    golden = pd.read_csv(GOLDEN_RED)
    np.testing.assert_allclose(reduced.predict_proba(X), golden["proba"], rtol=0, atol=1e-12)
    assert reduced.params == man["hyperparameters"]
    assert set(reduced.features).isdisjoint({"ca", "thal"}) and "slope" in reduced.features
    # sem ca/thal na entrada funciona; e valores de ca/thal não alteram a predição
    no_exams = X.drop(columns=["ca", "thal"])
    np.testing.assert_array_equal(reduced.predict_proba(no_exams), reduced.predict_proba(X))
    other = X.assign(ca=3, thal=7)
    np.testing.assert_array_equal(reduced.predict_proba(other), reduced.predict_proba(X))


def test_full_model_still_requires_ca_and_thal(xy, retrained):
    X, _ = xy
    with pytest.raises(ValueError):
        retrained.predict_proba(X.drop(columns=["ca", "thal"]))


def test_reduced_artifact_integrity(xy):
    if not MANIFEST_RED.is_file():
        pytest.skip("execute scripts/train_heart_final.py --modelo reduzido")
    man = json.loads(MANIFEST_RED.read_text(encoding="utf-8"))
    path = HEART_MODELS_DIR / man["artifact"]["file"]
    if not path.is_file():
        pytest.skip("artefato fora do git")
    X, _ = xy
    model = load_model(path, expected_sha256=man["artifact"]["sha256"])
    golden = pd.read_csv(GOLDEN_RED)
    np.testing.assert_array_equal(model.predict_proba(X), golden["proba"].to_numpy())
