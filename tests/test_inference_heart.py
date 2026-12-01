"""Etapa 7.1: serviço cardíaco (validação, escolha do modelo, probabilidade, SHAP, avisos)."""

from __future__ import annotations

import json
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from tcc_diag.inference import texts as TX
from tcc_diag.inference.errors import InvalidInputError, ModelUnavailableError
from tcc_diag.inference.heart_service import HeartRiskService
from tcc_diag.inference.schemas import HARD_RANGES, TRAIN_RANGES, HeartInput, validate
from tcc_diag.paths import HEART_MODELS_DIR

BASE = dict(age=63, sex=1, cp=1, trestbps=145, chol=233, fbs=1, restecg=2, thalach=150,
            exang=0, oldpeak=2.3, slope=3, ca=0, thal=6)


@pytest.fixture(scope="module")
def svc():
    return HeartRiskService.from_index()


@pytest.fixture(scope="module")
def cleveland():
    from tcc_diag.tabular.data import load_cleveland_raw
    from tcc_diag.tabular.preprocessing import make_xy

    return make_xy(load_cleveland_raw())[0]


# ------------------------------------------------------------------ validação


@pytest.mark.parametrize("change,field", [
    ({"trestbps": 20}, "trestbps"), ({"chol": 5000}, "chol"), ({"age": 12}, "age"),
    ({"cp": 5}, "cp"), ({"thal": 4}, "thal"), ({"sex": 2}, "sex"), ({"oldpeak": -1}, "oldpeak"),
])
def test_invalid_values_are_rejected_with_portuguese_message(change, field):
    with pytest.raises(InvalidInputError) as e:
        validate(HeartInput, {**BASE, **change})
    assert e.value.fields == [field]
    assert "intervalo aceito" in str(e.value) or "categoria inválida" in str(e.value)
    assert isinstance(e.value, ValueError)


def test_missing_and_unknown_fields():
    d = dict(BASE)
    d.pop("thalach")
    with pytest.raises(InvalidInputError, match="campo obrigatório"):
        validate(HeartInput, d)
    with pytest.raises(InvalidInputError, match="sexo: campo obrigatório") as e:
        validate(HeartInput, {**BASE, "sex": None})  # campo deixado em branco no formulário
    assert e.value.fields == ["sex"]
    with pytest.raises(InvalidInputError, match="campo desconhecido"):
        validate(HeartInput, {**BASE, "num": 1})


def test_ranges_are_consistent(cleveland):
    for f, (lo, hi) in TRAIN_RANGES.items():
        assert (cleveland[f].min(), cleveland[f].max()) == (lo, hi), f
        assert HARD_RANGES[f][0] <= lo <= hi <= HARD_RANGES[f][1]


def test_choose_model():
    assert HeartRiskService.choose(HeartInput(**BASE)) == "completo"
    for missing in ({"ca": None}, {"thal": None}, {"ca": None, "thal": None}):
        assert HeartRiskService.choose(HeartInput(**{**BASE, **missing})) == "reduzido"


# ------------------------------------------------------------------ predição e explicação


def test_service_reproduces_golden_predictions_on_cleveland(svc, cleveland):
    """Os 303 pacientes pelo serviço = predições de referência dos artefatos (2.5 e 2.5b)."""
    full = pd.read_csv(HEART_MODELS_DIR / "golden_predictions.csv")
    red = pd.read_csv(HEART_MODELS_DIR / "golden_predictions_reduzido.csv")
    for i, row in cleveland.iterrows():
        d = {k: (None if pd.isna(v) else (float(v) if k in ("trestbps", "chol", "thalach",
                                                           "oldpeak") else int(v)))
             for k, v in row.items()}
        r = svc.predict({**d, "ca": None, "thal": None})
        assert r.model == "reduzido"
        assert r.probability == pytest.approx(red.loc[i, "proba"], abs=1e-12)
        assert r.zone == red.loc[i, "zone"]
        if d["ca"] is None or d["thal"] is None:
            continue
        r = svc.predict(d)
        assert r.model == "completo"
        assert r.probability == pytest.approx(full.loc[i, "proba"], abs=1e-12)
        assert r.zone == full.loc[i, "zone"]


def test_shap_reference_equals_phase3_background(cleveland):
    """A referência gravada dá o mesmo SHAP que os 303 pacientes como background (Fase 3)."""
    from tcc_diag.tabular.explain import lr_shap, lr_shap_from_reference
    from tcc_diag.tabular.final_model import load_model

    for man, ref_name in (("manifest.json", "shap_referencia.json"),
                          ("manifest_reduzido.json", "shap_referencia_reduzido.json")):
        m = json.loads((HEART_MODELS_DIR / man).read_text(encoding="utf-8"))
        model = load_model(HEART_MODELS_DIR / m["artifact"]["file"])
        ref = json.loads((HEART_MODELS_DIR / ref_name).read_text(encoding="utf-8"))
        X = cleveland[list(model.features)]
        a = lr_shap(model.pipeline, X, X, recalibrator=model.recalibrator)
        b = lr_shap_from_reference(model.pipeline, X, ref, recalibrator=model.recalibrator)
        np.testing.assert_allclose(a[0], b[0], rtol=0, atol=1e-12)
        assert a[1] == pytest.approx(b[1], abs=1e-12)


def test_explanation_is_additive_and_sorted(svc):
    r = svc.predict(BASE)
    total = r.base_logodds + sum(c.logodds for c in r.contributions)
    assert total == pytest.approx(np.log(r.probability / (1 - r.probability)), abs=1e-9)
    mags = [abs(c.logodds) for c in r.contributions]
    assert mags == sorted(mags, reverse=True) and r.top3 == r.contributions[:3]
    assert len(r.contributions) == 13
    assert all(c.direction == ("aumenta" if c.logodds > 0 else "diminui") for c in r.contributions)
    assert {c.feature for c in r.top3} <= set(BASE)
    labels = {c.feature: c.value for c in r.contributions}
    assert labels["cp"] == "angina típica" and labels["thal"] == "defeito fixo"  # D3.19
    assert r.explanation_caption == TX.HEART_WARNINGS["contribuicoes"]
    assert r.disclaimer == TX.DISCLAIMER and r.zone_text == TX.HEART_ZONES[r.zone]


def test_reduced_model_and_warnings(svc):
    r = svc.predict({**BASE, "ca": None, "thal": None, "age": 85})
    assert r.model == "reduzido" and len(r.contributions) == 11
    assert r.warnings[0] == TX.HEART_WARNINGS["reduzido"]
    assert any("idade = 85 anos" in w and "extrapolação" in w for w in r.warnings)
    low = svc.predict(dict(age=40, sex=0, cp=3, trestbps=120, chol=200, fbs=0, restecg=0,
                           thalach=180, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3))
    assert low.zone == "baixo risco" and TX.HEART_WARNINGS["baixo_risco"] in low.warnings
    assert low.probability < low.t_low


# ------------------------------------------------------------------ artefatos


def test_missing_or_tampered_artifacts(tmp_path):
    d = tmp_path / "heart"
    shutil.copytree(HEART_MODELS_DIR, d)
    (d / "shap_referencia.json").unlink()
    with pytest.raises(ModelUnavailableError, match="ausente"):
        HeartRiskService.load(d)
    shutil.copy(HEART_MODELS_DIR / "shap_referencia.json", d)
    ref = json.loads((d / "shap_referencia_reduzido.json").read_text(encoding="utf-8"))
    ref["artifact_sha256"] = "0" * 64
    (d / "shap_referencia_reduzido.json").write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ModelUnavailableError, match="outro artefato"):
        HeartRiskService.load(d)
    shutil.copy(HEART_MODELS_DIR / "shap_referencia_reduzido.json", d)
    art = d / "heart_lr.joblib"
    if not art.is_file():
        pytest.skip("artefato fora do git")
    art.write_bytes(art.read_bytes() + b"x")
    with pytest.raises(ModelUnavailableError, match="recusado"):
        HeartRiskService.load(d)


def test_user_texts_have_no_internal_codes():
    """Códigos de decisão (D5.43, T31...) ficam nos comentários, não no texto da tela."""
    strings = [TX.DISCLAIMER, TX.GRADCAM_LEGEND, TX.GRADCAM_NULL, *TX.XRAY_WARNINGS.values(),
               *TX.HEART_WARNINGS.values(), *TX.HEART_NOTES.values(), *TX.HEART_ZONES.values(),
               *[t for pair in TX.XRAY_OUTPUT.values() for t in pair]]
    for s in strings:
        assert not re.search(r"\b[DT]\d+(\.\d+)?\b", s), s
