"""Detector de domínio de aplicabilidade (etapa 7.8b): matemática, regra do limiar e arquivo."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from scipy.spatial.distance import mahalanobis as scipy_mahalanobis

from tcc_diag.vision import domain as DM
from tcc_diag.vision.models import build_model


def _blobs(rng, n, d=12, shift=0.0):
    y = rng.integers(0, 2, n)
    f = rng.normal(size=(n, d)) + y[:, None] * 1.5 + shift
    return f, y


def test_penultimate_feeds_the_head_exactly():
    torch.manual_seed(0)
    m = build_model("efficientnet_b0", pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        full = m(x)
        via = m.classifier(DM.penultimate(m, x))
    assert DM.penultimate(m, x).shape == (2, 1280)
    torch.testing.assert_close(via, full)


def test_mahalanobis_matches_scipy_and_takes_the_nearest_class():
    rng = np.random.default_rng(0)
    f, y = _blobs(rng, 400)
    means, prec = DM.fit_gaussian(f, y)
    q = rng.normal(size=(5, f.shape[1]))
    got = DM.mahalanobis(q, means, prec)
    want = [min(scipy_mahalanobis(v, mu, prec) for mu in means) for v in q]
    np.testing.assert_allclose(got, want, rtol=1e-10)
    # médias por classe: o centro de cada classe tem distância zero
    np.testing.assert_allclose(DM.mahalanobis(means, means, prec), 0, atol=1e-9)


def test_threshold_is_the_validation_quantile_and_flags_shifted_data():
    rng = np.random.default_rng(1)
    ytr = rng.integers(0, 2, 2000)
    tr = [rng.normal(size=(2000, 12)) + ytr[:, None] * 1.5 for _ in range(3)]
    yv = rng.integers(0, 2, 1000)
    va = [rng.normal(size=(1000, 12)) + yv[:, None] * 1.5 for _ in range(3)]
    det = DM.DomainDetector.fit(tr, ytr, va)
    assert det.outside(det.score(va)).mean() == pytest.approx(0.05, abs=0.002)
    yi = rng.integers(0, 2, 1000)
    inside = [rng.normal(size=(1000, 12)) + yi[:, None] * 1.5 for _ in range(3)]
    shifted = [v + 4.0 for v in inside]
    assert det.outside(det.score(inside)).mean() < 0.09
    assert det.outside(det.score(shifted)).mean() > 0.99
    # percentil: fração da validação com escore menor ou igual
    assert det.percentile(det.val_scores[-1]) == 1.0
    assert det.percentile(-1.0) == 0.0
    assert det.percentile(det.threshold) == pytest.approx(0.95, abs=0.002)


def test_wrong_number_of_networks_is_refused():
    rng = np.random.default_rng(2)
    f, y = _blobs(rng, 300)
    det = DM.DomainDetector.fit([f], y, [f])
    with pytest.raises(DM.DomainError):
        det.score([f, f])


def test_save_and_load_check_the_hash(tmp_path):
    rng = np.random.default_rng(3)
    f, y = _blobs(rng, 300)
    det = DM.DomainDetector.fit([f, f + 0.1], y, [f, f + 0.1])
    sha = det.save(tmp_path)
    (tmp_path / DM.JSON).write_text(json.dumps({"arquivo": {"sha256": sha},
                                                "limiar": det.threshold}), encoding="utf-8")
    back = DM.DomainDetector.load(tmp_path)
    q = [f[:7], f[:7] + 0.1]
    np.testing.assert_allclose(back.score(q), det.score(q), rtol=1e-5)  # float32 no arquivo
    assert back.threshold == det.threshold
    (tmp_path / DM.JSON).write_text(json.dumps({"arquivo": {"sha256": "0" * 64},
                                                "limiar": det.threshold}), encoding="utf-8")
    with pytest.raises(DM.DomainError, match="SHA-256"):
        DM.DomainDetector.load(tmp_path)
    with pytest.raises(DM.DomainError, match="ausente"):
        DM.DomainDetector.load(tmp_path / "nada")


def test_criteria_are_fixed_before_any_external_data():
    c = DM.CRITERIA
    assert set(c["criterios"]) == {"P1", "P2", "P3", "A1", "A2"}
    assert "validação" in c["limiar"] and DM.VAL_QUANTILE == 0.95
    assert c["limites"] == DM.LIMITS
