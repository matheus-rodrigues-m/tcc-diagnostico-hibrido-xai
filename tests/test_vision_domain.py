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


# ------------------------------------------------------------------ segunda rodada (D7.31)


def test_pooled_blocks_match_a_manual_pass_and_the_head():
    torch.manual_seed(0)
    m = build_model("efficientnet_b0", pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        h, manual = x, {}
        for k, blk in enumerate(m.features):
            h = blk(h)
            manual[k] = h.mean(dim=(2, 3))
        full = m(x)
    got, none = DM.pooled_blocks(m, x, DM.BLOCKS_R2)
    assert none is None and [g.shape[1] for g in got] == [40, 80]
    for g, k in zip(got, DM.BLOCKS_R2, strict=True):
        torch.testing.assert_close(g, manual[k])
    got2, logits = DM.pooled_blocks(m, x, (4, 3), with_logits=True)
    torch.testing.assert_close(logits, full)
    torch.testing.assert_close(got2[0], manual[4])  # devolve na ordem pedida
    feats = DM.block_features([m, m], x, "cpu", DM.BLOCKS_R2, batch=1)
    assert [f.shape for f in feats] == [(2, 40), (2, 80), (2, 40), (2, 80)]
    np.testing.assert_allclose(feats[1], manual[4].numpy(), rtol=1e-5, atol=1e-6)


def test_single_mean_detector_with_blocks_round_trips(tmp_path):
    rng = np.random.default_rng(4)
    tr = [rng.normal(size=(800, d)) for d in (5, 9, 5, 9)]  # termos com D diferentes
    va = [rng.normal(size=(400, d)) for d in (5, 9, 5, 9)]
    det = DM.DomainDetector.fit(tr, None, va, blocks=(3, 4))
    assert all(mu.shape[0] == 1 for mu in det.means)  # média única
    assert det.blocks == (3, 4)
    np.testing.assert_allclose(det.means[1][0], tr[1].mean(axis=0))
    sha = det.save(tmp_path)
    (tmp_path / DM.JSON).write_text(json.dumps({"arquivo": {"sha256": sha},
                                                "limiar": det.threshold}), encoding="utf-8")
    back = DM.DomainDetector.load(tmp_path)
    assert back.blocks == (3, 4)
    q = [v[:9] + 3.0 for v in va]
    np.testing.assert_allclose(back.score(q), det.score(q), rtol=1e-5)
    assert back.outside(back.score(q)).all()


def test_first_round_files_still_load(tmp_path):
    """O arquivo da primeira rodada (termos empilhados) continua legível: se a segunda rodada
    for reprovada num módulo, o detector antigo fica instalado."""
    from tcc_diag.vision.artifact import sha256_file

    rng = np.random.default_rng(5)
    f, y = _blobs(rng, 300)
    det = DM.DomainDetector.fit([f, f + 0.1], y, [f, f + 0.1])
    p = tmp_path / DM.NPZ
    np.savez(p, means=np.stack(det.means).astype(np.float32),
             precisions=np.stack(det.precisions).astype(np.float32), scales=det.scales,
             val_scores=det.val_scores, threshold=np.float64(det.threshold))
    (tmp_path / DM.JSON).write_text(json.dumps({"arquivo": {"sha256": sha256_file(p)},
                                                "limiar": det.threshold}), encoding="utf-8")
    back = DM.DomainDetector.load(tmp_path)
    assert back.blocks == ()
    np.testing.assert_allclose(back.score([f[:5], f[:5] + 0.1]),
                               det.score([f[:5], f[:5] + 0.1]), rtol=1e-5)


def test_second_round_criteria_confirm_on_images_outside_the_choice():
    c = DM.CRITERIA_R2
    assert set(c["criterios"]) == {"P1", "P2", "P3", "P4", "A1", "A2"}
    assert c["limites"] == DM.LIMITS_R2
    # os mesmos limites da primeira rodada: a régua não mudou depois do fracasso
    assert all(DM.LIMITS_R2[k] == v for k, v in DM.LIMITS.items())
    assert c["limiar"] == DM.CRITERIA["limiar"]
    assert "teste do VinDr" in c["criterios"]["P2"] and "RSNA" in c["criterios"]["P4"]
    assert "só descritivos" in c["descritivo"] and DM.BLOCKS_R2 == (3, 4)
    assert DM.CRITERIA_FILE_R2 != DM.CRITERIA_FILE
