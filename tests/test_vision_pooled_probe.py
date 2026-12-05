"""Modelo final da sonda linear (Kermany + VinDr) e o seu limiar (Fase 5C.2e)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tcc_diag.vision import hospital_shift as HS
from tcc_diag.vision import pooled_probe as PP


def test_sens_threshold_is_the_largest_meeting_the_target():
    rng = np.random.default_rng(0)
    for n_pos in (1, 7, 10, 93, 400):
        y = np.r_[np.ones(n_pos, int), np.zeros(50, int)]
        m = np.r_[rng.normal(1, 1, n_pos), rng.normal(0, 1, 50)]
        t = PP.sens_threshold(y, m)
        pos = m[y == 1]
        assert np.mean(pos >= t) >= PP.SENS_TARGET
        above = pos[pos > t]
        if above.size:  # qualquer limiar maior perde a meta
            assert np.mean(pos >= above.min()) < PP.SENS_TARGET
    # 10 positivos: 90% = 9 acima → a 9.ª maior margem
    y = np.r_[np.ones(10, int), np.zeros(3, int)]
    m = np.r_[np.arange(10, 0, -1), [5, 5, 5]].astype(float)
    assert PP.sens_threshold(y, m) == 2.0
    with pytest.raises(ValueError):
        PP.sens_threshold(np.zeros(4, int), np.arange(4.0))


def test_pooled_threshold_is_the_smaller_and_meets_both():
    rng = np.random.default_rng(1)
    parts = {"kermany": (np.r_[np.ones(80, int), np.zeros(40, int)],
                         np.r_[rng.normal(3, 1, 80), rng.normal(-2, 1, 40)]),
             "vindr": (np.r_[np.ones(60, int), np.zeros(90, int)],
                       np.r_[rng.normal(0.5, 1, 60), rng.normal(-0.5, 1, 90)])}
    t, per = PP.pooled_threshold(parts)
    assert t == min(per.values()) == per["vindr"]
    for y, m in parts.values():
        assert PP.operating_point(y, m, t)["sensibilidade"] >= PP.SENS_TARGET
    bt = PP.boot_threshold(parts, n_boot=50)
    assert bt["limiar"].shape == (50,)
    assert set(np.unique(bt["quem_define"])) <= set(parts)
    np.testing.assert_array_equal(bt["limiar"], np.minimum(*bt["por_hospital"].values()))


def test_operating_point_counts():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    m = np.array([3, 2, -1, 1, -2, -3, -4], float)
    op = PP.operating_point(y, m, 0.0)
    assert (op["vp"], op["fn"], op["fp"], op["vn"]) == (2, 1, 1, 3)
    assert op["sensibilidade"] == pytest.approx(2 / 3)
    assert op["especificidade"] == pytest.approx(3 / 4)
    assert op["vpp"] == pytest.approx(2 / 3) and op["vpn"] == pytest.approx(3 / 4)


def test_artifact_round_trip_and_tamper_check(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 12)) * rng.uniform(0.5, 3, 12) + rng.normal(size=12)
    y = (x[:, 0] + rng.normal(size=200) > 0).astype(int)
    clf, notes = HS.fit_probe(x, y)
    doc = PP.save_probe("teste", clf, {"C": notes["C"], "limiar": 0.1}, art_dir=tmp_path)
    arrays, doc2 = PP.load_probe("teste", art_dir=tmp_path)
    assert doc2 == json.loads(json.dumps(doc)) and doc2["limiar"] == 0.1
    assert doc2["torchxrayvision"]["sha256"] and doc2["segmentacao"]["sha256"]
    np.testing.assert_allclose(PP.margin(arrays, x), clf.decision_function(x), atol=1e-10)
    with np.load(tmp_path / "teste.npz", allow_pickle=False) as f:  # só números
        assert set(f.files) == {"media", "escala", "coef", "intercepto"}
    np.savez(tmp_path / "teste.npz", **{k: v * 1.01 for k, v in arrays.items()})
    with pytest.raises(RuntimeError, match="SHA-256"):
        PP.load_probe("teste", art_dir=tmp_path)


def test_criteria_follow_the_frozen_rule():
    pre = HS.CRITERIA["etapas"]["5C.2e"]
    assert "0,90" in pre and "menor" in pre
    crit = PP.CRITERIA
    assert crit == json.loads(json.dumps(crit, ensure_ascii=False))
    assert "0,90" in crit["limiar"] and "menor" in crit["limiar"]
    assert "nenhum conjunto de teste" in crit["testes"]
    assert PP.TRAIN_SET.keys() == PP.VAL_SET.keys() == set(PP.HOSPITALS)
    assert any("nunca a AUC das validações somadas" in d for d in crit["descritivo"])
