"""Etapa 7.12: portão "é radiografia de tórax?" (D7.38), funções puras e artefato."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tcc_diag.vision import xray_gate as XG


def test_caltech_split_is_disjoint_fixed_and_60_20_20():
    cats = [f"c{i:03d}" for i in range(101)]
    a, b = XG.caltech_split(cats), XG.caltech_split(list(reversed(cats)))
    assert a == b  # independe da ordem de entrada (semente fixa)
    n = {k: sum(v == k for v in a.values()) for k in ("treino", "validacao", "teste")}
    assert sum(n.values()) == 101 and n == {"treino": 61, "validacao": 20, "teste": 20}


def test_threshold_for_accepts_the_requested_share():
    s = np.linspace(0, 1, 1000)
    t = XG.threshold_for(s, 0.995)
    assert (s >= t).mean() >= 0.995 and (s >= np.nextafter(t, 2)).mean() < 0.995


def test_midpoint_threshold_is_the_logit_midpoint():
    pos = np.full(1000, 0.9)
    neg = np.array([0.1, 0.5])
    t, info = XG.midpoint_threshold(pos, neg)
    assert not info["sobreposicao"] and t == pytest.approx(0.75)  # logit: (0 + ln 9) / 2
    t, info = XG.midpoint_threshold(pos, np.array([0.95]))
    assert info["sobreposicao"] and t == 0.95  # sobreposição: o limiar fica na maior negativa


def test_slice_blocks34_keeps_the_first_120_of_each_net():
    f = np.arange(2 * 3 * XG.PER_NET).reshape(2, -1)
    s = XG.slice_blocks34(f)
    assert s.shape == (2, 360)
    assert (s[0, 120:240] == f[0, XG.PER_NET:XG.PER_NET + 120]).all()


def test_verdict_requires_all_criteria():
    ok = XG.verdict({"a": 0.999}, 0.999, {"x": 0.96}, True)
    assert ok["aprovado"]
    assert not XG.verdict({"a": 0.99}, 0.999, {"x": 0.96}, True)["C1"]
    assert not XG.verdict({"a": 0.999}, 0.999, {"x": 0.90}, True)["C2"]


def _toy_gate(tmp_path):
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (50, 4)), rng.normal(3, 1, (50, 4))]
    y = np.r_[np.zeros(50), np.ones(50)]
    clf = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    XG.save_gate(clf, {"limiar": 0.5}, "sha-do-modulo", tmp_path, blocks=(3, 4))
    return clf, X


def test_saved_gate_reproduces_sklearn_and_is_tamper_checked(tmp_path):
    clf, X = _toy_gate(tmp_path)
    arrays, doc = XG.load_gate("sha-do-modulo", tmp_path)
    assert doc["blocos"] == [3, 4]
    np.testing.assert_allclose(XG.score(arrays, X), clf.predict_proba(X)[:, 1], atol=1e-12)
    with pytest.raises(XG.GateError, match="outro módulo"):
        XG.load_gate("outro-sha", tmp_path)
    npz = tmp_path / json.loads((tmp_path / "portao.json").read_text(encoding="utf-8"))["arquivo"]
    npz.write_bytes(npz.read_bytes() + b"x")
    with pytest.raises(XG.GateError, match="SHA-256"):
        XG.load_gate("sha-do-modulo", tmp_path)


@pytest.mark.skipif(not (XG.GATE_DIR / "portao.npz").exists(),
                    reason="portão fora do git: scripts/run_gate_712.py --fase medir3")
def test_installed_gate_is_the_approved_third_round():
    doc = json.loads((XG.GATE_DIR / "portao.json").read_text(encoding="utf-8"))
    assert doc["blocos"] == [3, 4] and 0.5 < doc["limiar"] < 1
    resumo = json.loads(XG.SUMMARY_R3.read_text(encoding="utf-8"))
    assert resumo["veredito"]["aprovado"] is True
