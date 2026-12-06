"""Validação local e limiar por hospital (etapa 7.8c.1)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tcc_diag.vision import local_validation as LV
from tcc_diag.vision import pooled_probe as PP


def _sample(n_pos=150, n_neg=300, shift=3.0, offset=0.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    m = np.r_[rng.normal(shift, 1, n_pos), rng.normal(0, 1, n_neg)] + offset
    return y, m


def test_sufficiency_floor():
    assert LV.sufficient(np.r_[np.ones(100), np.zeros(100)])["ok"]
    assert not LV.sufficient(np.r_[np.ones(99), np.zeros(500)])["ok"]
    assert not LV.sufficient(np.r_[np.ones(500), np.zeros(99)])["ok"]


def test_cross_fitting_never_uses_the_held_out_fold():
    y, m = _sample()
    groups = np.arange(len(y)) // 3  # pacientes com 3 imagens
    cf = LV.cross_fitted(y, m, groups)
    assert (cf["fold"] >= 0).all() and len(cf["limiares"]) == LV.N_FOLDS
    for g in np.unique(groups):  # paciente inteiro num só fold
        assert len(np.unique(cf["fold"][groups == g])) == 1
    for f, t in enumerate(cf["limiares"]):
        tr = cf["fold"] != f
        assert t == PP.sens_threshold(y[tr], m[tr], LV.SENS_TARGET)
        te = cf["fold"] == f
        np.testing.assert_array_equal(cf["alerta"][te], m[te] >= t)


def test_local_threshold_fixes_a_shifted_scale():
    """Mesma ordem dos casos, escala deslocada (como entre Kermany e VinDr): o limiar do módulo
    falha, o limiar local recupera a sensibilidade."""
    y, m = _sample(offset=-6.0)
    rep = LV.evaluate(y, m, T=1.0, module_threshold=0.0)
    assert rep["limiar_do_modulo"]["sensibilidade"] < 0.2
    cv = rep["limiar_local"]["validacao_cruzada"]
    assert cv["sensibilidade"] >= 0.85 and cv["especificidade"] >= 0.70
    assert rep["auc"]["auc"] > 0.95 and rep["veredito"] == "serve"
    lo, hi = rep["monitoramento"]["intervalo_de_positivos"]
    assert lo <= 100 * rep["monitoramento"]["taxa_esperada_de_alertas"] <= hi
    # a recalibração local melhora a probabilidade que a escala deslocada estragou
    pr = rep["probabilidade"]
    assert pr["local_validacao_cruzada"]["ece"] < pr["original_do_modulo"]["ece"]


def test_verdicts():
    y, m = _sample(shift=0.8)  # AUC ~0,7: não serve
    assert LV.evaluate(y, m, T=1.0, module_threshold=0.0)["veredito"] == "não serve"
    y, m = _sample(n_pos=40)
    rep = LV.evaluate(y, m, T=1.0, module_threshold=0.0)
    assert rep["veredito"] == "amostra insuficiente" and not rep["ok"]
    with pytest.raises(ValueError):
        LV.profile("h", "pediatrico", "x", rep, "y")
    assert LV.verdict(0.95, 0.90, 0.69, True) == "não serve"
    assert LV.verdict(0.89, 0.99, 0.99, True) == "não serve"


def test_domain_is_reported_not_used():
    y, m = _sample()
    inside = np.r_[np.ones(300, bool), np.zeros(150, bool)]
    rep = LV.evaluate(y, m, T=1.0, module_threshold=0.0, inside=inside)
    assert rep["dominio"]["fora"] == pytest.approx(150 / 450)
    rep2 = LV.evaluate(y, m, T=1.0, module_threshold=0.0)
    assert rep["veredito"] == rep2["veredito"]


def test_monitor_band():
    lo, hi = LV.alert_band(0.3)
    assert lo < 30 < hi
    assert not LV.monitor(30, 100, 0.3)["alerta"]
    assert LV.monitor(60, 100, 0.3)["alerta"] and LV.monitor(5, 100, 0.3)["alerta"]


def test_profile_round_trip_and_module_check(tmp_path):
    y, m = _sample()
    rep = LV.evaluate(y, m, T=1.0, module_threshold=0.0)
    prof = LV.profile("hosp", "pediatrico", "abc", rep, LV.sample_sha256(y, m))
    assert prof == json.loads(json.dumps(prof, ensure_ascii=False))
    LV.save_profile(prof, tmp_path)
    assert LV.load_profile("hosp", "pediatrico", "abc", tmp_path)["limiar_local"] == \
        rep["limiar_local"]["limiar"]
    with pytest.raises(RuntimeError, match="outro"):
        LV.load_profile("hosp", "pediatrico", "outro_sha", tmp_path)
    assert LV.sample_sha256(y, m) != LV.sample_sha256(y, m + 1e-9)


def test_criteria_are_serializable_and_follow_the_ruler():
    c = LV.CRITERIA
    assert c == json.loads(json.dumps(c, ensure_ascii=False))
    assert "0,90" in c["veredito"] and "0,85" in c["veredito"] and "0,70" in c["veredito"]
    assert LV.MIN_POS == LV.MIN_NEG == 100 and LV.SENS_TARGET == PP.SENS_TARGET


# ------------------------------------------------------------------ 7.8c.2


def test_hospital_target_is_bounded_and_used():
    y, m = _sample()
    rep = LV.evaluate(y, m, T=1.0, module_threshold=0.0, target=0.95)
    assert rep["sensibilidade_alvo"] == 0.95
    assert rep["limiar_local"]["limiar"] == PP.sens_threshold(y, m, 0.95)
    assert rep["limiar_local"]["na_amostra_inteira_otimista"]["sensibilidade"] >= 0.95
    assert "0,95" in rep["limiar_local"]["regra"]
    for bad in (0.5, 0.995):
        with pytest.raises(ValueError):
            LV.evaluate(y, m, T=1.0, module_threshold=0.0, target=bad)
    prof = LV.profile("h", "pediatrico", "x", rep, "s", display="Hospital H")
    assert prof["sensibilidade_alvo"] == 0.95 and prof["nome"] == "Hospital H"


def test_load_profiles_rejects_other_models(tmp_path):
    y, m = _sample()
    rep = LV.evaluate(y, m, T=1.0, module_threshold=0.0)
    LV.save_profile(LV.profile("a", "pediatrico", "sha_ped", rep, "s"), tmp_path)
    LV.save_profile(LV.profile("b", "pediatrico", "sha_antigo", rep, "s"), tmp_path)
    LV.save_profile(LV.profile("c", "outro", "sha_ped", rep, "s"), tmp_path)
    (tmp_path / "quebrado.json").write_text("{", encoding="utf-8")
    ok, bad = LV.load_profiles({"pediatrico": "sha_ped", "adulto": "sha_ad"}, tmp_path)
    assert set(ok) == {("a", "pediatrico")}
    assert {b["arquivo"] for b in bad} == {"b_pediatrico.json", "c_outro.json", "quebrado.json"}
    assert LV.load_profiles({"pediatrico": "x"}, tmp_path / "nao_existe") == ({}, [])


def test_alert_monitor_windows():
    mon = LV.AlertMonitor(window=10, alpha=0.01)
    key = ("h", "pediatrico")
    for _ in range(9):
        st = mon.add(key, True, 0.2)
    assert st["ultima_janela"] is None and not st["alerta"]
    st = mon.add(key, True, 0.2)  # 10 de 10 positivos, esperado ~2
    assert st["alerta"] and st["ultima_janela"]["positivos"] == 10
    assert st["janela_atual"] == {"exames": 0, "positivos": 0} and st["exames"] == 10
    for i in range(10):
        st = mon.add(key, i < 2, 0.2)
    assert not st["alerta"]
    assert mon.state(("x", "adulto"), 0.2)["exames"] == 0


def test_addendum_keeps_the_frozen_rule():
    a = LV.ADDENDUM
    assert a == json.loads(json.dumps(a, ensure_ascii=False))
    assert "0,80" in a["sensibilidade_alvo"] and "0,99" in a["sensibilidade_alvo"]
    assert "inalterado" in a["detector_de_dominio"] and "não roda" in a["perfil_nao_serve"]
    frozen = LV.CRITERIA_FILE
    if frozen.exists():  # a regra da 7.8c.1 não mudou
        old = json.loads(frozen.read_text(encoding="utf-8"))
        assert {k: v for k, v in old.items() if k != "criado_em"} == LV.CRITERIA
