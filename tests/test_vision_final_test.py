"""Pré-registro do teste final da Fase 5C (5C.1c)."""

from __future__ import annotations

import json

from tcc_diag.vision import final_test as FT
from tcc_diag.vision import vindr_adapt as VA


def test_verdict_uses_the_59d_59e_ruler():
    assert FT.verdict(0.91, 0.86, 0.71) == "aprovado"
    assert FT.verdict(0.91, 0.84, 0.90) == "parcial"   # sensibilidade abaixo
    assert FT.verdict(0.95, 0.95, 0.69) == "parcial"   # especificidade abaixo
    assert FT.verdict(0.80, 0.99, 0.99) == "parcial"
    assert FT.verdict(0.799, 0.99, 0.99) == "reprovado"
    crit = VA.CRITERIA["criterios_teste_vindr"]  # mesma régua da 5.9e
    for v in ("0,90", "0,85", "0,70", "0,80"):
        assert v in crit
    assert FT.KERMANY_B_MIN_AUC == VA.KERMANY_B_MIN_AUC


def test_substitution_needs_all_four_conditions():
    ok = dict(h1=True, kermany_b_auc=0.98, vindr_verdict="aprovado",
              kermany_b_sens=0.99, kermany_b_spec=0.80)
    assert FT.substitution(**ok)["decisao"] == "substitui"
    low_spec = FT.substitution(**ok | {"kermany_b_spec": 0.35})
    assert low_spec["decisao"].startswith("não substitui; limiar por população")
    assert not low_spec["S4_limiar_serve_no_kermany"]
    for change in ({"h1": False}, {"kermany_b_auc": 0.94}, {"vindr_verdict": "parcial"}):
        out = FT.substitution(**ok | change)
        assert out["decisao"] == "não substitui"


def test_criteria_document_is_complete_and_serializable():
    art = {"lj_kermany": "a", "lj_kermany_vindr": "b"}
    crit = FT.criteria(kermany_threshold=1.23, artifacts=art, comparators={"x": "c"})
    assert crit == json.loads(json.dumps(crit, ensure_ascii=False))
    l1 = crit["leitura_1_principal_hospital_novo"]
    assert l1["modelo"] == "lj_kermany" and l1["limiar_principal"]["valor"] == 1.23
    assert "AUC" in l1["metrica_principal"] and "1.073" in l1["dados"]
    assert "972" in crit["leitura_2_adaptacao_local"]["dados"]
    assert "−3,1094" in crit["leitura_2_adaptacao_local"]["limiar_principal"]
    assert "só descritivo" in crit["leitura_4_criancas_rsna"]["papel"]
    assert set(crit["substituicao_na_ferramenta"]) >= {"S1", "S2", "S3", "S4", "decisao"}
    assert crit["modelos"]["lj_kermany"].endswith("a")
