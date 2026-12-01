"""Etapa 6.3: funções de análise do estudo de Grad-CAM (5.5) com mapas sintéticos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcc_diag.vision import gradcam_study as GS

SEEDS = (42, 43, 44)


def cams(n=6, null=None):
    rng = np.random.default_rng(0)
    out = {"y": np.array([1, 1, 0, 0, 1, 0][:n])}
    for s in SEEDS:
        m = rng.random((n, 7, 7)).astype(np.float32)
        m /= m.sum(axis=(1, 2), keepdims=True)
        for i, ss in (null or []):
            if ss == s:
                m[i] = 1 / 49  # mapa nulo vira massa uniforme em `to_mass`
        out[f"{GS.REF}_s{s}_massa"] = m
        out[f"{GS.REF}_s{s}_margem"] = np.array([2.0, -1.0, 1.0, -3.0, 0.0, -0.5][:n])
    return out


def test_null_mask_and_ensemble_mass_skip_null_maps():
    c = cams(null=[(0, 42), (1, 42), (1, 43), (1, 44)])
    nm = GS.null_mask(c, GS.REF)
    assert nm.shape == (6, 3) and nm[0].tolist() == [True, False, False] and nm[1].all()
    em = GS.ensemble_mass(c, GS.REF)
    expected0 = (c[f"{GS.REF}_s43_massa"][0] + c[f"{GS.REF}_s44_massa"][0]) / 2
    np.testing.assert_allclose(em[0], expected0, rtol=1e-6)
    assert np.isnan(em[1]).all()  # as três nulas → sem mapa
    np.testing.assert_allclose(em[2], np.mean([c[f"{GS.REF}_s{s}_massa"][2] for s in SEEDS], 0),
                               rtol=1e-6)


def test_groups_and_occlusion_subset():
    c = cams()
    g = GS.groups(c["y"], GS.ensemble_margin(c, GS.REF))
    assert g.tolist() == ["VP", "FN", "FP", "VN", "VP", "VN"]  # margem 0 conta como positiva
    idx = GS.occlusion_subset(c, n_per_group=1, seed=0)
    picked = g[idx].tolist()
    assert picked.count("FP") == 1 and picked.count("FN") == 1  # todos os erros
    assert picked.count("VP") == 1 and picked.count("VN") == 1  # sorteio limitado
    assert len(set(idx)) == len(idx)


def test_sanity_verdict_uses_last_step():
    t = pd.DataFrame({"arch": ["a", "a", "b", "b"], "passo": [1, 2, 1, 2],
                      "spearman_mediana": [0.9, 0.05, 0.01, 0.5]})
    v = GS.sanity_verdict(t, {"S1": {"max": 0.1}})
    assert v.loc["a", "S1"] and not v.loc["b", "S1"]
    assert v.loc["b", "spearman_mediana"] == pytest.approx(0.5)


def test_criteria_frozen_matches_code():
    import json

    frozen = GS.criteria_frozen()
    assert json.loads(json.dumps(GS.CRITERIA, ensure_ascii=False)).items() <= frozen.items()
