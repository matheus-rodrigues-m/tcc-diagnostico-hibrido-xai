"""Leitura única do teste final da Fase 5C (5C.3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import final_reading as FR
from tcc_diag.vision import final_test as FT
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import pooled_probe as PP
from tcc_diag.vision.ablation import _boot_indices


def _probe(rng, d: int = 1024) -> dict[str, np.ndarray]:
    return {"media": rng.normal(0, 0.1, d), "escala": rng.uniform(0.5, 2, d),
            "coef": rng.normal(0, 0.05, d), "intercepto": np.array([0.3])}


def test_gradcam_margin_matches_the_probe_margin():
    torch.manual_seed(0)
    base = CP.load_base(pretrained=False).eval()
    rng = np.random.default_rng(0)
    heads = {"a": _probe(rng), "b": _probe(rng)}
    x = torch.randn(3, 3, 224, 224)
    out = FR.lj_gradcam(base, heads, x, batch=2)
    with torch.no_grad():
        feats = CP._pool(base.features, x).numpy()
    for n, h in heads.items():
        cams, m = out[n]
        assert cams.shape == (3, 7, 7) and (cams >= 0).all()
        np.testing.assert_allclose(m, PP.margin(h, feats), rtol=1e-4, atol=1e-4)
    assert not np.allclose(out["a"][0], out["b"][0])  # cabeças diferentes, mapas diferentes


def test_full_frame_puts_the_map_inside_the_crop():
    cam = np.zeros((1, 7, 7))
    cam[0, 0, 6] = 1.0  # canto superior direito do recorte
    box = np.array([[64, 32, 128, 160]])  # x0, y0, largura, altura no cache de 256
    full = FR.to_full_frame(cam, box)
    assert full.shape == (1, G.INPUT, G.INPUT)
    s = G.INPUT / 256
    inside = np.zeros((G.INPUT, G.INPUT), bool)
    inside[int(32 * s):int(np.ceil(192 * s)), int(64 * s):int(np.ceil(192 * s))] = True
    assert full[0][~inside].max() == 0
    r, c = np.unravel_index(full[0].argmax(), full[0].shape)
    assert r < (32 + 160 / 3) * s and c > (64 + 2 * 128 / 3) * s
    # recorte = imagem inteira: igual à interpolação usual, a menos da reamostragem
    whole = FR.to_full_frame(np.random.default_rng(1).random((2, 7, 7)),
                             np.array([[0, 0, 256, 256]] * 2))
    ref = G.upsample(np.random.default_rng(1).random((2, 7, 7)))
    assert np.corrcoef(whole.ravel(), ref.ravel())[0, 1] > 0.99


def test_localization_on_known_maps():
    masks = np.zeros((2, G.INPUT, G.INPUT), bool)
    masks[:, 20:60, 20:60] = True
    mass = np.full((2, G.INPUT, G.INPUT), 1e-6)
    mass[0, 30, 30] = 1.0           # pico dentro da caixa
    mass[1, 200, 100] = 1.0         # pico no terço inferior, fora da caixa
    mass = G.to_mass(mass)
    loc = FR.localization(mass, masks)
    assert loc["pointing_game"] == 0.5 and loc["pico_no_terco_inferior"] == 0.5
    assert loc["n"] == 2 and 0 < loc["energia_na_caixa"] < 1


def test_bootstrap_auc_and_paired_comparison():
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(60, int), np.zeros(140, int)]
    m1 = y * 1.2 + rng.normal(size=200)
    m2 = y * 0.4 + rng.normal(size=200)
    b = _boot_indices(y, 300, 0)
    a = FR.auc_ci(y, m1, b)
    assert a["auc"] == pytest.approx(roc_auc_score(y, m1))
    assert a["ic95"][0] < a["auc"] < a["ic95"][1]
    groups = np.arange(200) // 2  # bootstrap por grupo (lista de índices)
    from tcc_diag.vision import evaluation as V
    bl = V.group_bootstrap_indices(groups, 200, 0)
    assert FR.auc_ci(y, m1, bl)["auc"] == a["auc"]
    p = FR.paired(y, m1, m2, b)
    assert p["diferenca"] == pytest.approx(roc_auc_score(y, m1) - roc_auc_score(y, m2))
    assert p["ic95_diferenca_bootstrap"][0] < p["diferenca"] < p["ic95_diferenca_bootstrap"][1]
    assert FR.h1(p) is (p["p_delong"] < 0.05)
    assert not FR.h1({"diferenca": -0.1, "p_delong": 0.001})
    assert not FR.h1({"diferenca": 0.1, "p_delong": 0.2})


def test_points_and_calibration():
    y = np.array([1, 1, 0, 0])
    m = np.array([2.0, -1.0, 0.5, -3.0])
    pts = FR.points(y, m, {"a": 0.0, "b": -2.0})
    assert pts["a"]["sensibilidade"] == 0.5 and pts["a"]["especificidade"] == 0.5
    assert pts["b"]["sensibilidade"] == 1.0 and pts["b"]["limiar"] == -2.0
    cal = FR.calibration(y, m)
    p = 1 / (1 + np.exp(-m))
    assert cal["brier"] == pytest.approx(np.mean((p - y) ** 2)) and 0 <= cal["ece"] <= 1


def test_best_specificity_is_the_oracle_ceiling():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    m = np.array([8, 7, 6, 1, 5, 2, 0, -1], float)
    # sens ≥ 0,75 → limiar 6: nenhum normal acima → esp 1,0; sens 1,0 → limiar 1: esp 0,5
    assert FR.best_specificity(y, m, 0.75) == 1.0
    assert FR.best_specificity(y, m, 1.0) == 0.5
    rng = np.random.default_rng(4)
    yy = rng.integers(0, 2, 300)
    mm = yy + rng.normal(size=300)
    for s in (0.85, 0.90):
        best = FR.best_specificity(yy, mm, s)
        for thr in np.unique(mm):  # nenhum limiar com a sensibilidade pedida faz melhor
            if np.mean(mm[yy == 1] >= thr) >= s:
                assert np.mean(mm[yy == 0] < thr) <= best + 1e-12


def test_constants_follow_the_preregistration():
    assert FR.MODELS == ("lj_kermany", "lj_kermany_vindr")
    assert FR.EXPECTED["k_metade_b"] == 312 and FR.EXPECTED["rsna_criancas"] == 1276
    assert set(FR.PUBLISHED.values()) == {0.698, 0.988, 0.846, 0.855}
    assert FT.N_BOOT == 2000 and FT.BOOT_SEED == 0


@pytest.mark.skipif(not FR.RSNA_INVENTORY.exists(), reason="dados locais ausentes")
def test_test_sets_carry_no_labels():
    S = FR.test_sets()
    assert {k: len(v) for k, v in S.items()} == FR.EXPECTED
    for df in S.values():
        assert list(df.columns) == ["id", "cache_path"] and df["id"].is_unique
