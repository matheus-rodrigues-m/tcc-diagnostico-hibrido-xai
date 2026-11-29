"""Testes da avaliação clínica (etapa 5.4). Só dados sintéticos: nenhum lê o teste real."""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tcc_diag.stats import delong_test
from tcc_diag.vision import evaluation as V


def _data(n=600, sep=2.0, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    m = scale * (sep * (2 * y - 1) + rng.normal(0, 1, n))
    return y, m


def test_temperature_recovers_known_scale():
    # margens calibradas multiplicadas por 3 → T ≈ 3
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(z.size) < V._sigmoid(z)).astype(int)
    assert V.fit_temperature(3 * z, y) == pytest.approx(3.0, rel=0.05)
    assert V.fit_temperature(z, y) == pytest.approx(1.0, rel=0.05)


def test_temperature_preserves_ranking_and_reduces_nll():
    y, m = _data(scale=4.0)  # excesso de confiança
    T = V.fit_temperature(m, y)
    assert T > 1
    assert V.nll(m, y, T) < V.nll(m, y)
    p = V.calibrated_proba(m, T)
    assert roc_auc_score(y, p) == pytest.approx(roc_auc_score(y, m))


def test_sigmoid_is_stable_for_large_margins():
    p = V._sigmoid(np.array([-800.0, 0.0, 800.0]))
    assert np.all(np.isfinite(p)) and p[1] == 0.5 and p[0] == 0.0 and p[2] == 1.0


def test_youden_threshold_maximizes_j():
    y, m = _data(sep=1.0)
    t = V.youden_threshold(m, y)
    j = lambda th: np.mean(m[y == 1] >= th) + np.mean(m[y == 0] < th) - 1  # noqa: E731
    grid = np.linspace(m.min(), m.max(), 2001)
    assert j(t) >= max(j(g) for g in grid) - 1e-12


def test_ece_zero_for_perfect_calibration_and_positive_otherwise():
    p = np.repeat([0.05, 0.95], 2000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(1900)], np.r_[np.ones(1900), np.zeros(100)]])
    assert V.ece(y, p) == pytest.approx(0.0, abs=1e-12)
    assert V.ece(y, np.clip(p * 0.5 + 0.5, 0, 1)) > 0.2


def test_metrics_at_uses_margin_threshold():
    y = np.array([0, 0, 1, 1])
    m = np.array([-3.0, 0.5, 0.2, 4.0])
    r = V.metrics_at(y, m, T=2.0, thr=0.0)
    assert (r["tp"], r["fp"], r["tn"], r["fn"]) == (2, 1, 1, 0)
    assert r["sensitivity"] == 1.0 and r["specificity"] == 0.5
    r2 = V.metrics_at(y, m, T=2.0, thr=0.3)
    assert (r2["tp"], r2["fp"]) == (1, 1)
    assert r["auc"] == r2["auc"] == pytest.approx(0.75)


def test_group_bootstrap_keeps_patients_together():
    groups = np.array([0, 0, 0, 1, 2, 2])
    for ix in V.group_bootstrap_indices(groups, n_boot=50, seed=3):
        g = groups[ix]
        for k in np.unique(g):
            # cada paciente sorteado entra com todas as suas imagens
            assert np.sum(g == k) % np.sum(groups == k) == 0
        assert len(np.unique(g)) <= 3


def test_bootstrap_ci_contains_point_estimate():
    y, m = _data(n=400, sep=0.8)
    boots = V.group_bootstrap_indices(np.arange(400), n_boot=300, seed=0)
    lo, hi = V.bootstrap_ci(lambda ix: roc_auc_score(y[ix], m[ix]), boots)
    assert lo < roc_auc_score(y, m) < hi


def test_mcnemar_counts_and_symmetry():
    y = np.array([1, 1, 1, 1, 0, 0])
    a = np.array([1, 1, 1, 0, 0, 0])
    b = np.array([1, 0, 0, 0, 0, 1])
    r = V.mcnemar_exact(y, a, b)
    assert (r["so_a_acerta"], r["so_b_acerta"]) == (3, 0)
    assert r["p"] == pytest.approx(0.25)
    assert V.mcnemar_exact(y, a, a)["p"] == 1.0


def test_holm_matches_manual():
    adj = V.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_delong_detects_better_model():
    y, m = _data(n=800, sep=1.0, seed=5)
    noise = np.random.default_rng(6).normal(0, 3, y.size)
    r = delong_test(y, m, m + noise)
    assert r["diff"] > 0 and r["p"] < 0.01


def test_freeze_is_idempotent_and_refuses_changes(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    margins = {"y": y}
    for a in ("a1", "a2"):
        for s in (1, 2):
            margins[(a, s)] = 3 * (2 * y - 1) + rng.normal(0, 1.5, y.size)
    path = tmp_path / "op.json"
    first = V.freeze_operating_points(margins, ("a1", "a2"), (1, 2), path=path)
    assert set(first["modelos"]) == {"a1_s1", "a1_s2", "a2_s1", "a2_s2", "ens_a1", "ens_a2"}
    again = V.freeze_operating_points(margins, ("a1", "a2"), (1, 2), path=path)
    assert again["criado_em"] == first["criado_em"]  # não regrava
    margins[("a1", 1)] = margins[("a1", 1)] + 1.0
    with pytest.raises(RuntimeError):
        V.freeze_operating_points(margins, ("a1", "a2"), (1, 2), path=path)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["protocolo"]["limiar_principal"].startswith("margem 0")


def test_ensemble_is_mean_of_seed_margins():
    margins = {("x", 1): np.array([1.0, -2.0]), ("x", 2): np.array([3.0, 0.0])}
    e = V.ensemble_margins(margins, ("x",), (1, 2))
    assert np.allclose(e["ens_x"], [2.0, -1.0])


def test_jpeg_roundtrip_q75_matches_test_quantization():
    import io

    from PIL import Image

    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(120, 30, (64, 80)), 0, 255).astype(np.uint8)
    out = V.jpeg_roundtrip(img, 75)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert 0 < np.abs(out.astype(int) - img).mean() < 20  # perde informação, mas pouca
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=75)
    buf.seek(0)
    with Image.open(buf) as im:
        assert np.mean(im.quantization[0]) == pytest.approx(29.03125)


def test_downscale_and_crop_geometry():
    img = np.zeros((1300, 1640), np.uint8)
    assert V.downscale(img, 0.5).shape == (650, 820)
    c = V.crop_to_aspect(img, 1.5)
    assert c.shape[1] == 1640 and c.shape[1] / c.shape[0] == pytest.approx(1.5, rel=0.01)
    wide = np.zeros((700, 1400), np.uint8)
    assert V.crop_to_aspect(wide, 1.5).shape == wide.shape  # já é mais larga


def test_counterfactual_variants_keep_original_untouched():
    vs = V.counterfactual_variants(0.65, 1.5)
    assert set(vs) == {"original", "jpeg75", "resolucao", "proporcao", "faixas",
                       "proporcao_inversa", "combinada"}
    img = (np.arange(400 * 500) % 251).astype(np.uint8).reshape(400, 500)
    assert np.array_equal(vs["original"](img), img)
    assert vs["combinada"](img).shape == (217, 325)


def test_geometry_controls():
    img = np.full((1300, 1640), 200, np.uint8)
    f = V.crop_keep_geometry(img, 1.5)
    assert f.shape == img.shape  # geometria preservada
    removed = img.shape[0] - V.crop_to_aspect(img, 1.5).shape[0]
    assert (f == 0).all(axis=1).sum() == removed  # mesmas faixas removidas, agora pretas
    n = V.crop_width_to_aspect(img, 1.0)
    assert n.shape == (1300, 1300)
