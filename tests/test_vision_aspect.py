"""Testes da etapa 5.4b: augmentation de proporção, compatibilidade das configurações antigas e
critérios de aceitação. Dados sintéticos; nenhum lê o teste do Kermany."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import ks_2samp

from tcc_diag.vision import ablation as A
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import remediation as R
from tcc_diag.vision.train import TrainConfig


def _box(h=256, w=256, bh=100, bw=80):
    x = torch.zeros(1, h, w)
    t, left = (h - bh) // 2, (w - bw) // 2
    x[0, t:t + bh, left:left + bw] = 1.0
    return x


def _extent(x):
    on = x[0] > 0.5
    rows, cols = on.any(1).nonzero(), on.any(0).nonzero()
    return int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1)


def test_stretch_identity_and_shape():
    x = torch.rand(1, 256, 256)
    assert D.stretch_aspect(x, 1.0) is x
    for s in (0.6, 0.8, 1.3, 1.6):
        assert D.stretch_aspect(x, s).shape == x.shape


@pytest.mark.parametrize("s", [0.625, 0.8, 1.25, 1.6])
def test_stretch_changes_apparent_shape_by_s_and_keeps_area(s):
    x = _box()
    h0, w0 = _extent(x)
    h1, w1 = _extent(D.stretch_aspect(x, s))
    assert (w1 / h1) / (w0 / h0) == pytest.approx(s, rel=0.04)
    assert (w1 * h1) / (w0 * h0) == pytest.approx(1.0, rel=0.04)


def test_stretch_pads_with_black_on_the_shrunk_axis():
    x = torch.ones(1, 256, 256)
    narrow = D.stretch_aspect(x, 0.64)  # largura × 0,8: faixas pretas laterais
    assert (narrow[0, :, :20] == 0).all() and (narrow[0, :, -20:] == 0).all()
    assert (narrow[0, :, 128] > 0.99).all()  # altura × 1,25: recortada, sem faixas
    wide = D.stretch_aspect(x, 1.5625)
    assert (wide[0, :20, :] == 0).all() and (wide[0, 128, :] > 0.99).all()


def test_aspect_aug_validates_mode_and_cap():
    with pytest.raises(ValueError):
        D.AspectAug("girar")
    with pytest.raises(ValueError):
        D.AspectAug("aleatoria", cap=0.9)


def test_random_mode_is_bounded_log_uniform_and_ignores_aspect():
    torch.manual_seed(0)
    smp = D.AspectSampler(D.AspectAug("aleatoria", cap=1.6))
    f = np.log([smp.factor(1.2) for _ in range(4000)])
    g = np.log([smp.factor(1.9) for _ in range(4000)])
    assert np.abs(f).max() <= math.log(1.6) + 1e-12
    assert abs(f.mean()) < 0.02 and f.std() == pytest.approx(math.log(1.6) / math.sqrt(3),
                                                             rel=0.05)
    assert ks_2samp(f, g).pvalue > 0.01


def test_resample_mode_makes_apparent_aspect_independent_of_class():
    rng = np.random.default_rng(0)
    a0, a1 = rng.lognormal(np.log(1.22), 0.1, 1500), rng.lognormal(np.log(1.49), 0.15, 3500)
    aspects, labels = np.r_[a0, a1], np.r_[np.zeros(1500), np.ones(3500)].astype(int)
    torch.manual_seed(1)
    smp = D.AspectSampler(D.AspectAug("reamostra", cap=1.6), aspects, labels)
    idx = rng.integers(0, len(aspects), 6000)
    # forma aparente ∝ 1/a no cache; depois do fator s: s/a = 1/a′
    app = np.array([smp.factor(aspects[i]) / aspects[i] for i in idx])
    y = labels[idx]
    before = ks_2samp(1 / aspects[labels == 0], 1 / aspects[labels == 1])
    assert before.pvalue < 1e-6
    assert ks_2samp(app[y == 0], app[y == 1]).pvalue > 0.01  # o rótulo não está mais na forma


def test_resample_needs_both_classes():
    with pytest.raises(ValueError):
        D.AspectSampler(D.AspectAug("reamostra"), [1.2, 1.3], [1, 1])


def test_sampler_is_reproducible_with_seed():
    smp = D.AspectSampler(D.AspectAug("reamostra"), [1.0, 1.2, 1.5, 2.0], [0, 0, 1, 1])
    torch.manual_seed(7)
    a = [smp.factor(1.3) for _ in range(50)]
    torch.manual_seed(7)
    assert a == [smp.factor(1.3) for _ in range(50)]


def test_dataset_requires_aspects_only_in_training(tmp_path):
    from tcc_diag.vision.preprocess import write_png
    write_png(tmp_path / "a.png", np.full((256, 256), 128, np.uint8))
    aug = D.AspectAug("aleatoria")
    with pytest.raises(ValueError):
        D.XrayDataset(["a.png"], [1], train=True, cache_dir=tmp_path, aspect_aug=aug)
    ev = D.XrayDataset(["a.png"], [1], train=False, cache_dir=tmp_path, aspect_aug=aug)
    assert ev.sampler is None
    tr = D.XrayDataset(["a.png"], [1], train=True, cache_dir=tmp_path, aspects=[1.4],
                       aspect_aug=aug)
    x, y = tr[0]
    assert x.shape == (3, 224, 224) and y == 1


def test_is_done_accepts_old_runs_without_new_fields(tmp_path):
    old = TrainConfig().to_dict()
    for k in ("aspect_aug", "aspect_cap"):
        old.pop(k)
    (tmp_path / "run.json").write_text(json.dumps({"config": old}), encoding="utf-8")
    (tmp_path / "post.json").write_text("{}", encoding="utf-8")
    assert A.is_done(tmp_path, TrainConfig())
    assert not A.is_done(tmp_path, TrainConfig(aspect_aug="reamostra"))


def test_freeze_document_is_idempotent_and_refuses_changes(tmp_path):
    p = tmp_path / "c.json"
    first = V.freeze_document(p, {"a": 1, "b": [1, 2]})
    assert V.freeze_document(p, {"a": 1, "b": [1, 2]})["criado_em"] == first["criado_em"]
    with pytest.raises(RuntimeError):
        V.freeze_document(p, {"a": 2, "b": [1, 2]})


def test_remediation_grid_and_configs():
    win = {"contrast": "raw", "finetune": True}
    for st in (R.B, R.C):
        assert len(R.grid(st)) == 6 and {g["arm"] for g in R.grid(st)} == set(st.arms)
        with pytest.raises(ValueError):
            R.make_config(st, "none", 42, win=win)
    cfg = R.make_config(R.B, "reamostra", 43, win=win)
    assert (cfg.arch, cfg.aspect_aug, cfg.aspect_cap, cfg.seed, cfg.aspect_fill, cfg.band_p) == (
        "efficientnet_b0", "reamostra", 1.6, 43, "preto", 0.0)
    cfg = R.make_config(R.C, "aleatoria", 44, win=win)
    assert (cfg.aspect_aug, cfg.aspect_fill, cfg.band_p, cfg.band_max) == ("aleatoria", "cobre",
                                                                            0.5, 0.2)
    assert R.B.gates == ("C1", "C2", "C3", "C4", "C5") and R.C.gates[-1] == "C6"
    assert R.run_dir(R.B, "aleatoria", 42) != R.run_dir(R.C, "aleatoria", 42)
    assert R.B.criteria_file.name == "11b_criterios.json"
    assert R.C.criteria_file.name == "11c_criterios.json"
    # C1–C5 idênticos nas duas etapas: só se acrescenta o C6
    assert {k: v for k, v in R.C.criteria["criterios"].items() if k != "C6"} == \
        R.B.criteria["criterios"]


def test_step_54b_criteria_unchanged_since_preregistration():
    f = R.B.criteria_file
    if not f.is_file():
        pytest.skip("critérios da 5.4b ausentes")
    old = json.loads(f.read_text(encoding="utf-8"))
    old.pop("criado_em")
    assert old == R.B.criteria


def _fake_inputs(st, spec_prop, sens_inv, shift=0.0, band_spec=None):
    """margens e resumos de intervenções para os braços base + os da etapa."""
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(500)].astype(int)
    margins = {"y": y}
    rs = {"y": y, "view": np.array(["AP"] * 700)}
    arms = ("base", *st.arms)
    for a in arms:
        for s in R.SEEDS:
            off = shift * (a != "base")
            margins[f"{a}_s{s}"] = 6 * (2 * y - 1) + rng.normal(0, 1, y.size) + off
            rs[f"{a}_s{s}"] = 0.8 * (2 * y - 1) + rng.normal(0, 1, y.size)
    rows = []
    for v in R.CF_VARIANTS:
        for a in arms:
            rows.append({"variante": v, "braco": a, "margem_normais": -5, "margem_pneumonias": 5,
                         "especificidade": spec_prop[a] if v == "proporcao" else 0.99,
                         "sensibilidade": sens_inv[a] if v == "proporcao_inversa" else 0.99})
    band_spec = band_spec or {}
    bands = pd.DataFrame([{"variante": v, "braco": a, "especificidade": band_spec.get(a, 0.97),
                           "sensibilidade": 0.99, "margem_normais": -5, "margem_pneumonias": 5}
                          for v in R.BAND_VARIANTS for a in arms])
    return margins, pd.DataFrame(rows), rs, bands


def test_assess_and_choose_simplest_approved():
    st = R.B
    margins, cfs, rs, _ = _fake_inputs(st, {"base": 0.55, "aleatoria": 0.80, "reamostra": 0.97},
                                       {"base": 0.86, "aleatoria": 0.97, "reamostra": 0.98})
    t = R.assess(st, margins, cfs, rs).set_index("braco")
    assert not t.loc["base", "aprovado"] and not t.loc["aleatoria", "C1"]
    assert t.loc["reamostra", "aprovado"]
    chosen, rule = R.choose(st, margins, t.reset_index())
    assert chosen == "reamostra" and list(rule["braco"]) == ["reamostra"]
    margins, cfs, rs, _ = _fake_inputs(st, {"base": 0.55, "aleatoria": 0.95, "reamostra": 0.97},
                                       {"base": 0.86, "aleatoria": 0.97, "reamostra": 0.98})
    chosen, _ = R.choose(st, margins, R.assess(st, margins, cfs, rs))
    assert chosen == "aleatoria"  # os dois aprovados e equivalentes: o mais simples


def test_assess_rejects_validation_loss():
    st = R.B
    margins, cfs, rs, _ = _fake_inputs(st, {"base": 0.55, "aleatoria": 0.95, "reamostra": 0.97},
                                       {"base": 0.86, "aleatoria": 0.97, "reamostra": 0.98},
                                       shift=-6.0)  # tudo vira normal: especificidade 1, sens 0
    t = R.assess(st, margins, cfs, rs).set_index("braco")
    assert not t.loc["aleatoria", "C4"] and not t.loc["reamostra", "aprovado"]
    assert R.choose(st, margins, t.reset_index()) == (None, None)


def test_assess_c6_band_criterion():
    st = R.C
    margins, cfs, rs, bands = _fake_inputs(
        st, {"base": 0.55, "aleatoria": 0.95, "reamostra": 0.97},
        {"base": 0.86, "aleatoria": 0.97, "reamostra": 0.98},
        band_spec={"base": 0.25, "aleatoria": 0.60, "reamostra": 0.93})
    with pytest.raises(ValueError):
        R.assess(st, margins, cfs, rs)  # C6 exige as faixas
    t = R.assess(st, margins, cfs, rs, bands).set_index("braco")
    assert t.loc["aleatoria", "C1"] and not t.loc["aleatoria", "C6"]
    assert not t.loc["aleatoria", "aprovado"] and t.loc["reamostra", "aprovado"]
    assert t.loc["reamostra", "esp_faixas_min"] == pytest.approx(0.93)
    assert R.choose(st, margins, t.reset_index())[0] == "reamostra"


def test_cover_stretch_never_adds_flat_regions():
    x = torch.rand(1, 256, 256) * 0.8 + 0.1  # sem pixels pretos
    for s in (0.625, 0.8, 1.25, 1.6):
        out = D.stretch_aspect_cover(x, s)
        assert out.shape == x.shape and (out > 0.05).all()
    box = _box()
    h0, w0 = _extent(box)
    for s in (0.625, 1.6):
        h1, w1 = _extent(D.stretch_aspect_cover(box, s))
        assert (w1 / h1) / (w0 / h0) == pytest.approx(s, rel=0.04)
    assert D.stretch_aspect_cover(x, 1.0) is x


def test_flat_bands_are_class_independent_and_bounded():
    x = torch.rand(1, 100, 120) * 0.5 + 0.25
    aug = D.BandAug(p=1.0, max_frac=0.2)
    torch.manual_seed(0)
    seen = set()
    for _ in range(300):
        out = D.flat_bands(x, aug)
        changed = out != x
        rows, cols = changed.all(dim=-1)[0], changed.all(dim=-2)[0]
        top, bottom = bool(rows[0]), bool(rows[-1])
        left, right = bool(cols[0]), bool(cols[-1])
        seen.add((top, bottom, left, right))
        assert rows.sum() <= 2 * 20 + 1 and cols.sum() <= 2 * 24 + 1  # largura ≤ 20%
        vals = out[changed]
        assert vals.numel() > 0 and torch.allclose(vals, vals[0].expand_as(vals))  # um tom só
    assert len(seen) == 6  # as 6 configurações aparecem
    torch.manual_seed(1)
    kept = sum(torch.equal(D.flat_bands(x, D.BandAug(p=0.5)), x) for _ in range(400))
    assert 150 < kept < 250
    assert torch.equal(D.flat_bands(x, D.BandAug(p=0.0)), x)
    with pytest.raises(ValueError):
        D.BandAug(p=1.5)
    with pytest.raises(ValueError):
        D.AspectAug("aleatoria", fill="espelho")


def test_dataset_applies_bands_only_in_training(tmp_path):
    from tcc_diag.vision.preprocess import write_png
    write_png(tmp_path / "a.png", np.full((256, 256), 128, np.uint8))
    band = D.BandAug(p=1.0)
    tr = D.XrayDataset(["a.png"], [0], train=True, cache_dir=tmp_path, aspects=[1.2],
                       aspect_aug=D.AspectAug("aleatoria", fill="cobre"), band_aug=band)
    ev = D.XrayDataset(["a.png"], [0], train=False, cache_dir=tmp_path, band_aug=band)
    assert tr.band_aug.p == 1.0 and ev.band_aug.p == 0.0
    assert tr.stretch is D.stretch_aspect_cover and ev.stretch is D.stretch_aspect
    assert tr[0][0].shape == (3, 224, 224)


@pytest.mark.skipif(not D.KERMANY_INVENTORY.is_file(), reason="inventário do Kermany ausente")
def test_counterfactual_params_match_step_54():
    summary = V.METRICS_DIR / "11_avaliacao_resumo.json"
    if not summary.is_file():
        pytest.skip("resumo da 5.4 ausente")
    cf = json.loads(summary.read_text(encoding="utf-8"))["contrafactual"]
    factor, aspect = V.counterfactual_params()
    assert factor == pytest.approx(cf["fator"]) and aspect == pytest.approx(cf["proporcao_alvo"])


def test_band_variant_controls():
    img = np.tile(np.arange(1640, dtype=np.uint8)[None] % 200 + 30, (1300, 1)).astype(np.uint8)
    black = V.band_variant(img, 1.5)
    assert np.array_equal(black, V.crop_keep_geometry(img, 1.5))  # = controle `faixas` da 5.4
    removed = img.shape[0] - V.crop_to_aspect(img, 1.5).shape[0]
    lat = V.band_variant(img, 1.5, where="lateral")
    assert (lat == 0).sum() == pytest.approx((black == 0).sum(), rel=0.01)  # mesma área
    assert (lat[:, 0] == 0).all() and (lat[0, 800] != 0)
    mean = V.band_variant(img, 1.5, fill="mean")
    assert (mean[0] == round(float(img.mean()))).all() and mean.shape == img.shape
    edge = V.band_variant(img, 1.5, fill="edge")
    assert np.array_equal(edge[0], img[removed // 2])
    with pytest.raises(ValueError):
        V.band_variant(img, 1.5, fill="ruido")


def test_flat_border_runs():
    img = np.random.default_rng(0).integers(0, 255, (100, 120)).astype(np.uint8)
    top = img.copy()
    top[:7] = 0
    assert V.flat_border_runs(top) == {"top": 7, "bottom": 0, "left": 0, "right": 0}
    side = img.copy()
    side[:, -11:] = 40
    assert V.flat_border_runs(side)["right"] == 11
    assert V.flat_border_runs(np.zeros((10, 12), np.uint8))["top"] == 10
