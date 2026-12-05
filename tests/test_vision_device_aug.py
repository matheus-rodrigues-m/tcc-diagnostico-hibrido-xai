"""Aumentação que imita outros aparelhos na sonda linear (Fase 5C.2d)."""

from __future__ import annotations

import json

import numpy as np
import torch

from tcc_diag.vision import device_aug as DA
from tcc_diag.vision import hospital_shift as HS
from tcc_diag.vision.preprocess import write_png


def _cache(tmp_path, n=3):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        write_png(tmp_path / f"{i}.png", rng.integers(0, 256, (256, 256)).astype(np.uint8))
        paths.append(f"{i}.png")
    return paths


def test_copies_are_reproducible_and_differ_between_copies_and_seeds(tmp_path):
    paths = _cache(tmp_path)
    boxes = [[20, 30, 200, 180]] * 3
    a = DA.AugCropDataset(paths, [0, 1, 0], boxes, seed=42, cache_dir=tmp_path)
    b = DA.AugCropDataset(paths, [0, 1, 0], boxes, seed=42, cache_dir=tmp_path)
    c = DA.AugCropDataset(paths, [0, 1, 0], boxes, seed=43, cache_dir=tmp_path)
    assert len(a) == 3 * DA.N_COPIES
    torch.testing.assert_close(a[4][0], b[4][0])          # mesma cópia, mesma saída
    assert not torch.allclose(a[1][0], a[1 + 3][0])       # mesma imagem, outra cópia
    assert not torch.allclose(a[1][0], c[1][0])           # outra semente
    assert a[4][1] == 1 and a[4][0].shape == (3, 224, 224)
    assert a.image_index().tolist() == [0, 1, 2] * DA.N_COPIES
    raw = a.raw(5)
    assert raw.shape == (1, 224, 224) and raw.min() >= 0 and raw.max() <= 1


def test_jitter_box_stays_inside_the_image():
    rng = np.random.default_rng(0)
    for box in ([20, 30, 200, 180], [0, 0, 256, 256], [250, 250, 6, 6]):
        for _ in range(200):
            x0, y0, w, h = DA.jitter_box(box, rng)
            assert 0 <= x0 and 0 <= y0 and x0 + w <= 256 and y0 + h <= 256
            assert w >= 8 and h >= 8
    # imagem inteira: só pode encolher, até 5% de cada lado
    x0, y0, w, h = DA.jitter_box([0, 0, 256, 256], np.random.default_rng(1))
    assert x0 <= round(0.05 * 256) and x0 + w >= 256 - round(0.05 * 256)
    still = DA.DeviceAug(box_delta=(0.0, 0.0))
    assert DA.jitter_box([20, 30, 200, 180], rng, aug=still) == (20, 30, 200, 180)


def test_photometric_is_identity_when_disabled_and_keeps_the_range():
    x = torch.rand(1, 224, 224)
    off = DA.DeviceAug(p=0.0)
    torch.testing.assert_close(DA.photometric(x, np.random.default_rng(0), off), x)
    for s in range(20):
        y = DA.photometric(x, np.random.default_rng(s))
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_grouped_folds_keep_copies_together():
    """Cópias idênticas em folds diferentes deixam a AUC interna otimista com rótulos sorteados;
    agrupando a imagem com as cópias, ela volta para perto do acaso."""
    rng = np.random.default_rng(0)
    n, k = 150, 4
    x = rng.normal(size=(n, 100))
    y = rng.integers(0, 2, n)
    X, Y = np.vstack([x] * (k + 1)), np.tile(y, k + 1)
    G = np.tile(np.arange(n), k + 1)
    _, loose = HS.fit_probe(X, Y)
    _, grouped = HS.fit_probe(X, Y, groups=G)
    assert loose["auc_cv"] > 0.9
    assert grouped["auc_cv"] < 0.65


def test_criteria_cover_the_preregistered_transformations():
    crit = DA.criteria_dict()
    assert crit == json.loads(json.dumps(crit, ensure_ascii=False))  # igual ao que vai no arquivo
    assert crit["ordem"] == " < ".join(DA.CANDIDATES_AUG)
    assert DA.CANDIDATES_AUG[0] == "Lj"  # o vencedor da 5C.2c é o mais simples
    pre = HS.CRITERIA["etapas"]["5C.2d"]
    for t in ("gama", "contraste", "ruído", "nitidez", "enquadramento"):
        assert t in pre
    assert set(crit["transformacoes"]) >= {"gama", "contraste", "ruido", "enquadramento",
                                           "borramento_ou_nitidez"}
    assert crit["sementes"] == list(DA.SEEDS) and len(DA.SEEDS) == 3
