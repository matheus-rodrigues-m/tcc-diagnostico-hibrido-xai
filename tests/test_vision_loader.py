"""Etapa 4.4 — Dataset, augmentation, pesos de classe e DataLoader."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tcc_diag.vision import data as D
from tcc_diag.vision.preprocess import write_png


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    """Mini-cache sintético: metade esquerda clara e direita escura (assimetria detectável)."""
    root = tmp_path_factory.mktemp("cache_MECATRÔNICA")  # caminho não-ASCII, como o do projeto
    paths = []
    for i in range(6):
        img = np.full((256, 256), 40, np.uint8)
        img[:, :128] = 200
        img[100:150, 100:150] = 30 + 10 * i
        p = f"img{i}.png"
        write_png(root / p, img)
        paths.append(p)
    return root, paths


def test_eval_item_shape_normalization_and_determinism(cache):
    root, paths = cache
    ds = D.XrayDataset(paths, [0, 1, 0, 1, 0, 1], cache_dir=root)
    x, y = ds[0]
    assert x.shape == (3, D.INPUT_SIZE, D.INPUT_SIZE) and x.dtype == torch.float32 and y == 0
    torch.testing.assert_close(x, ds[0][0], rtol=0, atol=0)  # avaliação determinística
    g = D.denormalize(x)
    torch.testing.assert_close(g[0], g[1], rtol=0, atol=1e-6)  # 3 canais iguais (cinza replicado)
    torch.testing.assert_close(g[1], g[2], rtol=0, atol=1e-6)


def test_train_augmentation_varies_but_never_mirrors(cache):
    root, paths = cache
    ds = D.XrayDataset(paths, [0] * 6, cache_dir=root, train=True)
    torch.manual_seed(0)
    outs = [D.denormalize(ds[0][0])[0] for _ in range(40)]
    assert any(not torch.equal(outs[0], o) for o in outs[1:])  # a augmentation muda a imagem
    half = D.INPUT_SIZE // 2
    assert all(
        o[:, :half].mean() > o[:, half:].mean() + 0.2 for o in outs
    )  # lado claro fica à esquerda


def test_train_augmentation_is_reproducible_with_seed(cache):
    root, paths = cache
    ds = D.XrayDataset(paths, [0] * 6, cache_dir=root, train=True)
    torch.manual_seed(123)
    a = ds[2][0]
    torch.manual_seed(123)
    torch.testing.assert_close(a, ds[2][0], rtol=0, atol=0)


def test_contrast_mode_is_applied(cache):
    root, paths = cache
    raw = D.XrayDataset(paths, [0] * 6, cache_dir=root).load_gray(0)
    he = D.XrayDataset(paths, [0] * 6, cache_dir=root, contrast="he").load_gray(0)
    assert not np.array_equal(raw, he)


def test_class_weights_balance_the_loss():
    y = np.array([1] * 75 + [0] * 25)
    w = D.class_weights(y)
    torch.testing.assert_close(w, torch.tensor([2.0, 2 / 3]))
    assert w[0] * 25 == pytest.approx(w[1] * 75)  # cada classe pesa o mesmo no total
    with pytest.raises(ValueError):
        D.class_weights(np.ones(10, int))


def test_loader_batches_and_shuffle_reproducible(cache):
    root, paths = cache
    ds = D.XrayDataset(paths, [0, 1, 0, 1, 0, 1], cache_dir=root)
    order = [
        torch.cat([b[1] for b in D.make_loader(ds, batch_size=4, shuffle=True, seed=7)])
        for _ in range(2)
    ]
    torch.testing.assert_close(order[0], order[1])
    xb, yb = next(iter(D.make_loader(ds, batch_size=4)))
    assert xb.shape == (4, 3, D.INPUT_SIZE, D.INPUT_SIZE) and yb.dtype == torch.int64
