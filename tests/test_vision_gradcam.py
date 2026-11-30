"""Testes do Grad-CAM, da randomização em cascata e da oclusão (etapa 5.5). Redes sem pesos
pré-treinados (rápidas, sem download) e entradas sintéticas."""

import numpy as np
import pytest
import torch
from torch import nn

from tcc_diag.vision import gradcam as G
from tcc_diag.vision.models import HEAD_NAME, build_model

ARCHS = ("efficientnet_b0", "densenet121", "resnet50")


def _model(arch, seed=0):
    torch.manual_seed(seed)
    m = build_model(arch, pretrained=False).eval()
    G.randomize_(getattr(m, HEAD_NAME[arch]), seed=seed)  # cabeça não nula
    return m


def _x(n=3, seed=0):
    return torch.randn(n, 3, 224, 224, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("arch", ARCHS)
def test_split_model_reproduces_forward(arch):
    m, x = _model(arch), _x(2)
    feats, head = G.split_model(m, arch)
    with torch.no_grad():
        assert torch.allclose(head(feats(x)), m(x), atol=1e-4)


@pytest.mark.parametrize("arch", ["efficientnet_b0", "resnet50"])
def test_gradcam_is_exact_cam_for_gap_linear_head(arch):
    """Com média global + linear: Σ_uv (L₊ − L₋) = Σ_uv Σ_k α_k A_k = margem − viés."""
    m, x = _model(arch), _x(3)
    pos, mg = G.gradcam(m, arch, x)
    neg, _ = G.gradcam(m, arch, x, sign=-1.0)
    lin = getattr(m, HEAD_NAME[arch])[1]
    bias = (lin.bias[1] - lin.bias[0]).item()
    assert np.allclose((pos - neg).sum((1, 2)), mg - bias, atol=1e-3)
    assert pos.shape == (3, 7, 7) and (pos >= 0).all()


@pytest.mark.parametrize("arch,layer", [("efficientnet_b0", "features"), ("resnet50", "layer4")])
def test_gradcam_matches_pytorch_grad_cam(arch, layer):
    from pytorch_grad_cam import GradCAM

    m, x = _model(arch, seed=1), _x(2, seed=1)
    target = m.features[-1] if layer == "features" else m.layer4[-1]
    with GradCAM(model=m, target_layers=[target]) as cam:
        ref = cam(input_tensor=x, targets=[lambda o: o[1] - o[0]] * len(x))
    ours, _ = G.gradcam(m, arch, x)
    ours = G.upsample(ours)
    ours = (ours - ours.min((1, 2), keepdims=True))
    ours = ours / np.maximum(ours.max((1, 2), keepdims=True), 1e-12)
    for a, b in zip(ours, ref, strict=True):
        assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.999


def test_mass_unit_and_border_fractions_on_uniform_map():
    u = np.ones((2, 7, 7))
    assert np.allclose(G.to_mass(u).sum((1, 2)), 1)
    assert np.allclose(G.to_mass(np.zeros((1, 7, 7))), 1 / 49)
    assert G.to_unit(np.array([[[0, 2], [1, 4]]])).max() == 1
    bf = G.border_fractions(np.ones((1, 224, 224)))
    assert bf["cima_baixo"][0] == pytest.approx(bf["esperado_cima_baixo"], abs=1e-9)
    assert bf["laterais"][0] == pytest.approx(bf["esperado_laterais"], abs=1e-9)
    top = np.zeros((1, 224, 224))
    top[0, :10] = 1
    assert G.border_fractions(top)["cima_baixo"][0] == pytest.approx(1.0)


def test_spearman_and_ssim_maps():
    rng = np.random.default_rng(0)
    a = rng.random((4, 7, 7))
    assert np.allclose(G.spearman_maps(a, a), 1)
    assert np.allclose(G.spearman_maps(a, -a), -1)
    assert G.spearman_maps(np.zeros((1, 7, 7)), a[:1])[0] == 0.0
    assert np.allclose(G.ssim_maps(a, a), 1)
    assert (G.ssim_maps(a, rng.random((4, 7, 7))) < 0.9).all()


@pytest.mark.parametrize("arch", ARCHS)
def test_cascade_blocks_and_randomization(arch):
    m = _model(arch)
    blocks = G.cascade_blocks(m, arch)
    assert blocks[0][0] == "cabeça"
    ids = {id(p) for _, b in blocks for p in b.parameters()}
    assert ids == {id(p) for p in m.parameters()}  # a cascata cobre a rede inteira
    # primeiro bloco com convolução (na DenseNet, `norm5` sem pré-treino já está no estado inicial)
    name, block = next((n, b) for n, b in blocks[1:] if any(isinstance(m, nn.Conv2d)
                                                             for m in b.modules()))
    before = [p.detach().clone() for p in block.parameters()]
    G.randomize_(block, seed=5)
    after1 = [p.detach().clone() for p in block.parameters()]
    G.randomize_(block, seed=5)
    after2 = [p.detach().clone() for p in block.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after1, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(after1, after2, strict=True))


class _CornerNet(nn.Module):
    """Margem = energia de alta frequência no canto superior esquerdo (32 × 32)."""

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        c = x[:, 0, :32, :32]
        e = ((c - c.mean((1, 2), keepdim=True)) ** 2).mean((1, 2))
        return torch.stack([torch.zeros_like(e), e + self.p], 1)


def test_occlusion_localizes_evidence():
    x = _x(1)
    occ = G.occlusion_map(_CornerNet(), x)
    assert occ.shape == (1, 13, 13)
    assert occ[0, 0, 0] > 0 and occ[0, 0, 0] == occ[0].max()
    assert np.allclose(occ[0, 3:, 3:], 0, atol=1e-6)  # regiões longe do canto não importam
    assert G.pool_to_grid(np.ones((2, 224, 224))).shape == (2, 13, 13)
