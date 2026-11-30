"""Grad-CAM, teste de sanidade e oclusão (etapa 5.5).

**Grad-CAM** (Selvaraju et al. 2017; receita em Molnar, *Interpretable ML*, cap. "Pixel
Attribution", seção Grad-CAM). Para a camada convolucional final A (k mapas de u × v):

    α_k = média_uv ∂y/∂A_k,uv        L = ReLU(Σ_k α_k A_k)

- **Alvo y = margem** (logit₁ − logit₀), a mesma grandeza que decide a classe (limiar 0) e
  que ordena as imagens na AUC. L mostra onde está a evidência **a favor de pneumonia**. Com
  y = −margem, obtém-se a evidência a favor de normal.
- **Camadas** (as do plano mestre): EfficientNet-B0 `features` (saída do último bloco,
  1280 × 7 × 7), DenseNet-121 `features` (= `features.norm5`, 1024 × 7 × 7) e ResNet-50
  `layer4` (2048 × 7 × 7). Nas três, o mapa nativo é de 7 × 7 para a entrada de 224 px: a
  localização é grosseira (Molnar, seção Guided Grad-CAM).
- **Implementação funcional:** cada rede é dividida em `features` → cabeça, e o gradiente é tirado
  com `torch.autograd.grad` sobre A. Não usa *hooks*, porque a DenseNet do torchvision aplica um
  ReLU *in-place* logo depois de `norm5`. O resultado é conferido contra a biblioteca
  `pytorch-grad-cam` nos testes. Avaliação em float32 e em modo de avaliação (sem dropout).
- **Conjunto de sementes:** cada mapa é convertido em distribuição de massa (soma 1) e as 3 sementes
  são promediadas.

**Teste de sanidade por randomização em cascata** (Adebayo et al. 2018). Os pesos são
reinicializados do topo (cabeça) para a base, um bloco por vez. Se o mapa não muda, ele não depende
do que a rede aprendeu (seria um detector de bordas). Molnar resume: o Grad-CAM passou no teste, e
o Guided Backprop e o Guided Grad-CAM falharam. Medidas: correlação de Spearman (7 × 7) e SSIM
(224 × 224) entre o mapa treinado e o randomizado.

**Oclusão** (Zeiler & Fergus 2014; Kermany et al. 2018, p. 13, com caixa de 20 × 20 px nas imagens
de OCT). Um segundo método, independente de gradientes. Molnar recomenda comparar métodos porque
os mapas de pixel são frágeis (Ghorbani 2019; Kindermans 2019). A região é **borrada** (gaussiana)
em vez de pintada de cinza, porque uma região lisa é, ela mesma, um sinal para estas redes (atalho
das bordas lisas, T30). O mapa é a queda da margem quando cada região é borrada (positivo =
evidência de pneumonia).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
from torch import nn
from torchvision.transforms import v2

INPUT = 224


# ------------------------------------------------------------------ divisão da rede


def split_model(model: nn.Module, arch: str) -> tuple[Callable, Callable]:
    """(features: x → A, cabeça: A → logits) com A = a camada-alvo do Grad-CAM."""
    if arch == "efficientnet_b0":
        return model.features, lambda A: model.classifier(torch.flatten(model.avgpool(A), 1))
    if arch == "densenet121":
        def head(A):
            return model.classifier(torch.flatten(F.adaptive_avg_pool2d(F.relu(A), 1), 1))
        return model.features, head
    if arch == "resnet50":
        def feats(x):
            m = model
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            return m.layer4(m.layer3(m.layer2(m.layer1(x))))
        return feats, lambda A: model.fc(torch.flatten(model.avgpool(A), 1))
    raise ValueError(f"arquitetura desconhecida: {arch}")


def margin_of(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, 1] - logits[:, 0]


# ------------------------------------------------------------------ Grad-CAM


def gradcam(model: nn.Module, arch: str, x: torch.Tensor, *, sign: float = 1.0,
            batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """(mapas nativos (n, 7, 7) sem normalizar, margens (n,)). `sign=-1`: evidência de normal."""
    model.eval()
    feats, head = split_model(model, arch)
    device = next(model.parameters()).device
    cams, margins = [], []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(device, torch.float32)
        with torch.no_grad():
            A0 = feats(xb)
        with torch.enable_grad():
            A = A0.detach().requires_grad_(True)  # o gradiente só precisa chegar até A
            m = margin_of(head(A))
            (g,) = torch.autograd.grad((sign * m).sum(), A)
        alpha = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((alpha * A).sum(dim=1))
        cams.append(cam.detach().cpu().numpy())
        margins.append(m.detach().cpu().numpy())
    return np.concatenate(cams), np.concatenate(margins)


def upsample(cams: np.ndarray, size: int = INPUT) -> np.ndarray:
    """Interpolação bilinear dos mapas nativos para size × size (como na sobreposição usual)."""
    t = torch.from_numpy(np.asarray(cams, np.float32))[:, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()


def to_mass(maps: np.ndarray) -> np.ndarray:
    """Normaliza cada mapa para somar 1 (mapa todo zero → uniforme)."""
    m = np.asarray(maps, np.float64)
    s = m.reshape(len(m), -1).sum(1)
    out = np.where(s[:, None, None] > 0, m / np.where(s > 0, s, 1)[:, None, None],
                   1.0 / m[0].size)
    return out


def to_unit(maps: np.ndarray) -> np.ndarray:
    """Normaliza cada mapa para [0, 1] pelo máximo (para exibição e SSIM)."""
    m = np.asarray(maps, np.float64)
    mx = m.reshape(len(m), -1).max(1)
    return m / np.where(mx > 0, mx, 1)[:, None, None]


def ensemble_cam(models: list[nn.Module], arch: str, x: torch.Tensor, **kw
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Média das massas (7 × 7) das sementes e média das margens."""
    out = [gradcam(m, arch, x, **kw) for m in models]
    return (np.mean([to_mass(c) for c, _ in out], axis=0),
            np.mean([mg for _, mg in out], axis=0))


# ------------------------------------------------------------------ comparação de mapas


def spearman_maps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman por imagem; mapa constante (sem informação) → 0."""
    out = []
    for u, v in zip(np.asarray(a), np.asarray(b), strict=True):
        u, v = u.ravel(), v.ravel()
        if np.ptp(u) == 0 or np.ptp(v) == 0:
            out.append(0.0)
        else:
            out.append(float(spearmanr(u, v).statistic))
    return np.array(out)


def ssim_maps(a: np.ndarray, b: np.ndarray, size: int = INPUT) -> np.ndarray:
    """SSIM por imagem entre os mapas ampliados e normalizados para [0, 1]."""
    ua, ub = to_unit(upsample(a, size)), to_unit(upsample(b, size))
    return np.array([structural_similarity(u, v, data_range=1.0) for u, v in zip(ua, ub,
                                                                                    strict=True)])


def border_fractions(mass: np.ndarray, band: float = 0.125) -> dict:
    """Fração da massa (mapas ampliados) nas faixas de cima e de baixo, nas laterais (sem os
    cantos já contados) e no centro. Referência para massa uniforme: 2b, 2b(1 − 2b) e (1 − 2b)²."""
    m = np.asarray(mass, np.float64)
    m = m / m.reshape(len(m), -1).sum(1)[:, None, None]
    n = m.shape[-1]
    k = round(band * n)
    tb = m[:, :k].sum((1, 2)) + m[:, n - k:].sum((1, 2))
    lat = m[:, k:n - k, :k].sum((1, 2)) + m[:, k:n - k, n - k:].sum((1, 2))
    return {"cima_baixo": tb, "laterais": lat, "centro": 1 - tb - lat,
            "esperado_cima_baixo": 2 * k / n, "esperado_laterais": 2 * (k / n) * (1 - 2 * k / n)}


# ------------------------------------------------------------------ sanidade por randomização


def cascade_blocks(model: nn.Module, arch: str) -> list[tuple[str, nn.Module]]:
    """Blocos do topo para a base, na ordem da randomização em cascata."""
    if arch == "efficientnet_b0":
        feats = list(model.features.named_children())
        return [("cabeça", model.classifier)] + [(f"features.{n}", m) for n, m in feats[::-1]]
    if arch == "densenet121":
        feats = list(model.features.named_children())
        return [("cabeça", model.classifier)] + [(f"features.{n}", m) for n, m in feats[::-1]]
    if arch == "resnet50":
        names = ["layer4", "layer3", "layer2", "layer1", "bn1", "conv1"]
        return [("cabeça", model.fc)] + [(n, getattr(model, n)) for n in names]
    raise ValueError(arch)


@torch.no_grad()
def randomize_(module: nn.Module, seed: int) -> None:
    """Reinicializa os pesos do bloco (inicialização padrão do PyTorch; BatchNorm volta a média 0,
    variância 1). A cabeça zerada do treino recebe pesos aleatórios N(0; 0,01²) em vez de zeros,
    para não anular o gradiente."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    for m in module.modules():
        if isinstance(m, nn.Linear):
            m.weight.copy_(torch.randn(m.weight.shape, generator=gen) * 0.01)
            m.bias.zero_()
        elif hasattr(m, "reset_parameters"):
            m.reset_parameters()
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()


# ------------------------------------------------------------------ oclusão


@torch.no_grad()
def occlusion_map(model: nn.Module, x: torch.Tensor, *, patch: int = 32, stride: int = 16,
                  sigma: float = 8.0, batch: int = 128) -> np.ndarray:
    """Queda da margem ao borrar cada região (n, g, g), g = (224 − patch)/stride + 1."""
    model.eval()
    device = next(model.parameters()).device
    n, _, h, w = x.shape
    pos = [(r, c) for r in range(0, h - patch + 1, stride) for c in range(0, w - patch + 1, stride)]
    g = int(round(len(pos) ** 0.5))
    k = int(2 * round(3 * sigma) + 1)
    out = np.zeros((n, g, g), np.float32)
    for i in range(n):
        xi = x[i:i + 1].to(device, torch.float32)
        base = margin_of(model(xi)).item()
        blur = v2.functional.gaussian_blur(xi, [k, k], [sigma, sigma])
        drops = []
        for j in range(0, len(pos), batch):
            chunk = pos[j:j + batch]
            xb = xi.repeat(len(chunk), 1, 1, 1)
            for t, (r, c) in enumerate(chunk):
                xb[t, :, r:r + patch, c:c + patch] = blur[0, :, r:r + patch, c:c + patch]
            drops.append(base - margin_of(model(xb)).cpu().numpy())
        out[i] = np.concatenate(drops).reshape(g, g)
    return out


def pool_to_grid(maps224: np.ndarray, *, patch: int = 32, stride: int = 16) -> np.ndarray:
    """Média de mapas de 224 px nas mesmas janelas da oclusão (para comparar os dois métodos)."""
    m = torch.from_numpy(np.asarray(maps224, np.float32))[:, None]
    return F.avg_pool2d(m, kernel_size=patch, stride=stride)[:, 0].numpy()
