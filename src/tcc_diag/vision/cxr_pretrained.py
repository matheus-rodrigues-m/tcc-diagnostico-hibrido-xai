"""Rede pré-treinada em radiografias de tórax (TorchXRayVision; Fase 5C.2, opção (a)).

**Por quê.** Os módulos de raio-X partem de pesos do ImageNet (fotos de objetos) e aprenderam
a pneumonia em um único hospital (Kermany). No hospital novo (VinDr-PCXR) o módulo pediátrico
caiu para AUC 0,698 (5.9d) e, na prática, 93% das radiografias saem fora do domínio (7.8b). Uma
rede que já viu centenas de milhares de radiografias de **vários hospitais** pode ter aprendido
traços menos ligados ao aparelho de cada um (Cohen et al. 2022).

**Peso usado:** `densenet121-res224-all` (DenseNet-121, 224 px, 18 saídas, uma delas
"Pneumonia"), treinado com NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR, a revisão do Google
do NIH, OpenI e RSNA Pneumonia (nome do arquivo: `nih-pc-chex-mimic_ch-google-openi-kaggle`).
Nenhuma dessas bases é pediátrica de Guangzhou (Kermany) nem do VinDr-PCXR, então a validação
do VinDr continua limpa para este candidato. O `resnet50-res512-all` fica **de fora**: inclui o
VinDr-CXR (`vin` no nome do arquivo), do mesmo grupo de pesquisa, país e fluxo de anotação do
VinDr-PCXR, o que poderia favorecer o candidato na validação do VinDr (D5C.3).

**Entrada.** A biblioteca espera 1 canal na escala [−1024, 1024] (`xrv.utils.normalize`). O
projeto lê o cache de 256 px e entrega 3 canais normalizados pelo ImageNet (`data.XrayDataset`).
`to_xrv_range` desfaz a normalização do ImageNet e passa para a escala da biblioteca **dentro da
rede**, para que o mesmo cache, os mesmos *loaders* e o mesmo laço de treino (`train.fit`) sirvam
aos dois tipos de rede, sem um segundo pré-processamento (Sculley et al. 2015, p. 5: código de
cola e caminhos paralelos são dívida técnica).

**Duas formas de uso:**
- `XrvZeroShot`: sem treino nenhum; a margem é o *logit* bruto da saída "Pneumonia" (antes do
  sigmoide e da normalização pelo ponto de operação da biblioteca, que são monotônicos e não
  mudam a AUC);
- `XrvNet`: mesma rede com a nossa cabeça `Dropout → Linear(1024, 2)` (`models.make_head`), para
  sonda linear (base congelada) ou ajuste fino completo.

Os pesos ficam em `models/pretrained/torchxrayvision/` (fora do git, como todo `*.pt`) e o
SHA-256 é conferido a cada carga.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from tcc_diag.paths import MODELS_DIR
from tcc_diag.vision.data import IMAGENET_MEAN, IMAGENET_STD

WEIGHTS = "densenet121-res224-all"
WEIGHTS_FILE = ("nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-"
                "sc15-seed0-best.pt")
WEIGHTS_SHA256 = "56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899"
# SHA-256 do primeiro download (2026-12-04, 28.382.008 bytes). A biblioteca não publica o hash;
# este valor só garante que todas as execuções usam o mesmo arquivo.
CACHE_DIR: Path = MODELS_DIR / "pretrained" / "torchxrayvision"
PRETRAIN_SETS: tuple[str, ...] = ("NIH ChestX-ray14", "PadChest", "CheXpert", "MIMIC-CXR",
                                  "NIH revisado pelo Google", "OpenI", "RSNA Pneumonia")
EXCLUDED_WEIGHTS = {
    "resnet50-res512-all": "inclui o VinDr-CXR (mesmo grupo de pesquisa, país e fluxo de "
                           "anotação do VinDr-PCXR): poderia favorecer o candidato na validação "
                           "do VinDr",
}
PNEUMONIA = "Pneumonia"
N_FEATURES = 1024
XRV_SCALE = 1024.0


def to_xrv_range(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) normalizado pelo ImageNet → (B, 1, H, W) em [−1024, 1024].

    Inverte `data.to_model_input` no canal 0 (os 3 canais são cópias do mesmo cinza) e aplica a
    escala de `xrv.utils.normalize`: (2·v − 1)·1024, com v ∈ [0, 1]."""
    v = (x[:, :1] * IMAGENET_STD[0] + IMAGENET_MEAN[0]).clamp(0, 1)
    return (2 * v - 1) * XRV_SCALE


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_path(*, download: bool = True, cache_dir: Path = CACHE_DIR) -> Path:
    """Caminho local do peso; baixa do GitHub da biblioteca na primeira vez."""
    import torchxrayvision as xrv

    p = Path(cache_dir) / WEIGHTS_FILE
    if not p.exists():
        if not download:
            raise FileNotFoundError(f"peso da TorchXRayVision ausente: {p}")
        p = Path(xrv.models.get_weights(WEIGHTS, cache_dir=str(cache_dir)))
    return p


def load_base(*, pretrained: bool = True, check_sha: bool = True,
              cache_dir: Path = CACHE_DIR) -> nn.Module:
    """DenseNet-121 da TorchXRayVision. `pretrained=False` dá a mesma arquitetura com pesos
    aleatórios (testes). Com pesos, recusa arquivo cujo SHA-256 difere do registrado."""
    import torchxrayvision as xrv

    if not pretrained:
        return xrv.models.DenseNet(weights=None, num_classes=18)
    p = weights_path(cache_dir=cache_dir)
    if check_sha and sha256(p) != WEIGHTS_SHA256:
        raise RuntimeError(f"SHA-256 do peso da TorchXRayVision não confere: {p}")
    model = xrv.models.DenseNet(weights=WEIGHTS, cache_dir=str(cache_dir))
    model.op_threshs = None  # saída em logits brutos (o ponto de operação é nosso)
    return model.eval()


def _pool(features: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # Igual a `DenseNet.features2` da biblioteca, sem o ReLU *in-place* (atrapalha o Grad-CAM)
    # e sem `fix_resolution` (a entrada já chega em 224 px).
    f = features(to_xrv_range(x))
    return F.adaptive_avg_pool2d(F.relu(f), 1).flatten(1)


class XrvZeroShot(nn.Module):
    """Sem treino: devolve (B, 2) = [0, logit de "Pneumonia"], de modo que a margem
    logit₁ − logit₀ usada no projeto é o próprio logit da biblioteca."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.features = base.features
        self.classifier = base.classifier
        import torchxrayvision as xrv

        names = getattr(base, "pathologies", xrv.datasets.default_pathologies)
        self.index = list(names).index(PNEUMONIA)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.classifier(_pool(self.features, x))[:, self.index]
        return torch.stack([torch.zeros_like(z), z], dim=1)


class XrvNet(nn.Module):
    """Base da TorchXRayVision + cabeça do projeto (`classifier`, como na DenseNet do
    torchvision, para que `models.HEAD_NAME` e `train.fit` funcionem sem mudança)."""

    def __init__(self, base: nn.Module, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        from tcc_diag.vision.models import make_head

        self.features = base.features
        self.classifier = make_head(N_FEATURES, n_classes, dropout)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return _pool(self.features, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))


def build(*, pretrained: bool = True, dropout: float = 0.3, n_classes: int = 2) -> XrvNet:
    return XrvNet(load_base(pretrained=pretrained), n_classes=n_classes, dropout=dropout)
