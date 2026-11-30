"""Dataset, augmentation e DataLoader das radiografias (etapa 4.4).

Fluxo de uma imagem: PNG 256×256 do cache → contraste (`raw`/`he`/`clahe{c}`) → [treino:
augmentation] → 224×224 (anti-serrilhado) → 3 canais iguais → normalização ImageNet.

**Augmentation (só no treino, depois da divisão; Shorten & Khoshgoftaar 2019, p. 7).** Só
transformações "seguras", isto é, que preservam o rótulo:
- rotação ±10°, translação ≤ 5%, escala 0,9–1,1 (variação de posicionamento do paciente);
- brilho e contraste ±10% (variação de exposição).
**Sem espelhamento:** o horizontal inverteria a lateralidade (coração à direita, situs inversus
artificial), e o vertical não ocorre na prática clínica.

**Entrada das redes:** 224×224, o tamanho nativo das três arquiteturas pré-treinadas no ImageNet
(He 2016; Huang 2017; Tan & Le 2019). A imagem cinza é replicada nos 3 canais e normalizada com a
média e o desvio do ImageNet, como os pesos esperam.

**Desbalanceamento** (~3:1 pneumonia:normal no treino do Kermany): pesos por classe na perda,
w_c = n / (K · n_c). Sebastian et al. 2025 (Tab. 6, p. 14): mesmo com tratamento do
desbalanceamento, a ResNet-50 padrão tem especificidade de 65,4%.

**Augmentation de proporção (etapa 5.4b, opcional; D5.29).** O cache estica cada imagem para
256×256, e a proporção original a = largura/altura fica codificada na forma aparente do tórax
(atalho geométrico, T29). `stretch_aspect` muda essa forma por um fator s, preservando a área:
o eixo x é esticado por √s e o y por 1/√s, recortando ou completando com preto para manter o
tamanho. Dois modos (`AspectAug.mode`):
- `aleatoria`: log s ~ U(−log c, log c), independente da imagem (o que se faria sem conhecer
  o atalho);
- `reamostra`: sorteia uma classe com probabilidade 1/2 e uma proporção a′ entre as imagens de
  treino dessa classe; s = a / a′. A forma aparente passa a depender só de a′, que tem a mesma
  distribuição nas duas classes: a proporção deixa de informar o rótulo no treino.
Nos dois, s é limitado a [1/c, c] (c = 1,6 por padrão; ~5% dos sorteios de `reamostra` são
truncados). Essa faixa cabe dentro da variação natural dos dados (a de 0,99 a 2,22 entre os
percentis 1 e 99 do desenvolvimento), então a transformação produz geometrias que já ocorrem
nas duas classes: é "segura" no sentido de Shorten & Khoshgoftaar (2019, p. 7).

**Etapa 5.4c (D5.34).** Na 5.4b, as faixas pretas do preenchimento viraram um sinal (atalho das
bordas lisas, T30). Duas opções novas:
- `AspectAug.fill = "cobre"`: o estiramento não preenche nada. O eixo encolhido volta ao tamanho
  original e o que excede é recortado no centro: x × s com recorte lateral (s > 1) ou y × 1/s com
  recorte em cima e embaixo (s < 1). Perde até 1 − 1/c do conteúdo de um eixo;
- `BandAug`: com probabilidade p, faixas lisas de tom aleatório U(0, 1) nas bordas, numa das 6
  configurações (cima e baixo, laterais, ou um lado só), cada faixa com largura U(2%, f_max) da
  dimensão. Independentes da classe, elas tornam inútil a presença de regiões lisas nas bordas.
  É um *random erasing* restrito às bordas (Shorten & Khoshgoftaar 2019, p. 15: preencher com
  valores aleatórios foi o melhor; Zhong et al. 2020).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from tcc_diag.paths import INTERIM_DIR, PROCESSED_DIR, SPLITS_DIR
from tcc_diag.vision.preprocess import apply_contrast, read_png

CACHE_DIR: Path = PROCESSED_DIR / "xray_256"
KERMANY_INVENTORY: Path = INTERIM_DIR / "kermany_inventory.csv"
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class AugConfig:
    degrees: float = 10.0
    translate: float = 0.05
    scale: tuple[float, float] = (0.9, 1.1)
    brightness: float = 0.1
    contrast: float = 0.1


DEFAULT_AUG = AugConfig()
ASPECT_MODES: tuple[str, ...] = ("none", "aleatoria", "reamostra")
ASPECT_FILLS: tuple[str, ...] = ("preto", "cobre")
BAND_LAYOUTS: tuple[tuple[str, ...], ...] = (("top", "bottom"), ("left", "right"), ("top",),
                                             ("bottom",), ("left",), ("right",))


@dataclass(frozen=True)
class AspectAug:
    mode: str = "none"
    cap: float = 1.6
    fill: str = "preto"

    def __post_init__(self):
        if self.mode not in ASPECT_MODES:
            raise ValueError(f"modo de proporção desconhecido: {self.mode!r}; use {ASPECT_MODES}")
        if self.cap < 1:
            raise ValueError("cap deve ser ≥ 1")
        if self.fill not in ASPECT_FILLS:
            raise ValueError(f"preenchimento desconhecido: {self.fill!r}; use {ASPECT_FILLS}")


@dataclass(frozen=True)
class BandAug:
    p: float = 0.0
    max_frac: float = 0.2
    min_frac: float = 0.02

    def __post_init__(self):
        if not 0 <= self.p <= 1 or not 0 < self.min_frac <= self.max_frac < 0.5:
            raise ValueError("BandAug: 0 ≤ p ≤ 1 e 0 < min_frac ≤ max_frac < 0,5")


NO_ASPECT = AspectAug()
NO_BANDS = BandAug()


def stretch_aspect(x: torch.Tensor, s: float) -> torch.Tensor:
    """Multiplica a forma aparente (largura/altura do conteúdo) por `s`, preservando a área.

    x (..., H, W): o eixo x é redimensionado por √s e o y por 1/√s; depois, recorte central ou
    preenchimento com preto (0) devolve H×W. s > 1 alarga o tórax; s < 1 o estreita."""
    if s == 1.0:
        return x
    h, w = x.shape[-2:]
    r = math.sqrt(s)
    out = v2.functional.resize(x, [max(1, round(h / r)), max(1, round(w * r))], antialias=True)
    return v2.functional.center_crop(out, [h, w])


def stretch_aspect_cover(x: torch.Tensor, s: float) -> torch.Tensor:
    """Como `stretch_aspect`, sem preenchimento: só o eixo a alargar cresce (x × s se s > 1;
    y × 1/s se s < 1) e o excesso é recortado no centro. Nenhuma região lisa é criada."""
    if s == 1.0:
        return x
    h, w = x.shape[-2:]
    size = [h, max(w, round(w * s))] if s > 1 else [max(h, round(h / s)), w]
    out = v2.functional.resize(x, size, antialias=True)
    return v2.functional.center_crop(out, [h, w])


def flat_bands(x: torch.Tensor, aug: BandAug) -> torch.Tensor:
    """Com probabilidade `aug.p`, pinta faixas lisas de um tom aleatório nas bordas (uma das
    `BAND_LAYOUTS`, sorteada). Usa o gerador global do PyTorch (reprodutível por worker)."""
    if aug.p <= 0 or torch.rand(()).item() >= aug.p:
        return x
    h, w = x.shape[-2:]
    layout = BAND_LAYOUTS[int(torch.randint(len(BAND_LAYOUTS), ()).item())]
    level = torch.rand(()).item()
    out = x.clone()
    for side in layout:
        frac = aug.min_frac + (aug.max_frac - aug.min_frac) * torch.rand(()).item()
        n = max(1, round(frac * (h if side in ("top", "bottom") else w)))
        if side == "top":
            out[..., :n, :] = level
        elif side == "bottom":
            out[..., h - n:, :] = level
        elif side == "left":
            out[..., :, :n] = level
        else:
            out[..., :, w - n:] = level
    return out


class AspectSampler:
    """Sorteia o fator `s` de `stretch_aspect` para uma imagem de proporção original `a`.

    Usa o gerador global do PyTorch, que o DataLoader semeia em cada worker: o sorteio é
    reprodutível com a mesma semente."""

    def __init__(self, aug: AspectAug, aspects=None, labels=None):
        self.aug = aug
        self.log_cap = math.log(aug.cap)
        if aug.mode == "reamostra":
            a = np.asarray(aspects, dtype=np.float64)
            y = np.asarray(labels, dtype=int)
            self.pools = [torch.from_numpy(a[y == c]) for c in (0, 1)]
            if any(len(p) == 0 for p in self.pools):
                raise ValueError("`reamostra` precisa de imagens das duas classes")

    def target(self) -> float:
        """a′: classe sorteada com probabilidade 1/2, depois uma proporção dessa classe."""
        pool = self.pools[int(torch.randint(2, ()).item())]
        return float(pool[torch.randint(len(pool), ()).item()])

    def factor(self, a: float) -> float:
        if self.aug.mode == "none":
            return 1.0
        if self.aug.mode == "aleatoria":
            log_s = (2 * torch.rand(()).item() - 1) * self.log_cap
        else:
            log_s = math.log(a / self.target())
        return math.exp(min(self.log_cap, max(-self.log_cap, log_s)))


def train_transform(aug: AugConfig = DEFAULT_AUG) -> v2.Compose:
    return v2.Compose([
        v2.RandomAffine(degrees=aug.degrees, translate=(aug.translate, aug.translate),
                        scale=aug.scale, interpolation=v2.InterpolationMode.BILINEAR, fill=0),
        v2.ColorJitter(brightness=aug.brightness, contrast=aug.contrast),
        v2.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True),
    ])


def eval_transform() -> v2.Compose:
    return v2.Compose([v2.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True)])


def to_model_input(x: torch.Tensor) -> torch.Tensor:
    """(1, H, W) em [0, 1] → (3, H, W) normalizado com as estatísticas do ImageNet."""
    x = x.expand(3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Inverso de `to_model_input` (para visualização): devolve (3, H, W) em [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)


class XrayDataset(Dataset):
    """Lê o cache de 256 px. `paths`: caminhos relativos a CACHE_DIR; `labels`: 0/1.

    `aspects` (proporções originais) e `aspect_aug` só valem no treino (etapa 5.4b)."""

    def __init__(self, paths, labels, *, contrast: str = "raw", train: bool = False,
                 aug: AugConfig = DEFAULT_AUG, cache_dir: Path = CACHE_DIR, aspects=None,
                 aspect_aug: AspectAug = NO_ASPECT, band_aug: BandAug = NO_BANDS):
        self.paths = [str(p) for p in paths]
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.paths) != len(self.labels):
            raise ValueError("paths e labels com tamanhos diferentes")
        self.contrast, self.train, self.cache_dir = contrast, train, Path(cache_dir)
        self.transform = train_transform(aug) if train else eval_transform()
        self.aspects = None if aspects is None else np.asarray(aspects, dtype=np.float64)
        self.sampler = None
        if train and aspect_aug.mode != "none":
            if self.aspects is None or len(self.aspects) != len(self.labels):
                raise ValueError("augmentation de proporção requer `aspects` de cada imagem")
            self.sampler = AspectSampler(aspect_aug, self.aspects, self.labels)
        self.stretch = stretch_aspect_cover if aspect_aug.fill == "cobre" else stretch_aspect
        self.band_aug = band_aug if train else NO_BANDS

    def __len__(self) -> int:
        return len(self.paths)

    def load_gray(self, i: int) -> np.ndarray:
        return apply_contrast(read_png(self.cache_dir / self.paths[i]), self.contrast)

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.load_gray(i)).float().div_(255).unsqueeze(0)
        if self.sampler is not None:
            x = self.stretch(x, self.sampler.factor(float(self.aspects[i])))
        if self.band_aug.p > 0:
            x = flat_bands(x, self.band_aug)
        x = self.transform(x).clamp_(0, 1)
        return to_model_input(x), int(self.labels[i])


def class_weights(labels, n_classes: int = 2) -> torch.Tensor:
    """w_c = n / (K · n_c): cada classe contribui igualmente para a perda."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"classe sem exemplos: {counts}")
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


def seed_worker(worker_id: int) -> None:
    """Semeia NumPy/random de cada worker a partir da semente do PyTorch (reprodutibilidade)."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds: Dataset, *, batch_size: int = 32, shuffle: bool = False, seed: int = 42,
                num_workers: int = 0, pin_memory: bool | None = None) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      worker_init_fn=seed_worker, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
                      persistent_workers=num_workers > 0, drop_last=False)


# ------------------------------------------------------------------ tabelas das divisões


def kermany_table(splits_csv: Path = SPLITS_DIR / "kermany_splits.csv", *,
                  with_size: bool = False) -> pd.DataFrame:
    """Divisões do Kermany com o caminho no cache e o rótulo y (1 = pneumonia). Com
    `with_size`, acrescenta o tamanho original (width, height) e a proporção `aspect`."""
    d = pd.read_csv(splits_csv)
    d["cache_path"] = "kermany/" + d["relpath"].str.rsplit(".", n=1).str[0] + ".png"
    d["y"] = (d["label"] == "PNEUMONIA").astype(int)
    if with_size:
        inv = pd.read_csv(KERMANY_INVENTORY, usecols=["relpath", "width", "height"])
        d = d.merge(inv, on="relpath", how="left", validate="one_to_one")
        if d["width"].isna().any():
            raise RuntimeError("imagens sem tamanho no inventário")
        d["aspect"] = d["width"] / d["height"]
    return d


def rsna_table(splits_csv: Path = SPLITS_DIR / "rsna_splits.csv") -> pd.DataFrame:
    """Divisões do RSNA com o caminho no cache; `y` = rótulo principal (opacidade × normal) e
    `y_official` = alvo oficial da competição (opacidade × todo o resto)."""
    d = pd.read_csv(splits_csv)
    d["cache_path"] = "rsna/" + d["patientId"] + ".png"
    d["y"] = d["primary_label"]
    d["y_official"] = d["target"].astype(int)
    return d
