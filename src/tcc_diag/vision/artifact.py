"""Artefatos dos módulos de raio-X da ferramenta (etapa 6.2).

Cada módulo (pediátrico e adulto) é um **conjunto de 3 redes** (sementes 42–44) mais um ponto de
operação congelado antes da leitura do teste:

    margem = média, sobre as sementes, de (logit_pneumonia − logit_normal)
    p      = σ(margem / T)                      (temperature scaling, Guo et al. 2017)
    alerta = margem ≥ limiar                    (limiar 0 ⇔ p ≥ 0,5)

O artefato fica em `models/xray/<módulo>/`:
- `efficientnet_b0_s<semente>.pt` — só o `state_dict` (lido com `torch.load(weights_only=True)`:
  não executa código do arquivo); fora do git, regenerável por `scripts/export_xray_modules.py`;
- `manifest.json` — SHA-256 dos pesos e dos checkpoints de origem, pré-processamento, ponto de
  operação, uso pretendido, avisos, desempenho esperado e versões (Sculley et al. 2015, p. 8:
  reprodutibilidade);
- `golden_predictions.csv` — predições de referência numa amostra fixa do teste do próprio módulo;
- `model_card.md` — gerado a partir do manifesto (`model_card.render`), para que texto e números
  não se desencontrem.

`XrayModule.load` confere o SHA-256 de cada arquivo antes de carregar e recusa pesos diferentes dos
registrados. A inferência canônica é em float32 (D6.4): não depende do lote, e CPU e GPU
diferem em até 0,03 de margem (probabilidade ≤ 0,002), contra até 0,43 do float16 (7.1).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tcc_diag.paths import XRAY_MODELS_DIR
from tcc_diag.vision import prepare as PR
from tcc_diag.vision.models import build_model

MODULES: tuple[str, ...] = ("pediatrico", "adulto")
MANIFEST = "manifest.json"
GOLDEN = "golden_predictions.csv"
CARD = "model_card.md"


class ArtifactError(RuntimeError):
    """Artefato ausente, adulterado ou incompatível com o manifesto."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_name(arch: str, seed: int) -> str:
    return f"{arch}_s{seed}.pt"


def module_dir(name: str, root: Path = XRAY_MODELS_DIR) -> Path:
    if name not in MODULES:
        raise ValueError(f"módulo desconhecido: {name!r} (use {MODULES})")
    return root / name


def read_manifest(directory: Path) -> dict:
    p = Path(directory) / MANIFEST
    if not p.is_file():
        raise ArtifactError(f"manifesto ausente: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ regra de decisão


def sigmoid(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -z))


@dataclass(frozen=True)
class XrayPrediction:
    """Saída de um módulo para uma imagem."""

    module: str
    margin: float                 # média das margens das sementes
    margins: tuple[float, ...]    # uma por semente (dispersão = concordância do conjunto)
    proba: float                  # σ(margem / T)
    positive: bool                # margem ≥ limiar

    @property
    def seed_spread(self) -> float:
        return float(max(self.margins) - min(self.margins))


# ------------------------------------------------------------------ módulo carregado


class XrayModule:
    """Conjunto de redes + ponto de operação de um módulo, carregado de `models/xray/<nome>/`."""

    def __init__(self, manifest: dict, models: Sequence[nn.Module], device: torch.device):
        self.manifest = manifest
        self.models = list(models)
        self.device = device
        op = manifest["ponto_operacao"]
        self.name: str = manifest["modulo"]
        self.arch: str = manifest["arquitetura"]["arch"]
        self.contrast: str = manifest["entrada"]["contraste"]
        self.T: float = float(op["T"])
        self.threshold: float = float(op["limiar_margem"])

    @classmethod
    def load(cls, name_or_dir: str | Path, device: torch.device | str = "cpu",
             root: Path = XRAY_MODELS_DIR) -> XrayModule:
        d = Path(name_or_dir) if isinstance(name_or_dir, Path) else module_dir(name_or_dir, root)
        man = read_manifest(d)
        device = torch.device(device)
        arch, dropout = man["arquitetura"]["arch"], man["arquitetura"]["dropout"]
        models = []
        for w in man["pesos"]:
            p = d / w["arquivo"]
            if not p.is_file():
                raise ArtifactError(f"pesos ausentes: {p} (execute scripts/export_xray_modules.py)")
            if sha256_file(p) != w["sha256"]:
                raise ArtifactError(f"SHA-256 de {p.name} diferente do manifesto")
            sd = torch.load(p, map_location="cpu", weights_only=True)
            m = build_model(arch, pretrained=False, dropout=dropout)
            m.load_state_dict(sd)  # strict: chaves faltando ou sobrando → erro
            models.append(m.to(device).eval())
        if not models:
            raise ArtifactError("manifesto sem pesos")
        return cls(man, models, device)

    @torch.inference_mode()
    def seed_margins(self, x: torch.Tensor, batch: int = 32, amp: bool = False) -> np.ndarray:
        """Margens (n × sementes) para tensores (n, 3, 224, 224) já preparados.

        Padrão: float32 (canônico, D6.4; CPU × GPU ≤ 0,03 de margem). `amp=True` repete a
        precisão mista float16 da avaliação da Fase 5 (só na GPU); serve para a paridade com as
        predições do experimento."""
        if x.ndim == 3:
            x = x.unsqueeze(0)
        use_amp = amp and self.device.type == "cuda"
        cols = []
        for m in self.models:
            out = []
            for i in range(0, len(x), batch):
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
                    lg = m(x[i:i + batch].to(self.device, torch.float32)).float().cpu().numpy()
                out.append(lg[:, 1] - lg[:, 0])
            cols.append(np.concatenate(out))
        return np.stack(cols, axis=1).astype(np.float64)

    def decide(self, seed_margins: np.ndarray) -> list[XrayPrediction]:
        sm = np.atleast_2d(np.asarray(seed_margins, np.float64))
        mean = sm.mean(axis=1)
        p = sigmoid(mean / self.T)
        return [XrayPrediction(self.name, float(mi), tuple(float(v) for v in row), float(pi),
                               bool(mi >= self.threshold))
                for mi, row, pi in zip(mean, sm, p, strict=True)]

    def predict_tensor(self, x: torch.Tensor) -> list[XrayPrediction]:
        return self.decide(self.seed_margins(x))

    def predict_small(self, small: np.ndarray) -> XrayPrediction:
        """Imagem de 256 px (como no cache do treino) → predição."""
        return self.predict_tensor(PR.to_tensor(small, self.contrast))[0]

    def predict_file(self, source: bytes | Path | str
                     ) -> tuple[XrayPrediction, np.ndarray, PR.ImageInfo]:
        """Arquivo JPEG/PNG/DICOM → (predição, imagem de 256 px, metadados) pelo caminho único
        da 6.1."""
        x, small, info = PR.prepare(source, self.contrast)
        return self.predict_tensor(x)[0], small, info


# ------------------------------------------------------------------ faixa das normais do treino


SIDES = ("top", "bottom", "left", "right")


def border_fractions(small: np.ndarray) -> dict[str, float]:
    """Fração da imagem de 256 px ocupada por linhas/colunas lisas contíguas a cada borda
    (`evaluation.flat_border_runs`, o diagnóstico do atalho das bordas, T30)."""
    from tcc_diag.vision.evaluation import flat_border_runs

    h, w = small.shape[:2]
    r = flat_border_runs(small)
    return {"top": r["top"] / h, "bottom": r["bottom"] / h, "left": r["left"] / w,
            "right": r["right"] / w}


def out_of_range(aspect: float, small: np.ndarray, ranges: dict) -> dict:
    """Regra D5.38/D7.2: proporção fora de [p1, p99] das normais do treino do módulo, ou faixa
    lisa em algum lado maior que o p99 desse lado. Devolve {"proporcao": None | "alta" |
    "baixa", "bordas": [lados]}."""
    lo, hi = ranges["proporcao"]
    b = border_fractions(small)
    side = "alta" if aspect > hi + 1e-9 else "baixa" if aspect < lo - 1e-9 else None
    return {"proporcao": side,
            "bordas": [s for s in SIDES if b[s] > ranges["bordas_max"][s] + 1e-9]}


# ------------------------------------------------------------------ exportação


def strip_checkpoint(ckpt_path: Path) -> dict[str, torch.Tensor]:
    """`state_dict` de um `best.pt` de treino, sem otimizador, histórico nem configuração."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    return {k: v.detach().cpu().contiguous() for k, v in ck["model"].items()}


def save_weights(state_dict: dict[str, torch.Tensor], path: Path) -> str:
    """Grava o `state_dict` (bytes determinísticos) e devolve o SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, path)
    return sha256_file(path)


def same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
