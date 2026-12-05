"""Fase 5C.2d: aumentação que imita outros aparelhos, aplicada ao vencedor da 5C.2c (Lj).

**Pergunta.** Treinar a sonda linear também com cópias alteradas das radiografias, como se
tivessem saído de outro aparelho (outra curva de resposta, outro contraste, outro foco, outro
ruído, outro enquadramento), melhora a AUC no hospital que ficou de fora?

**Adaptação ao vencedor.** Lj não é treinável de ponta a ponta: a TorchXRayVision fica congelada
e só a regressão logística aprende. A aumentação entra, então, pelos traços: cada imagem de
treino gera `N_COPIES` cópias alteradas, a rede congelada extrai os traços de cada cópia e a
regressão é ajustada com a imagem original mais as cópias (decidido no gate da 5C.2c). A
parada e a medida não são alteradas.

**Cuidado com a validação cruzada.** O C da regressão é escolhido por validação cruzada no
treino. Se as cópias de uma imagem caírem em folds diferentes, o fold de validação vê "a mesma
radiografia" que o treino e a AUC interna fica otimista, puxando C para menos regularização.
Por isso os folds agrupam a imagem com as suas cópias (`StratifiedGroupKFold`).

**Transformações** (Shorten & Khoshgoftaar 2019: injeção de ruído, p. 8; transformações de
cor, p. 9; filtros de nitidez e borramento, p. 11), na ordem: enquadramento (a caixa justa com
margem sorteada) → 224 px → gama → contraste → borramento ou nitidez → ruído. Cada
transformação fotométrica entra com probabilidade 1/2, de forma independente (como na
aumentação empilhada de Zhang et al. 2020). Cada cópia tem o seu gerador, semeado por
(semente, cópia, imagem): a mesma cópia sai igual em qualquer ordem de leitura e com qualquer
número de processos.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR
from tcc_diag.vision.data import CACHE_DIR, INPUT_SIZE, to_model_input
from tcc_diag.vision.preprocess import read_png

CANDIDATES_AUG: tuple[str, ...] = ("Lj", "La")  # sem aumentação nova < com aumentação
N_COPIES = 4
SEEDS: tuple[int, ...] = (42, 43, 44)
CRITERIA_FILE = METRICS_DIR / "5c2d_criterios.json"
SUMMARY_D = METRICS_DIR / "5c2d_aumentacao_resumo.json"
MARGINS_D = INTERIM_DIR / "5c2d_margens_validacao.csv"  # por imagem (inclui o VinDr): fora do git


@dataclass(frozen=True)
class DeviceAug:
    """Faixas das transformações (sorteio uniforme; gama em escala logarítmica)."""

    box_delta: tuple[float, float] = (-0.05, 0.10)  # por lado, fração da largura ou altura
    p: float = 0.5                                   # de cada transformação fotométrica
    gamma: tuple[float, float] = (0.7, 1.4)
    contrast: tuple[float, float] = (0.7, 1.3)
    blur_sigma: tuple[float, float] = (0.5, 1.5)     # px na grade de 224
    sharpen: tuple[float, float] = (0.5, 1.5)        # x + a·(x − borrada(x)), σ = 1 px
    noise_sigma: tuple[float, float] = (0.005, 0.03)  # na escala [0, 1]


AUG = DeviceAug()

CRITERIA = {
    "etapa": "5C.2d",
    "base": "critérios da 5C.2 congelados em 2026-12-04T17:06:49 (5c2_criterios.json: "
            "'aumentação que imita outros aparelhos (gama, contraste, ruído, nitidez ou "
            "borramento, enquadramento) aplicada ao vencedor, se ele for treinável; sem < com'); "
            "este documento torna a regra operacional antes de extrair qualquer traço aumentado",
    "vencedor_de_partida": "Lj (sonda linear com a caixa justa dos pulmões; D5C.8)",
    "adaptacao": "Lj só treina a regressão logística (rede congelada); decidido no gate da "
                 "5C.2c: a aumentação entra pelos traços de cópias alteradas das imagens de "
                 "treino. Parada e medida sem alteração",
    "transformacoes": {
        "enquadramento": "cada lado da caixa justa (Lj, margem de 10%) deslocado por uma fração "
                         f"sorteada em [{AUG.box_delta[0]}, {AUG.box_delta[1]}] da largura ou "
                         "altura dos pulmões (margem efetiva entre 5% e 20%), limitado à imagem; "
                         "imagem reprovada no controle: a mesma regra sobre a imagem inteira "
                         "(na prática, só encolhe até 5% de cada lado); sempre aplicado",
        "gama": f"x^γ, γ log-uniforme em [{AUG.gamma[0]}, {AUG.gamma[1]}], probabilidade {AUG.p}",
        "contraste": f"média + c·(x − média), c em [{AUG.contrast[0]}, {AUG.contrast[1]}], "
                     f"probabilidade {AUG.p}",
        "borramento_ou_nitidez": f"probabilidade {AUG.p}; metade das vezes borramento gaussiano "
                                 f"σ em [{AUG.blur_sigma[0]}, {AUG.blur_sigma[1]}] px, metade "
                                 f"nitidez x + a·(x − borrada(x)), a em [{AUG.sharpen[0]}, "
                                 f"{AUG.sharpen[1]}], σ = 1 px",
        "ruido": f"gaussiano, σ em [{AUG.noise_sigma[0]}, {AUG.noise_sigma[1]}] (escala [0, 1]), "
                 f"probabilidade {AUG.p}",
        "ordem": "enquadramento → 224 px → gama → contraste → borramento ou nitidez → ruído → "
                 "limite em [0, 1]",
    },
    "copias": f"{N_COPIES} cópias por imagem de treino, mais a original; sementes "
              f"{', '.join(map(str, SEEDS))} (cópias diferentes em cada semente); gerador "
              "próprio de cada cópia, semeado por (semente, cópia, imagem)",
    "regressao": "a mesma de L e Lj (padronização + regressão logística L2, 13 valores de C "
                 "entre 1e-4 e 1e2, AUC), com os 5 folds agrupando a imagem e as suas cópias "
                 "(StratifiedGroupKFold, semente 42), para a AUC interna não ver a mesma "
                 "radiografia nos dois lados do fold",
    "candidatos": "Lj = a sonda da 5C.2c, refeita (uma leitura); La = a mesma sonda com as "
                  "cópias aumentadas no treino (três leituras, uma por semente)",
    "ordem": "Lj < La",
    "escolha": "mesma regra da 5C.2b e da 5C.2c: média das duas AUCs fora do hospital de "
               "treino (em La, a média das 3 sementes em cada sentido); 1 EP do melhor por "
               "bootstrap estratificado, 2.000 reamostragens, semente 0",
    "descritivo": "AUC no hospital de origem, AUC de cada semente e AUC só nas imagens com "
                  "máscara plausível",
    "figura": "grade de cópias aumentadas do treino do Kermany (versionada), conferida antes de "
              "congelar; nenhuma do VinDr",
}


def jitter_box(box, rng: np.random.Generator, size: int = 256,
               aug: DeviceAug = AUG) -> tuple[int, int, int, int]:
    """Caixa (x0, y0, largura, altura) com cada lado deslocado por δ·dimensão (δ sorteado), sem
    sair da imagem e com pelo menos 8 px de lado."""
    x0, y0, w, h = (float(v) for v in box)
    dl, dt, dr, db = rng.uniform(*aug.box_delta, size=4)
    a = int(round(min(max(0.0, x0 - dl * w), size - 8)))
    b = int(round(min(max(0.0, y0 - dt * h), size - 8)))
    c = int(round(max(min(float(size), x0 + w + dr * w), a + 8)))
    d = int(round(max(min(float(size), y0 + h + db * h), b + 8)))
    return a, b, c - a, d - b


def photometric(x: torch.Tensor, rng: np.random.Generator, aug: DeviceAug = AUG) -> torch.Tensor:
    """(1, H, W) em [0, 1] → mesma forma, com gama, contraste, borramento ou nitidez e ruído."""
    if rng.random() < aug.p:
        g = float(np.exp(rng.uniform(np.log(aug.gamma[0]), np.log(aug.gamma[1]))))
        x = x.clamp(0, 1).pow(g)
    if rng.random() < aug.p:
        c = float(rng.uniform(*aug.contrast))
        x = x.mean() + c * (x - x.mean())
    if rng.random() < aug.p:
        if rng.random() < 0.5:
            s = float(rng.uniform(*aug.blur_sigma))
            x = TF.gaussian_blur(x, kernel_size=2 * int(np.ceil(3 * s)) + 1, sigma=s)
        else:
            a = float(rng.uniform(*aug.sharpen))
            x = x + a * (x - TF.gaussian_blur(x, kernel_size=7, sigma=1.0))
    if rng.random() < aug.p:
        s = float(rng.uniform(*aug.noise_sigma))
        g = torch.Generator().manual_seed(int(rng.integers(2**31 - 1)))
        x = x + s * torch.randn(x.shape, generator=g)
    return x.clamp(0, 1)


class AugCropDataset(Dataset):
    """`n_copies` cópias aumentadas de cada imagem (item j → imagem j % n, cópia j // n)."""

    def __init__(self, paths, labels, boxes, *, seed: int, n_copies: int = N_COPIES,
                 aug: DeviceAug = AUG, cache_dir: Path = CACHE_DIR):
        self.paths = [str(p) for p in paths]
        self.labels = np.asarray(labels, dtype=np.int64)
        self.boxes = np.asarray(boxes, dtype=int)
        if not len(self.paths) == len(self.labels) == len(self.boxes):
            raise ValueError("paths, labels e boxes com tamanhos diferentes")
        self.seed, self.n_copies, self.aug = int(seed), int(n_copies), aug
        self.cache_dir = Path(cache_dir)
        self.resize = v2.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True)

    def __len__(self) -> int:
        return len(self.paths) * self.n_copies

    def image_index(self) -> np.ndarray:
        """Índice da imagem de origem de cada item (para agrupar os folds)."""
        return np.tile(np.arange(len(self.paths)), self.n_copies)

    def raw(self, j: int) -> torch.Tensor:
        """Cópia j em [0, 1], (1, 224, 224), antes da normalização da rede."""
        n = len(self.paths)
        i, k = j % n, j // n
        rng = np.random.default_rng([self.seed, k, i])
        img = read_png(self.cache_dir / self.paths[i])
        x0, y0, w, h = jitter_box(self.boxes[i], rng, size=img.shape[0], aug=self.aug)
        x = torch.from_numpy(np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])).float().div_(255)
        x = self.resize(x[None]).clamp_(0, 1)
        return photometric(x, rng, self.aug)

    def __getitem__(self, j: int):
        return to_model_input(self.raw(j)), int(self.labels[j % len(self.paths)])


def criteria_dict() -> dict:
    """Critérios com as faixas numéricas (para conferir que o código não mudou)."""
    d = CRITERIA | {"faixas": asdict(AUG), "n_copias": N_COPIES, "sementes": list(SEEDS)}
    return json.loads(json.dumps(d, ensure_ascii=False))  # tuplas → listas, como no arquivo
