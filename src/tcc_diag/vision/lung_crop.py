"""Fase 5C.2c: recorte do campo pulmonar antes da rede (opção 2 da D5.75).

**Por quê.** No VinDr-PCXR o Grad-CAM do módulo pediátrico apontou o abdome, não as lesões
(5.9d, D5.74), e os atalhos do Kermany estavam nas bordas e na proporção da imagem (T29, T30).
Modelos de radiografia aprendem a reconhecer o hospital por detalhes fora dos pulmões (Zech et
al. 2018; DeGrave, Janizek & Lee 2021). Recortar o campo pulmonar tira da entrada parte desse
conteúdo. É uma hipótese, e por isso entra pela mesma régua da 5C.2b: deixando um hospital de
fora, com a regra de 1 EP a favor do mais simples (sem recorte).

**Segmentação.** PSPNet da TorchXRayVision (Zhao et al. 2017), treinada com as anotações de 14
estruturas anatômicas do ChestX-Det (Lian et al. 2021), derivado do NIH ChestX-ray14. O NIH já
está no pré-treino da rede usada em L; nenhuma imagem do Kermany nem do VinDr-PCXR entra aqui. A
máscara de cada pulmão é `logit > 0` (sigmoide > 0,5) nos canais "Left Lung" e "Right Lung",
calculada na grade de 512 px da rede, a partir do cache de 256 px do projeto.

**Regras operacionais congeladas antes de qualquer segmentação (`CRITERIA`)**:
- cada pulmão é o maior componente conexo da sua máscara;
- "dois pulmões": cada um com área ≥ 2% da imagem e o pulmão direito do paciente à esquerda do
  esquerdo na imagem (convenção radiológica, paciente de frente);
- área dos dois pulmões somada entre 10% e 70% da imagem;
- o recorte só entra na comparação se ≥ 95% das imagens de treino de **cada** hospital passarem;
- recorte = caixa dos dois pulmões + 10% de margem de cada lado, ampliada para um quadrado
  centrado nela (lado = maior dimensão; nunca maior que a imagem) e deslocada para caber na
  imagem; imagem reprovada no controle entra inteira. O quadrado evita distorcer a proporção,
  que já se mostrou um atalho (T29).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision.data import CACHE_DIR, INPUT_SIZE, to_model_input
from tcc_diag.vision.preprocess import read_png

SEG_FILE = "pspnet_chestxray_best_model_4.pth"
SEG_SHA256 = "019b167eac6b729fc1bb92bbbc185fc1730aaa65819f4e3fe718186cadc044fc"
# SHA-256 do primeiro download (2026-12-05, 272.988.989 bytes); a biblioteca não publica hash.
SEG_SIZE = 512
LUNGS = ("Right Lung", "Left Lung")  # direito do paciente = lado esquerdo da imagem
MIN_LUNG = 0.02
AREA_RANGE = (0.10, 0.70)
MIN_PASS = 0.95
MARGIN = 0.10
CANDIDATES_CROP: tuple[str, ...] = ("L", "Lc", "Lj")  # sem recorte < quadrado < caixa justa

CRITERIA_FILE = METRICS_DIR / "5c2c_criterios.json"
ADDENDUM_FILE = METRICS_DIR / "5c2c_criterios_adendo.json"
QC_FILE = METRICS_DIR / "5c2c_controle.json"
SUMMARY_C = METRICS_DIR / "5c2c_recorte_resumo.json"
STATS_FILE = INTERIM_DIR / "5c2c_pulmoes.csv"      # por imagem (inclui o VinDr): fora do git
MARGINS_C = INTERIM_DIR / "5c2c_margens_validacao.csv"

CRITERIA = {
    "etapa": "5C.2c",
    "base": "critérios da 5C.2 congelados em 2026-12-04T17:06:49 (5c2_criterios.json); "
            "este documento só torna operacionais as regras do recorte, antes de segmentar "
            "qualquer imagem",
    "vencedor_de_partida": "L (sonda linear nos traços da TorchXRayVision; D5C.6)",
    "segmentacao": f"PSPNet ChestX-Det da TorchXRayVision ({SEG_FILE}, SHA-256 {SEG_SHA256}); "
                   "entrada = cache de 256 px na escala [−1024, 1024], ampliada para 512 px "
                   "(bilinear); máscara = logit > 0 nos canais 'Left Lung' e 'Right Lung'",
    "plausivel": {
        "pulmao": "maior componente conexo da máscara de cada pulmão",
        "dois_pulmoes": f"cada pulmão com área ≥ {MIN_LUNG:.0%} da imagem e o centro do pulmão "
                        "direito à esquerda do centro do esquerdo na imagem",
        "area": f"soma das áreas dos dois pulmões entre {AREA_RANGE[0]:.0%} e "
                f"{AREA_RANGE[1]:.0%} da imagem",
    },
    "condicao_de_entrada": f"≥ {MIN_PASS:.0%} das imagens plausíveis no treino do Kermany "
                           "(4.719) e no treino do VinDr (5.187); nas validações o resultado "
                           "é só descritivo; se um hospital reprovar, Lc não é avaliado e L "
                           "continua vencedor",
    "recorte": f"caixa dos dois pulmões + {MARGIN:.0%} de margem de cada lado, ampliada para um "
               "quadrado centrado (lado = maior dimensão, limitado à imagem) e deslocada para "
               "caber; recortada do cache de 256 px e reduzida para 224 px (antialias); "
               "imagem reprovada entra inteira",
    "candidatos": "L = sonda linear da 5C.2b (refeita, sem recorte); Lc = mesma sonda com os "
                  "traços das imagens recortadas no treino, na parada e na medida",
    "ordem": "L < Lc",
    "escolha": "mesma regra da 5C.2b (média das duas AUCs fora do hospital de treino; 1 EP do "
               "melhor por bootstrap estratificado, 2.000 reamostragens, semente 0)",
    "figuras": "grade de exemplos do treino do Kermany versionada; a do VinDr fica fora do git",
}

# Adendo congelado depois do controle de qualidade e **antes** de qualquer AUC com recorte:
# as grades do treino mostraram que o quadrado cobre quase a imagem inteira.
ADDENDUM = {
    "etapa": "5C.2c (adendo)",
    "motivo": "no controle de qualidade (treinos), o lado mediano do quadrado foi 251 de 256 px "
              "no Kermany e 238 px no VinDr: como o cache já é quadrado e os dois pulmões são "
              "mais largos que altos, o quadrado quase não recorta e, no VinDr, mantém boa parte "
              "do abdome. O recorte pré-registrado testa pouco a hipótese. Nenhuma AUC com "
              "recorte foi calculada antes deste adendo",
    "novo_candidato": f"Lj = sonda linear com a caixa justa dos dois pulmões + {MARGIN:.0%} de "
                      "margem de cada lado (limitada à imagem), sem forçar o quadrado, reduzida "
                      "para 224 × 224 px (antialias); imagem reprovada entra inteira",
    "ordem": "L < Lc < Lj (do que menos muda a entrada para o que mais muda)",
    "escolha": "a mesma regra de 1 EP, agora com três candidatos; L e Lc continuam como "
               "pré-registrados",
    "ressalva": "a caixa justa estica a imagem de forma diferente em cada radiografia; a "
                "proporção da imagem já foi um atalho no Kermany (T29), por isso Lj é o último "
                "na ordem de preferência",
}


def load_segmenter(*, check_sha: bool = True, cache_dir: Path = CP.CACHE_DIR) -> torch.nn.Module:
    import torchxrayvision as xrv

    p = Path(cache_dir) / SEG_FILE
    if p.exists() and check_sha and CP.sha256(p) != SEG_SHA256:
        raise RuntimeError(f"SHA-256 do PSPNet não confere: {p}")
    model = xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(cache_dir))
    if check_sha and CP.sha256(p) != SEG_SHA256:
        raise RuntimeError(f"SHA-256 do PSPNet não confere: {p}")
    return model.eval()


def lung_channels(targets) -> list[int]:
    return [list(targets).index(n) for n in LUNGS]


def _largest(mask: np.ndarray) -> tuple[float, tuple[float, float, float, float], float]:
    """(área relativa, caixa (x0, y0, x1, y1) relativa, centro x relativo) do maior componente;
    máscara vazia → (0, caixa nula, nan)."""
    h, w = mask.shape
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0.0, (np.nan,) * 4, np.nan
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = st[k]
    return (area / (h * w), (x / w, y / h, (x + bw) / w, (y + bh) / h), cen[k][0] / w)


def lung_stats(logits: np.ndarray) -> dict:
    """`logits`: (2, H, W) dos canais (pulmão direito, pulmão esquerdo)."""
    out = {}
    for name, lg in zip(("dir", "esq"), logits, strict=True):
        a, box, cx = _largest(lg > 0)
        out |= {f"area_{name}": a, f"cx_{name}": cx,
                **{f"{k}_{name}": v for k, v in zip(("x0", "y0", "x1", "y1"), box, strict=True)}}
    return out


def plausible(s: pd.DataFrame | dict) -> np.ndarray | bool:
    """Regras congeladas (`CRITERIA['plausivel']`)."""
    a_d, a_e = np.asarray(s["area_dir"]), np.asarray(s["area_esq"])
    tot = a_d + a_e
    sides = np.asarray(s["cx_dir"]) < np.asarray(s["cx_esq"])
    ok = ((a_d >= MIN_LUNG) & (a_e >= MIN_LUNG) & sides
          & (tot >= AREA_RANGE[0]) & (tot <= AREA_RANGE[1]))
    return ok if ok.ndim else bool(ok)


def crop_box(s: dict, size: int = 256, margin: float = MARGIN) -> tuple[int, int, int]:
    """(x0, y0, lado) em pixels do quadrado de recorte (regra de `CRITERIA['recorte']`)."""
    x0 = min(s["x0_dir"], s["x0_esq"])
    y0 = min(s["y0_dir"], s["y0_esq"])
    x1 = max(s["x1_dir"], s["x1_esq"])
    y1 = max(s["y1_dir"], s["y1_esq"])
    w, h = x1 - x0, y1 - y0
    side = min(1.0, max(w, h) * (1 + 2 * margin))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - side / 2, 0.0), 1.0 - side)
    top = min(max(cy - side / 2, 0.0), 1.0 - side)
    sp = max(1, min(size, round(side * size)))
    xp = min(max(0, round(left * size)), size - sp)
    yp = min(max(0, round(top * size)), size - sp)
    return int(xp), int(yp), int(sp)


def tight_box(s: dict, size: int = 256, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """(x0, y0, largura, altura) em pixels da caixa justa dos dois pulmões com margem
    (regra do adendo, candidato Lj)."""
    x0 = min(s["x0_dir"], s["x0_esq"])
    y0 = min(s["y0_dir"], s["y0_esq"])
    x1 = max(s["x1_dir"], s["x1_esq"])
    y1 = max(s["y1_dir"], s["y1_esq"])
    mw, mh = (x1 - x0) * margin, (y1 - y0) * margin
    a, b = max(0, round((x0 - mw) * size)), max(0, round((y0 - mh) * size))
    c, d = min(size, round((x1 + mw) * size)), min(size, round((y1 + mh) * size))
    return int(a), int(b), int(max(1, c - a)), int(max(1, d - b))


def boxes_for(stats: pd.DataFrame, size: int = 256, mode: str = "quadrado") -> np.ndarray:
    """(n, 4) com (x0, y0, largura, altura); `mode` = "quadrado" (Lc) ou "justo" (Lj); imagem
    reprovada → a imagem inteira (0, 0, size, size)."""
    if mode not in ("quadrado", "justo"):
        raise ValueError(f"modo de recorte desconhecido: {mode}")
    ok = plausible(stats)
    out = np.tile([0, 0, size, size], (len(stats), 1))
    for i, (_, r) in enumerate(stats.iterrows()):
        if ok[i]:
            if mode == "quadrado":
                x0, y0, sd = crop_box(r.to_dict(), size)
                out[i] = (x0, y0, sd, sd)
            else:
                out[i] = tight_box(r.to_dict(), size)
    return out


class _SegInput(Dataset):
    def __init__(self, paths, cache_dir: Path = CACHE_DIR):
        self.paths, self.cache_dir = [str(p) for p in paths], Path(cache_dir)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        v = torch.from_numpy(read_png(self.cache_dir / self.paths[i])).float().div_(255)
        return ((2 * v - 1) * CP.XRV_SCALE)[None]


@torch.inference_mode()
def segment(paths, dev: torch.device, *, batch: int = 8, num_workers: int = 4,
            model: torch.nn.Module | None = None) -> pd.DataFrame:
    """Estatísticas dos dois pulmões de cada imagem do cache (uma linha por caminho)."""
    model = (model or load_segmenter()).to(dev).eval()
    ch = lung_channels(model.targets)
    loader = DataLoader(_SegInput(paths), batch_size=batch, num_workers=num_workers)
    rows = []
    for x in loader:
        x = F.interpolate(x.to(dev), size=(SEG_SIZE, SEG_SIZE), mode="bilinear",
                          align_corners=False)
        y = model(x)[:, ch].float().cpu().numpy()
        rows.extend(lung_stats(lg) for lg in y)
    out = pd.DataFrame(rows)
    out.insert(0, "cache_path", [str(p) for p in paths])
    out["plausivel"] = plausible(out)
    return out


class CropDataset(Dataset):
    """Cache de 256 px recortado pela caixa (x0, y0, largura, altura) e reduzido para 224 × 224
    px; mesma saída de `data.XrayDataset` (contraste bruto, sem aumentação) quando a caixa é a
    imagem inteira."""

    def __init__(self, paths, labels, boxes, cache_dir: Path = CACHE_DIR):
        self.paths = [str(p) for p in paths]
        self.labels = np.asarray(labels, dtype=np.int64)
        self.boxes = np.asarray(boxes, dtype=int)
        if not len(self.paths) == len(self.labels) == len(self.boxes):
            raise ValueError("paths, labels e boxes com tamanhos diferentes")
        self.cache_dir = Path(cache_dir)
        self.resize = v2.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = read_png(self.cache_dir / self.paths[i])
        x0, y0, w, h = self.boxes[i]
        x = torch.from_numpy(np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])).float().div_(255)
        x = self.resize(x[None]).clamp_(0, 1)
        return to_model_input(x), int(self.labels[i])
