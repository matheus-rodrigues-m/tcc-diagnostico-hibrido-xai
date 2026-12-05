"""Fase 5C.3: leitura única do teste final pré-registrado na 5C.1c (`final_test`).

**Ordem congelada** (`5c1c_criterios_teste_final.json`, campo "ordem"): segmentação dos
conjuntos de teste (sem rótulos) → traços → margens dos dois modelos gravadas com SHA-256 → só
então os rótulos entram; uma leitura, sem repetição.

Por isso a leitura tem duas fases:
1. **margens** (GPU, sem rótulos): os três conjuntos são montados só com identificador e
   caminho do cache (`test_sets`); a segmentação, os traços, as margens dos dois modelos Lj e o
   Grad-CAM nativo (7 × 7) de **todas** as imagens do teste do VinDr são gravados, e o SHA-256
   de cada arquivo vai para o manifesto antes de qualquer rótulo ser lido;
2. **ler** (CPU): confere os SHA-256 (modelos, comparadores e as próprias margens), junta os
   rótulos e calcula as cinco leituras com as regras congeladas.

**Grad-CAM da sonda linear.** A camada-alvo é a saída da última camada densa da TorchXRayVision
(1.024 × 7 × 7), a mesma da DenseNet-121 da 5.5 (Selvaraju et al. 2017); a cabeça é a sonda
(padronização + regressão logística), de modo que o mapa explica a margem do próprio modelo.
Como a rede vê só o recorte dos pulmões, o mapa é devolvido à imagem inteira (`to_full_frame`):
fora do recorte a massa é zero. Assim as medidas (pointing game, energia na caixa, pico no terço
inferior) ficam na mesma grade das caixas do VinDr usada na 5.9d e na 5.9e.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR, PROCESSED_DIR
from tcc_diag.stats import delong_test
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import pooled_probe as PP
from tcc_diag.vision import vindr as VD
from tcc_diag.vision.ablation import auc_rows

SETS: tuple[str, ...] = ("v_teste", "k_metade_b", "rsna_criancas")
MODELS: tuple[str, ...] = (PP.K_ONLY, PP.FINAL)
RSNA_INVENTORY = INTERIM_DIR / "rsna_inventory.csv"
STATS_TEST = INTERIM_DIR / "5c3_pulmoes_teste.csv"      # por imagem: fora do git
MARGINS_TEST = INTERIM_DIR / "5c3_margens_teste.csv"     # por imagem: fora do git
CAMS_TEST = PROCESSED_DIR / "vindr_pcxr" / "5c3_gradcam_lj.npz"  # VinDr: fora do git
MANIFEST = METRICS_DIR / "5c3_manifesto.json"
SUMMARY = METRICS_DIR / "5c3_teste_final_resumo.json"
EXPECTED = {"v_teste": 1397, "k_metade_b": 312, "rsna_criancas": 1276}
PUBLISHED = {"coorte_54c_vindr": 0.698, "coorte_54c_metade_b": 0.988,
             "kermany_vindr_sem_dup": 0.846, "kermany_vindr_todas": 0.855}
PUBLISHED_TOL = 0.0015


# ------------------------------------------------------------------ conjuntos sem rótulos


def test_sets() -> dict[str, pd.DataFrame]:
    """(id, cache_path) dos três conjuntos de teste. Nenhuma coluna de rótulo sai daqui:
    a fase de margens não vê rótulos (a idade do RSNA só define a população)."""
    T = VD.table()
    K = A.ab_table()
    B = K[K["ab_part"] == "B"]
    inv = pd.read_csv(RSNA_INVENTORY, usecols=["patientId", "age"])
    ch = inv[inv["age"] < 18]
    return {
        "v_teste": pd.DataFrame({"id": T["image_id"].to_numpy(),
                                 "cache_path": T["cache_percentil"].to_numpy()}),
        "k_metade_b": pd.DataFrame({"id": B["relpath"].to_numpy(),
                                    "cache_path": B["cache_path"].to_numpy()}),
        "rsna_criancas": pd.DataFrame({"id": ch["patientId"].to_numpy(),
                                       "cache_path": ("rsna/" + ch["patientId"] + ".png")
                                       .to_numpy()}),
    }


# ------------------------------------------------------------------ Grad-CAM da sonda


def _head_tensors(arrays: dict[str, np.ndarray], dev) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(np.asarray(v, np.float32), device=dev) for k, v in arrays.items()}


def lj_gradcam(base: torch.nn.Module, heads: dict[str, dict[str, np.ndarray]],
               x: torch.Tensor, *, batch: int = 16) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{modelo: (mapas nativos (n, 7, 7), margens (n,))} para cada sonda em `heads`.

    A rede é a mesma (congelada) para as sondas; só a cabeça muda. A margem calculada aqui é a
    de `pooled_probe.margin` sobre `cxr_pretrained._pool` (conferido nos testes)."""
    base.eval()
    dev = next(base.parameters()).device
    H = {n: _head_tensors(a, dev) for n, a in heads.items()}
    out: dict[str, tuple[list, list]] = {n: ([], []) for n in heads}
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(dev, torch.float32)
        with torch.no_grad():
            A0 = base.features(CP.to_xrv_range(xb))
        for n, h in H.items():
            with torch.enable_grad():
                Aa = A0.detach().requires_grad_(True)
                f = F.adaptive_avg_pool2d(F.relu(Aa), 1).flatten(1)
                m = ((f - h["media"]) / h["escala"]) @ h["coef"] + h["intercepto"][0]
                (g,) = torch.autograd.grad(m.sum(), Aa)
            alpha = g.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((alpha * Aa.detach()).sum(dim=1))
            out[n][0].append(cam.cpu().numpy())
            out[n][1].append(m.detach().cpu().numpy())
    return {n: (np.concatenate(c), np.concatenate(m)) for n, (c, m) in out.items()}


def to_full_frame(cams: np.ndarray, boxes: np.ndarray, *, size: int = 256,
                  out: int = G.INPUT) -> np.ndarray:
    """Mapas nativos do recorte → grade out × out da imagem inteira (a mesma das caixas do
    VinDr). `boxes`: (x0, y0, largura, altura) no cache de `size` px; fora do recorte, zero."""
    res = np.zeros((len(cams), out, out), np.float64)
    for i, (c, (x0, y0, w, h)) in enumerate(zip(cams, np.asarray(boxes, int), strict=True)):
        canvas = np.zeros((size, size), np.float32)
        canvas[y0:y0 + h, x0:x0 + w] = cv2.resize(np.asarray(c, np.float32), (int(w), int(h)),
                                                  interpolation=cv2.INTER_LINEAR)
        res[i] = cv2.resize(canvas, (out, out), interpolation=cv2.INTER_AREA)
    return np.clip(res, 0, None)


def localization(mass: np.ndarray, masks: np.ndarray) -> dict:
    """Medidas da 5.9d/5.9e sobre mapas já na grade das caixas (cada mapa soma 1)."""
    from tcc_diag.vision import external as X

    pk = mass.reshape(len(mass), -1).argmax(1)
    row = pk // mass.shape[-1]
    return {"pointing_game": float(X.pointing_game(mass, masks).mean()),
            "energia_na_caixa": float(X.box_energy(mass, masks).mean()),
            "iou": float(X.box_iou(mass, masks).mean()),
            "pico_no_terco_inferior": float(np.mean(row >= 2 * mass.shape[-1] / 3)),
            "n": int(len(mass))}


# ------------------------------------------------------------------ estatística


def boot_aucs(y: np.ndarray, m: np.ndarray, boots) -> np.ndarray:
    """AUC em cada reamostra: matriz (n_boot, n) de índices ou lista (bootstrap por grupo)."""
    y, m = np.asarray(y).astype(int), np.asarray(m, float)
    if isinstance(boots, np.ndarray):
        return auc_rows(y[boots], m[boots])
    return np.array([roc_auc_score(y[b], m[b]) for b in boots])


def auc_ci(y, m, boots) -> dict:
    b = boot_aucs(y, m, boots)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"auc": float(roc_auc_score(np.asarray(y).astype(int), m)),
            "ic95": [float(lo), float(hi)]}


def paired(y, m1, m2, boots) -> dict:
    """DeLong pareado (m1 − m2) e IC 95% da diferença pelas mesmas reamostras."""
    d = delong_test(y, m1, m2)
    diff = boot_aucs(y, m1, boots) - boot_aucs(y, m2, boots)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"auc_1": float(d["auc1"]), "auc_2": float(d["auc2"]), "diferenca": float(d["diff"]),
            "p_delong": float(d["p"]), "ic95_diferenca_bootstrap": [float(lo), float(hi)]}


def points(y, m, thresholds: dict[str, float]) -> dict:
    """Ponto de operação em cada limiar nomeado (alerta = margem ≥ limiar)."""
    return {k: {"limiar": float(t), **PP.operating_point(y, m, t)} for k, t in thresholds.items()}


def calibration(y, m) -> dict:
    """Brier e ECE (10 faixas) da probabilidade da sonda, σ(margem), sem temperatura."""
    from tcc_diag.vision import evaluation as V

    y = np.asarray(y).astype(int)
    p = 1.0 / (1.0 + np.exp(-np.asarray(m, np.float64)))
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(V.ece(y, p))}


def best_specificity(y, m, sens: float) -> float:
    """Maior especificidade com sensibilidade ≥ `sens`, com o limiar escolhido no próprio
    conjunto (oráculo: mede o teto do limiar, nunca é um resultado; 5C.4)."""
    f, t, _ = roc_curve(np.asarray(y).astype(int), np.asarray(m, float))
    return float(1 - f[np.argmax(t >= sens)])


def h1(test: dict) -> bool:
    """H1 congelada: diferença positiva e DeLong pareado p < 0,05."""
    return bool(test["diferenca"] > 0 and test["p_delong"] < 0.05)
