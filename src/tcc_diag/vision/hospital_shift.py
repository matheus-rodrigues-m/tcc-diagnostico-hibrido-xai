"""Fase 5C.2: escolha do modelo pediátrico que generaliza para um hospital novo.

**Pergunta.** Qual receita de treino dá o modelo que funciona melhor num hospital que **não**
entrou no treino? A resposta final virá da terceira base (BRAX ou a alternativa pré-registrada
na 5C.1c). Aqui a escolha é feita só com os dois hospitais de desenvolvimento.

**Avaliação deixando um hospital de fora** (Gulrajani & Lopez-Paz 2021: o método de escolha do
modelo faz parte do algoritmo e precisa ser declarado; com dois hospitais, deixar um de fora é
treinar num e medir no outro):

| sentido | treino | parada antecipada | medida (o hospital de fora) |
|---|---|---|---|
| K→V | `coorte_54c` (Kermany, 4.719) | validação do Kermany (825) | validação do VinDr (863) |
| V→K | treino do VinDr (5.187) | validação do VinDr (863) | validação do Kermany (825) |

Nenhum conjunto de teste é lido: o teste do VinDr já foi lido na 5.9d e na 5.9e (daqui em
diante, só descritivo) e a metade B do Kermany fica para a 5C.3. A pontuação de um candidato é
a **média das duas AUCs** (cada uma, a média das sementes), e a escolha segue a regra de 1
erro-padrão a favor do mais simples (Kuhn & Johnson 2013, p. 75), com o EP do melhor estimado
por *bootstrap* estratificado das duas validações, reamostradas de forma independente.

**Etapas, uma por gate** (cada uma parte do vencedor da anterior):
- 5C.2b rede: (Z) TorchXRayVision sem treino; (L) sonda linear nos traços da TorchXRayVision;
  (R) EfficientNet-B0 do ImageNet com ajuste fino (a receita atual; já treinada: `coorte_54c` e
  o braço `vindr` da 5.9e); (F) TorchXRayVision com ajuste fino. Ordem de simplicidade
  Z < L < R < F;
- 5C.2c recorte do campo pulmonar (opção 2 da D5.75), se a segmentação passar no controle de
  qualidade pré-registrado nos dois hospitais;
- 5C.2d aumentação que imita outros aparelhos (só se o vencedor for treinável);
- 5C.2e receita vencedora treinada com Kermany + VinDr (opção d); limiar escolhido na validação.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Subset

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR
from tcc_diag.seed import set_seed
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import data as D
from tcc_diag.vision import experiment as E
from tcc_diag.vision import remediation as R
from tcc_diag.vision import vindr_adapt as VA
from tcc_diag.vision.ablation import _boot_indices, auc_rows
from tcc_diag.vision.models import XRAY_PRETRAINED, build_model
from tcc_diag.vision.train import RUNS_DIR, TrainConfig, fit, stratified_subset

DIRECTIONS: tuple[str, ...] = ("K→V", "V→K")
CANDIDATES_NET: tuple[str, ...] = ("Z", "L", "R", "F")  # do mais simples para o mais complexo
CRITERIA_FILE = METRICS_DIR / "5c2_criterios.json"
SUMMARY_B = METRICS_DIR / "5c2b_rede_resumo.json"
MARGINS_B = INTERIM_DIR / "5c2b_margens_validacao.csv"  # por imagem do VinDr: fora do git
RUN_ROOT: Path = RUNS_DIR / "5c2"
TAG = {"K→V": "KV", "V→K": "VK"}
N_BOOT = 2000
BOOT_SEED = 0
EXPECTED_SIZES = {"k_treino": 4719, "k_validacao": 825, "v_treino": 5187, "v_validacao": 863}

CRITERIA = {
    "etapa": "5C.2",
    "pergunta": "qual receita de treino generaliza melhor para um hospital que não entrou no "
                "treino (escolha só com Kermany e VinDr; teste final na terceira base)",
    "avaliacao": {
        "K→V": "treino = treino do coorte_54c (4.719); parada = validação do Kermany (825); "
               "medida = validação do VinDr (863)",
        "V→K": "treino = treino do VinDr (5.187); parada = validação do VinDr (863); medida = "
               "validação do Kermany (825)",
        "conjuntos_de_teste": "nenhum: o teste do VinDr (lido na 5.9d e na 5.9e) é só "
                              "descritivo; a metade B do Kermany fica para a 5C.3",
    },
    "pontuacao": "média das duas AUCs fora do hospital de treino; em cada sentido, AUC média "
                 "das 3 sementes (42, 43, 44); candidatos sem treino têm uma só leitura",
    "escolha": "regra de 1 EP a favor do mais simples; EP do melhor por bootstrap estratificado "
               "(2.000 reamostragens) das duas validações, reamostradas de forma independente",
    "etapas": {
        "5C.2b": {
            "Z": "TorchXRayVision densenet121-res224-all sem treino; margem = logit bruto de "
                 "'Pneumonia'",
            "L": "sonda linear: regressão logística L2 nos 1.024 traços da TorchXRayVision "
                 "(entrada padronizada), C por validação cruzada estratificada de 5 folds no "
                 "treino do hospital de origem (AUC)",
            "R": "EfficientNet-B0 do ImageNet, ajuste fino com o protocolo da 5.3 e a "
                 "aumentação da 5.4c (receita atual; modelos já treinados reaproveitados)",
            "F": "TorchXRayVision com a cabeça do projeto e ajuste fino completo, mesmo "
                 "protocolo e aumentação de R",
            "ordem": "Z < L < R < F",
        },
        "5C.2c": "recorte do campo pulmonar (segmentação PSPNet da TorchXRayVision) aplicado ao "
                 "vencedor; só entra se a máscara for plausível em ≥ 95% das imagens de treino de "
                 "cada hospital (dois pulmões, área entre 10% e 70% da imagem); sem recorte < "
                 "com recorte",
        "5C.2d": "aumentação que imita outros aparelhos (gama, contraste, ruído, nitidez ou "
                 "borramento, enquadramento) aplicada ao vencedor, se ele for treinável; sem < "
                 "com",
        "5C.2e": "receita vencedora treinada com Kermany + VinDr (treinos somados; parada na "
                 "soma das validações); limiar = o menor entre os dois limiares que dão "
                 "sensibilidade ≥ 0,90 em cada validação; se a receita for R sem recorte nem "
                 "aumentação nova, o modelo é o kermany_vindr da 5.9e (sem novo treino)",
    },
    "contaminacao": "pesos da TorchXRayVision 'all' treinados com NIH, PadChest, CheXpert, "
                    "MIMIC-CXR, NIH revisado pelo Google, OpenI e RSNA; nenhum é Kermany nem "
                    "VinDr-PCXR; resnet50-res512-all excluído (inclui VinDr-CXR)",
    "pausas": "~10 min entre treinos pesados na GPU",
}


def loho_sets() -> dict[str, pd.DataFrame]:
    """Os quatro conjuntos da avaliação deixando um hospital de fora (cache_path, y, aspect,
    image_id, origem). Nenhum conjunto de teste entra aqui."""
    K = A.ab_table()
    kset = lambda df: pd.DataFrame({  # noqa: E731
        "cache_path": df["cache_path"].to_numpy(), "y": df["y"].astype(int).to_numpy(),
        "aspect": df["aspect"].to_numpy(), "image_id": df["relpath"].to_numpy(),
        "origem": "kermany"})
    V = VA.vindr_parts()
    return {"k_treino": kset(K[K[A.SPLIT_COL] == "train"]),
            "k_validacao": kset(K[K[A.SPLIT_COL] == "val"]),
            "v_treino": V["train"], "v_validacao": V["val"]}


def direction_sets(sets: dict[str, pd.DataFrame], direction: str) -> dict[str, pd.DataFrame]:
    """treino, parada (validação do hospital de origem) e medida (validação do outro)."""
    if direction == "K→V":
        return {"treino": sets["k_treino"], "parada": sets["k_validacao"],
                "medida": sets["v_validacao"]}
    if direction == "V→K":
        return {"treino": sets["v_treino"], "parada": sets["v_validacao"],
                "medida": sets["k_validacao"]}
    raise ValueError(f"sentido desconhecido: {direction}")


# ------------------------------------------------------------------ 5C.2b: candidatos de rede


def f_config(direction: str, seed: int) -> TrainConfig:
    """F: mesma receita de R (protocolo da 5.3 + aumentação da 5.4c), trocando só a rede."""
    return TrainConfig(arch=XRAY_PRETRAINED, contrast="raw", seed=seed, finetune=True,
                       dataset=f"5c2_F_{TAG[direction]}", init="torchxrayvision",
                       **R.C.arm_config["aleatoria"])


def f_run_dir(direction: str, seed: int) -> Path:
    return RUN_ROOT / f"F_{TAG[direction]}_s{seed}"


def f_grid() -> list[dict]:
    return [{"direction": d, "seed": s} for d in DIRECTIONS for s in E.SEEDS]


def train_f(direction: str, seed: int, sets: dict | None = None, *,
            log: Callable[[str], None] | None = print) -> dict:
    """Ajuste fino da TorchXRayVision no hospital de origem (parada na validação dele)."""
    cfg = f_config(direction, seed)
    set_seed(cfg.seed)
    model = build_model(cfg.arch, dropout=cfg.dropout)
    P = direction_sets(sets or loho_sets(), direction)
    tr, va = P["treino"], P["parada"]
    aspect = D.AspectAug(cfg.aspect_aug, cfg.aspect_cap, cfg.aspect_fill)
    ds_tr = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast, train=True,
                          aspects=tr["aspect"], aspect_aug=aspect,
                          band_aug=D.BandAug(cfg.band_p, cfg.band_max))
    ds_va = D.XrayDataset(va["cache_path"], va["y"], contrast=cfg.contrast)
    ds_ev = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast)
    sub = stratified_subset(tr["y"].to_numpy(), 1000, seed=cfg.seed)
    tl = D.make_loader(ds_tr, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed,
                       num_workers=cfg.num_workers)
    vl = D.make_loader(ds_va, batch_size=64, num_workers=cfg.num_workers)
    el = D.make_loader(Subset(ds_ev, sub.tolist()), batch_size=64, num_workers=cfg.num_workers)
    cw = D.class_weights(tr["y"].to_numpy()) if cfg.class_weighted else None
    d = f_run_dir(direction, seed)
    start = datetime.now().isoformat(timespec="seconds")
    summary = fit(model, tl, vl, cfg, d, train_eval_loader=el, class_weight=cw, log=log)
    (d / "post.json").write_text(json.dumps({"n_train": len(tr), "n_val": len(va),
                                             "sentido": direction, "inicio": start}),
                                 encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return summary


def r_dirs() -> dict[str, list[Path]]:
    """R já treinada: K→V = `coorte_54c` (5.9b); V→K = braço `vindr` (5.9e)."""
    return {"K→V": A.model_dirs()["coorte_54c"], "V→K": VA.model_dirs()["vindr"]}


def f_dirs() -> dict[str, list[Path]]:
    return {d: [f_run_dir(d, s) for s in E.SEEDS] for d in DIRECTIONS}


@torch.inference_mode()
def xrv_outputs(paths, dev: torch.device, batch: int = 64, *,
                dataset: torch.utils.data.Dataset | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(margem sem treino, traços de 1.024) da TorchXRayVision, sem aumentação. `dataset`
    troca a leitura padrão do cache (ex.: imagens recortadas na 5C.2c)."""
    base = CP.load_base().to(dev).eval()
    zs = CP.XrvZeroShot(base).to(dev).eval()
    ds = dataset if dataset is not None else D.XrayDataset(paths, np.zeros(len(paths), int))
    loader = D.make_loader(ds, batch_size=batch, num_workers=4)
    m, f = [], []
    for x, _ in loader:
        x = x.to(dev)
        feats = CP._pool(base.features, x)
        m.append(zs.classifier(feats)[:, zs.index].float().cpu().numpy())
        f.append(feats.float().cpu().numpy())
    del base, zs
    torch.cuda.empty_cache()
    return np.concatenate(m), np.concatenate(f)


def fit_probe(x_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray | None = None):
    """Regressão logística L2 padronizada; C por CV estratificada de 5 folds (AUC). Com
    `groups` (5C.2d: imagem e as suas cópias), os folds mantêm cada grupo inteiro."""
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
    else:
        cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                  .split(x_tr, y_tr, groups))
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 2, 13), cv=cv, scoring="roc_auc", max_iter=5000))
    clf.fit(x_tr, y_tr)
    lr = clf[-1]
    return clf, {"C": float(lr.C_[0]), "auc_cv": float(lr.scores_[1].mean(axis=0).max())}


def linear_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, dict]:
    """L: regressão logística L2 padronizada; C por CV estratificada de 5 folds (AUC)."""
    clf, notes = fit_probe(x_tr, y_tr)
    return clf.decision_function(x_ev), notes


def select(margins: dict[str, dict[str, np.ndarray]], ys: dict[str, np.ndarray], *,
           order: tuple[str, ...] = CANDIDATES_NET, n_boot: int = N_BOOT,
           seed: int = BOOT_SEED) -> pd.DataFrame:
    """Regra de 1 EP com duas validações.

    `margins[c][d]`: (n_d × sementes) do candidato `c` no sentido `d`; `ys[d]`: rótulos da
    validação medida no sentido `d`. Nota = média, nos sentidos, da AUC média das sementes. O
    *bootstrap* reamostra cada validação (estratificada) de forma independente."""
    keys = [c for c in order if c in margins]
    point, boot = {}, {}
    for c in keys:
        per_dir, per_dir_b = [], []
        for k, d in enumerate(DIRECTIONS):
            y, M = ys[d], np.atleast_2d(margins[c][d].T).T
            idx = _boot_indices(y, n_boot, seed + k)
            per_dir.append(np.mean([roc_auc_score(y, M[:, j]) for j in range(M.shape[1])]))
            per_dir_b.append(np.mean([auc_rows(y[idx], M[idx, j]) for j in range(M.shape[1])],
                                     axis=0))
        point[c] = (float(np.mean(per_dir)), per_dir)
        boot[c] = np.mean(per_dir_b, axis=0)
    best = max(keys, key=lambda c: point[c][0])
    se = float(boot[best].std(ddof=1))
    rows = []
    for c in keys:
        lo, hi = np.percentile(boot[best] - boot[c], [2.5, 97.5])
        rows.append({"candidato": c, "nota": point[c][0], "auc_K→V": point[c][1][0],
                     "auc_V→K": point[c][1][1], "ep_bootstrap": float(boot[c].std(ddof=1)),
                     "diferenca_para_o_melhor": point[best][0] - point[c][0],
                     "ic95_diferenca": [float(lo), float(hi)], "melhor": c == best,
                     "limiar_1ep": point[best][0] - se,
                     "equivalente": bool(point[c][0] >= point[best][0] - se)})
    res = pd.DataFrame(rows)
    res["escolhido"] = res.index == res.index[res["equivalente"]][0]
    return res
