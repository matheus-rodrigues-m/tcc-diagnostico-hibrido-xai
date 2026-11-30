"""Adaptação à coorte do teste oficial do Kermany (etapa 5.9b).

A 5.7b mostrou que a especificidade baixa no teste oficial (0,714) vem da **mudança de coorte**: com
imagens dessa coorte no treino, pacientes novos dela chegam a 0,949 de acurácia. A etapa mede, com
critérios pré-registrados, quanto uma **adaptação local** recupera — o cenário de implantação num
hospital novo, que tem algumas radiografias rotuladas da própria coorte.

**Divisão do teste oficial** (por grupo de paciente, estratificada pelo subtipo, semente 42):
- **B** (metade): teste desta etapa, lido uma vez para os modelos novos;
- **A** (metade): dados de adaptação; **A_val** (1/4 de A) entra na validação, o resto no treino.

**Braços:**
- `referencia`: EfficientNet-B0 da 5.3 (conjunto de 3 sementes), margem 0 — já lido em B na 5.4
  (releitura; só linha de base);
- `recalibra`: a mesma rede, sem treino, com o limiar escolhido em A (maior limiar com
  sensibilidade ≥ 0,95);
- `rem54c`: a remediação 5.4c (estiramento aleatório + faixas; treinada só no desenvolvimento), cujo
  teste do Kermany nunca foi lido;
- `coorte`: protocolo da 5.3 treinado com desenvolvimento + A (3 sementes);
- `coorte_54c`: `coorte` + o augmentation da 5.4c (3 sementes).

**Escolha para a ferramenta** (regra fixa, antes de ler B): entre `coorte` e `coorte_54c`, a de
maior AUC média dentro de AP e de PA no conjunto de **seleção externo** (RSNA v2 treino + validação,
adultos, opacidade × normal; nenhum desses modelos viu o RSNA). Diferença < 0,005 → `coorte`
(mais simples). O braço escolhido substitui a referência na ferramenta **se** atingir as quatro
metas do plano em B (AUC ≥ 0,95, sensibilidade ≥ 0,95, acurácia ≥ 0,90, especificidade ≥ 0,80) na
margem 0.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Subset

from tcc_diag.paths import METRICS_DIR, TABLES_DIR
from tcc_diag.seed import set_seed
from tcc_diag.vision import data as D
from tcc_diag.vision import experiment as E
from tcc_diag.vision import remediation as R
from tcc_diag.vision.models import build_model
from tcc_diag.vision.train import (
    RUNS_DIR,
    TrainConfig,
    fit,
    kermany_datasets,
    load_checkpoint,
    predict,
    stratified_subset,
)

ARCH = "efficientnet_b0"
SEED = 42
ARMS: tuple[str, ...] = ("coorte", "coorte_54c")
RUN_ROOT: Path = RUNS_DIR / "59b_adaptacao"
SPLIT_COL = "ab_split"
SENS_TARGET = 0.95
TIE = 0.005
TARGETS = {"auc": 0.95, "sensitivity": 0.95, "accuracy": 0.90, "specificity": 0.80}
CRITERIA_FILE: Path = METRICS_DIR / "13d_criterios_adaptacao.json"
OP_FILE: Path = METRICS_DIR / "13d_pontos_operacao.json"
B_PREDS: Path = TABLES_DIR / "13d_b_predicoes.csv"
SEL_PREDS: Path = TABLES_DIR / "13d_rsna_selecao_predicoes.csv"
NEW_PREDS: Path = TABLES_DIR / "13d_rsna_teste_novo_predicoes.csv"

CRITERIA = {
    "etapa": "5.9b",
    "particao": "teste oficial do Kermany dividido por grupo de paciente (StratifiedGroupKFold 2, "
                "subtipo, semente 42): A (adaptação; 1/4 de A = A_val) e B (teste)",
    "bracos": {
        "referencia": "EfficientNet-B0 da 5.3 (3 sementes), margem 0 — releitura de B, "
                      "linha de base",
        "recalibra": "referência com limiar = maior margem com sensibilidade >= 0,95 em A",
        "rem54c": "remediação 5.4c aleatória + faixas (3 sementes), margem 0 — teste nunca lido",
        "coorte": "protocolo da 5.3, treino = desenvolvimento + A sem A_val, validação = "
                  "validação + A_val; 3 sementes; margem 0",
        "coorte_54c": "coorte + augmentation da 5.4c; 3 sementes; margem 0",
    },
    "limiar_secundario": "maior margem com sensibilidade >= 0,95 em A_val (braços treinados) ou "
                         "em A (rem54c)",
    "metas_em_B": TARGETS,
    "ic": "bootstrap por grupo de paciente em B, 2000 reamostragens",
    "escolha_ferramenta": "entre coorte e coorte_54c: maior AUC média dentro de AP e PA no RSNA de "
                          "seleção (v2 treino + validação, adultos, opacidade x normal); diferença "
                          "< 0,005 -> coorte. O escolhido substitui a referência se atingir as 4 "
                          "metas em B na margem 0; senão, se recalibra atingir, a ferramenta usa a "
                          "referência com o limiar de A; senão, nada muda",
    "rsna_teste_novo": "lido uma vez para todos os braços, descritivo (módulo pediátrico)",
    "ressalva": "B fez parte do teste lido na 5.4 (referência); a adaptação usa dados da coorte do "
                "teste: o resultado é 'com adaptação local', não substitui o da 5.4",
}


def ab_table() -> pd.DataFrame:
    """Tabela do Kermany com `ab_split` (train/val/B/fora) e `ab_part` (dev/A/A_val/B)."""
    K = D.kermany_table(with_size=True)
    K["ab_part"] = np.where(K["split"] == "test", "", "dev")
    t = K.index[K["split"] == "test"]
    sub, grp = K.loc[t, "subtype"].to_numpy(), K.loc[t, "group"].to_numpy()
    a_idx, b_idx = next(StratifiedGroupKFold(2, shuffle=True, random_state=SEED)
                        .split(t, sub, groups=grp))
    K.loc[t[b_idx], "ab_part"] = "B"
    K.loc[t[a_idx], "ab_part"] = "A"
    ai = t[a_idx]
    _, v = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED)
                .split(ai, K.loc[ai, "subtype"], groups=K.loc[ai, "group"]))
    K.loc[ai[v], "ab_part"] = "A_val"
    K[SPLIT_COL] = K["split"].where(K["split"] != "test", "")
    K.loc[K["ab_part"] == "A", SPLIT_COL] = "train"
    K.loc[K["ab_part"] == "A_val", SPLIT_COL] = "val"
    K.loc[K["ab_part"] == "B", SPLIT_COL] = "test"
    return K


def sens_threshold(margin, y, target: float = SENS_TARGET) -> float:
    """Maior limiar de margem com sensibilidade ≥ `target` (regra: margem ≥ t → pneumonia)."""
    m, y = np.asarray(margin, float), np.asarray(y).astype(int)
    pos = np.sort(m[y == 1])
    k = int(np.floor((1 - target) * len(pos)))  # podem ficar abaixo no máximo k positivos
    return float(pos[k])


def make_config(arm: str, seed: int, *, win: dict | None = None) -> TrainConfig:
    if arm not in ARMS:
        raise ValueError(arm)
    win = win or E.winner()
    extra = R.C.arm_config["aleatoria"] if arm == "coorte_54c" else {}
    return TrainConfig(arch=ARCH, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]), split_col=SPLIT_COL, **extra)


def grid() -> list[dict]:
    return [{"arm": a, "seed": s} for s in E.SEEDS for a in ARMS]


def run_dir(arm: str, seed: int) -> Path:
    return RUN_ROOT / f"{arm}_s{seed}"


def run_arm(arm: str, seed: int, *, log: Callable[[str], None] | None = print) -> dict:
    cfg = make_config(arm, seed)
    set_seed(cfg.seed)
    model = build_model(cfg.arch, dropout=cfg.dropout)
    ds = kermany_datasets(cfg, table=ab_table())
    tl = D.make_loader(ds["train"], batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed,
                       num_workers=cfg.num_workers)
    vl = D.make_loader(ds["val"], batch_size=64, num_workers=cfg.num_workers)
    ev = D.XrayDataset(ds["train"].paths, ds["train"].labels, contrast=cfg.contrast)
    sub = stratified_subset(ds["train_labels"], 1000, seed=cfg.seed)
    el = D.make_loader(Subset(ev, sub.tolist()), batch_size=64, num_workers=cfg.num_workers)
    cw = D.class_weights(ds["train_labels"]) if cfg.class_weighted else None
    s = fit(model, tl, vl, cfg, run_dir(arm, seed), train_eval_loader=el, class_weight=cw, log=log)
    del model
    torch.cuda.empty_cache()
    return s


def run_all(*, force: bool = False, log: Callable[[str], None] | None = print) -> list[dict]:
    from tcc_diag.vision.ablation import is_done

    out = []
    for i, g in enumerate(grid(), 1):
        d, cfg = run_dir(**g), make_config(**g)
        tag = f"[{i}/{len(grid())}] {d.name}"
        if not force and is_done(d, cfg):
            if log:
                log(f"{tag}: já executada")
            out.append(g)
            continue
        if log:
            log(f"{tag}: treinando")
        s = run_arm(**g, log=log)
        if log:
            log(f"{tag}: melhor época {s['best']['epoch']}, AUC val {s['best']['val_auc']:.4f}, "
                f"{s['total_s'] / 60:.1f} min")
        out.append(g)
    return out


# ------------------------------------------------------------------ predições


def model_dirs() -> dict[str, list[Path]]:
    """Braço → diretórios das 3 sementes (os da 5.3 e da 5.4c são reaproveitados)."""
    return {"referencia": [E.run_dir(ARCH, s) for s in E.SEEDS],
            "rem54c": [R.run_dir(R.C, "aleatoria", s) for s in E.SEEDS],
            **{a: [run_dir(a, s) for s in E.SEEDS] for a in ARMS}}


def margins_on(paths, dirs: list[Path], dev: torch.device) -> np.ndarray:
    """Margens (n × sementes) de cada modelo em `paths` (cache 256 px, avaliação sem
    augmentation)."""
    loader = D.make_loader(D.XrayDataset(paths, np.zeros(len(paths), int)), batch_size=64,
                           num_workers=4)
    cols = []
    for d in dirs:
        model, _ = load_checkpoint(d / "best.pt", dev)
        lg, _ = predict(model, loader, dev)
        cols.append(lg[:, 1] - lg[:, 0])
        del model
        torch.cuda.empty_cache()
    return np.stack(cols, axis=1)


def within_view_auc(y, m, view) -> float:
    y, m, view = np.asarray(y), np.asarray(m), np.asarray(view)
    return float(np.mean([roc_auc_score(y[view == v], m[view == v]) for v in ("AP", "PA")]))
