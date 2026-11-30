"""Módulo adulto de raio-X (etapa 5.9c).

Na 5.6, o ajuste fino no RSNA chegou a AUC 0,980, mas sem ID de paciente (T11); com os IDs reais do
NIH (5.9a), 36,5% do teste antigo tinha o paciente no treino, e nas imagens de pacientes novos a
AUC fica em 0,967. Esta etapa treina e valida o módulo adulto **do zero com o desenho correto**:

- dados: divisão v2 por paciente real (`rsna_nih.splits_v2`); só adultos (idade ≥ 18); treino e
  validação equilibrados por incidência (opacidade × normal, D4.9);
- modelo: EfficientNet-B0 a partir do ImageNet (na 5.6, partir do Kermany não ajudou), protocolo
  da 5.3, 3 sementes, conjunto das 3;
- ponto de operação: temperatura da validação, margem 0;
- teste: `teste_novo` (3.000 imagens nunca lidas, rotuladas por 3 radiologistas com adjudicação),
  lido **uma vez**, com IC por bootstrap de **pacientes**.

**Critérios de aceitação pré-registrados** (adultos, opacidade × normal, conjunto das 3 sementes):
C1 AUC ≥ 0,93; C2 AUC ≥ 0,90 dentro de AP e dentro de PA; C3 sensibilidade e especificidade ≥ 0,85
na margem 0; C4 ECE ≤ 0,05; C5 nas normais, AUC AP × PA da margem entre 0,35 e 0,65 (sem
dependência da incidência). Aprovado em todos → o módulo adulto entra na ferramenta.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

from tcc_diag.paths import METRICS_DIR, TABLES_DIR
from tcc_diag.seed import set_seed
from tcc_diag.vision import data as D
from tcc_diag.vision import experiment as E
from tcc_diag.vision import rsna_nih as N
from tcc_diag.vision.models import build_model
from tcc_diag.vision.train import RUNS_DIR, TrainConfig, fit, stratified_subset

ARCH = "efficientnet_b0"
RUN_ROOT: Path = RUNS_DIR / "59c_adulto"
CRITERIA_FILE: Path = METRICS_DIR / "13e_criterios_adulto.json"
OP_FILE: Path = METRICS_DIR / "13e_ponto_operacao.json"
TEST_PREDS: Path = TABLES_DIR / "13e_teste_novo_predicoes.csv"
LIMITS = {"C1_auc": 0.93, "C2_auc_por_incidencia": 0.90, "C3_sens": 0.85, "C3_esp": 0.85,
          "C4_ece": 0.05, "C5_incidencia_normais": (0.35, 0.65)}

CRITERIA = {
    "etapa": "5.9c",
    "dados": "divisão v2 por paciente real do NIH; adultos (idade >= 18); treino/validação "
             "equilibrados por incidência (opacidade x normal); teste_novo lido uma vez",
    "modelo": "EfficientNet-B0, ImageNet, protocolo da 5.3, sementes 42-44, conjunto das 3",
    "ponto_operacao": "temperatura ajustada na validação (margem média); limiar = margem 0",
    "criterios": {
        "C1": "AUC (adultos, opacidade x normal) >= 0,93",
        "C2": "AUC dentro de AP >= 0,90 e dentro de PA >= 0,90",
        "C3": "sensibilidade >= 0,85 e especificidade >= 0,85 na margem 0",
        "C4": "ECE (temperatura da validação) <= 0,05",
        "C5": "nas normais, AUC AP x PA da margem entre 0,35 e 0,65",
    },
    "justificativa_limites": "5.6 nas imagens de pacientes novos: AUC 0,967 (AP 0,976; PA 0,952), "
                             "sens/esp 0,907/0,945, ECE 0,03; AP x PA nas normais 0,44; limites "
                             "com folga para a mudança de leitura (teste adjudicado)",
    "decisao": "aprovado em C1-C5 -> o módulo adulto entra na ferramenta (roteamento pela "
               "idade); senão, a ferramenta continua só pediátrica",
    "descritivo": "IC por bootstrap de pacientes; alvo oficial (opacidade x resto); menores de "
                  "18; Grad-CAM x caixas (pointing game, energia, IoU) contra o mapa médio das "
                  "caixas do treino",
}


def parts() -> dict:
    S = pd.read_csv(N.SPLITS_V2)
    S["y"] = S["primary_label"]
    out = {}
    for k, name in (("train", "treino"), ("val", "validacao")):
        p = S[(S["split_v2"] == name) & S["balanced_v2"]]
        out[k] = p.assign(y=p["y"].astype(int)).reset_index(drop=True)
    out["test"] = S[S["split_v2"] == "teste_novo"].reset_index(drop=True)
    return out


def make_config(seed: int, *, win: dict | None = None) -> TrainConfig:
    win = win or E.winner()
    return TrainConfig(arch=ARCH, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]), dataset="rsna_v2_adulto", init="imagenet")


def run_dir(seed: int) -> Path:
    return RUN_ROOT / f"{ARCH}_s{seed}"


def run_seed(seed: int, *, log: Callable[[str], None] | None = print) -> dict:
    cfg = make_config(seed)
    set_seed(cfg.seed)
    model = build_model(cfg.arch, dropout=cfg.dropout)
    P = parts()
    tr, va = P["train"], P["val"]
    ds_tr = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast, train=True)
    ds_va = D.XrayDataset(va["cache_path"], va["y"], contrast=cfg.contrast)
    ds_ev = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast)
    sub = stratified_subset(tr["y"].to_numpy(), 1000, seed=cfg.seed)
    tl = D.make_loader(ds_tr, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed,
                       num_workers=cfg.num_workers)
    vl = D.make_loader(ds_va, batch_size=64, num_workers=cfg.num_workers)
    el = D.make_loader(Subset(ds_ev, sub.tolist()), batch_size=64, num_workers=cfg.num_workers)
    cw = D.class_weights(tr["y"].to_numpy()) if cfg.class_weighted else None
    d = run_dir(seed)
    s = fit(model, tl, vl, cfg, d, train_eval_loader=el, class_weight=cw, log=log)
    vp = pd.read_csv(d / "val_preds.csv")
    vp.insert(0, "patientId", va["patientId"].to_numpy())
    vp["view"] = va["view"].to_numpy()
    vp["nih_patient"] = va["nih_patient"].to_numpy()
    vp.to_csv(d / "val_preds.csv", index=False)
    (d / "post.json").write_text(json.dumps({"init": cfg.init}), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return s


def run_all(*, force: bool = False, log: Callable[[str], None] | None = print) -> list[int]:
    from tcc_diag.vision.ablation import is_done

    out = []
    for i, s in enumerate(E.SEEDS, 1):
        d, cfg = run_dir(s), make_config(s)
        tag = f"[{i}/{len(E.SEEDS)}] {d.name}"
        if not force and is_done(d, cfg):
            if log:
                log(f"{tag}: já executada")
            out.append(s)
            continue
        if log:
            log(f"{tag}: treinando")
        r = run_seed(s, log=log)
        if log:
            log(f"{tag}: melhor época {r['best']['epoch']}, AUC val {r['best']['val_auc']:.4f}, "
                f"{r['total_s'] / 60:.1f} min")
        out.append(s)
    return out


def boxes_1024() -> pd.DataFrame:
    """Caixas das 30.000 imagens em coordenadas de 1024 px (formato de `external.boxes`)."""
    b = pd.read_csv(N.BOXES_V2)
    for c in ("x", "y", "width", "height"):
        b[c] = b[c] * (1024 / 256)
    return b[["patientId", "x", "y", "width", "height"]]


def auc_ap_pa_normals(margin, view, y) -> float:
    """Nas normais, AUC da margem para separar AP (positivo) de PA."""
    from sklearn.metrics import roc_auc_score

    m, v, y = np.asarray(margin), np.asarray(view), np.asarray(y)
    k = (y == 0) & np.isin(v, ("AP", "PA"))
    return float(roc_auc_score((v[k] == "AP").astype(int), m[k]))
