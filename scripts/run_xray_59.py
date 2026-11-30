"""Etapas 5.9b (adaptação à coorte do teste do Kermany) e 5.9c (módulo adulto), em fases:

1. **Pré-registro** dos critérios (antes de qualquer treino).
2. **Treinos** (3 sementes por braço).
3. **Pontos de operação e escolhas**, só com validação / A / RSNA de seleção — congelados em JSON.
4. **Leitura única** dos testes (B do Kermany; `teste_novo` do RSNA), com manifesto de horário.

Uso:
    python scripts/run_xray_59.py --etapa 5.9b
    python scripts/run_xray_59.py --etapa 5.9c

As análises estão em notebooks/13d_img_adaptacao_coorte.ipynb e 13e_img_modulo_adulto.ipynb.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from tcc_diag.paths import METRICS_DIR, PROCESSED_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import adult as AD
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision import external as X
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import rsna_nih as N
from tcc_diag.vision.train import load_checkpoint

DEV = torch.device("cuda")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def val_ensemble(dirs) -> pd.DataFrame:
    vs = [pd.read_csv(d / "val_preds.csv") for d in dirs]
    out = vs[0][["y"]].copy()
    out["margin"] = np.mean([v["margin"].to_numpy() for v in vs], axis=0)
    return out


def rsna_v2() -> pd.DataFrame:
    S = pd.read_csv(N.SPLITS_V2)
    S["y"] = S["primary_label"]
    return S


def stage_b(log) -> int:
    crit = V.freeze_document(A.CRITERIA_FILE, A.CRITERIA)
    log(f"critérios pré-registrados em {crit['criado_em']}")
    done = A.run_all(log=log)
    if len(done) != len(A.grid()):
        return 1
    K = A.ab_table()
    dirs = A.model_dirs()
    KT = pd.read_csv(V.TEST_PREDS).merge(K[["relpath", "ab_part"]], on="relpath")
    inA = KT["ab_part"].isin(["A", "A_val"]).to_numpy()
    ref = KT[[V.model_key(A.ARCH, s) for s in E.SEEDS]].mean(axis=1).to_numpy()
    yk = KT["y"].to_numpy()
    op: dict = {"referencia": {"T": V.fit_temperature(val_ensemble(dirs["referencia"])["margin"],
                                                     val_ensemble(dirs["referencia"])["y"]),
                               "thr_principal": 0.0},
                "recalibra": {"thr_principal": A.sens_threshold(ref[inA], yk[inA]),
                              "n_A": int(inA.sum())}}
    op["recalibra"]["T"] = op["referencia"]["T"]
    val = K[K[A.SPLIT_COL] == "val"].reset_index(drop=True)
    is_aval = (val["ab_part"] == "A_val").to_numpy()
    for arm in A.ARMS:
        v = val_ensemble(dirs[arm])
        op[arm] = {"T": V.fit_temperature(v["margin"], v["y"]), "thr_principal": 0.0,
                   "thr_secundario": A.sens_threshold(v["margin"][is_aval], v["y"][is_aval]),
                   "n_A_val": int(is_aval.sum())}
    Ka = K[K["ab_part"].isin(["A", "A_val"])]
    mA = A.margins_on(Ka["cache_path"], dirs["rem54c"], DEV).mean(axis=1)
    v = val_ensemble(dirs["rem54c"])
    op["rem54c"] = {"T": V.fit_temperature(v["margin"], v["y"]), "thr_principal": 0.0,
                    "thr_secundario": A.sens_threshold(mA, Ka["y"].to_numpy())}
    log("pontos de operação calculados (validação, A, A_val)")

    S = rsna_v2()
    sel = S[S["split_v2"].isin(["treino", "validacao"]) & S["adulto"].astype(bool)
            & S["y"].notna()].reset_index(drop=True)
    selp = sel[["patientId", "nih_patient", "view", "y"]].copy()
    sel_auc = {}
    for arm, ds in dirs.items():
        m = A.margins_on(sel["cache_path"], ds, DEV)
        for j, s in enumerate(E.SEEDS):
            selp[f"{arm}_s{s}"] = m[:, j]
        sel_auc[arm] = A.within_view_auc(sel["y"], m.mean(axis=1), sel["view"])
        log(f"seleção RSNA {arm}: AUC média dentro de AP/PA {sel_auc[arm]:.4f}")
    selp.to_csv(A.SEL_PREDS, index=False, float_format="%.6f")
    d = sel_auc["coorte_54c"] - sel_auc["coorte"]
    chosen = "coorte_54c" if d >= A.TIE else "coorte"
    op["escolha"] = {"auc_selecao": sel_auc, "diferenca_54c_menos_coorte": d, "escolhido": chosen}
    op = V.freeze_document(A.OP_FILE, op)
    log(f"pontos de operação e escolha ({chosen}) congelados em {op['criado_em']}")

    t0 = now()
    B = K[K["ab_part"] == "B"].reset_index(drop=True)
    bp = B[["relpath", "patient_key", "group", "subtype", "y"]].copy()
    rb = KT[KT["ab_part"] == "B"].set_index("relpath")
    for s in E.SEEDS:
        bp[f"referencia_s{s}"] = rb.loc[bp["relpath"], V.model_key(A.ARCH, s)].to_numpy()
    for arm in ("rem54c", *A.ARMS):
        m = A.margins_on(B["cache_path"], dirs[arm], DEV)
        for j, s in enumerate(E.SEEDS):
            bp[f"{arm}_s{s}"] = m[:, j]
    bp.to_csv(A.B_PREDS, index=False, float_format="%.6f")
    log(f"B lido: {len(bp)} imagens")
    te = S[S["split_v2"] == "teste_novo"].reset_index(drop=True)
    tp = te[["patientId", "nih_patient", "view", "age", "class", "y", "adulto"]].copy()
    for arm, ds in dirs.items():
        m = A.margins_on(te["cache_path"], ds, DEV)
        for j, s in enumerate(E.SEEDS):
            tp[f"{arm}_s{s}"] = m[:, j]
    tp.to_csv(A.NEW_PREDS, index=False, float_format="%.6f")
    (METRICS_DIR / "13d_teste_manifesto.json").write_text(json.dumps(
        {"inicio": t0, "fim": now(), "B": len(bp), "rsna_teste_novo": len(tp)}, indent=2),
        encoding="utf-8")
    log(f"RSNA teste_novo lido: {len(tp)} imagens")
    return 0


def stage_c(log) -> int:
    crit = V.freeze_document(AD.CRITERIA_FILE, AD.CRITERIA)
    log(f"critérios pré-registrados em {crit['criado_em']}")
    done = AD.run_all(log=log)
    if len(done) != len(E.SEEDS):
        return 1
    dirs = [AD.run_dir(s) for s in E.SEEDS]
    v = val_ensemble(dirs)
    op = V.freeze_document(AD.OP_FILE, {"T": V.fit_temperature(v["margin"], v["y"]),
                                        "thr_principal": 0.0, "n_val": len(v)})
    log(f"ponto de operação congelado em {op['criado_em']} (T = {op['T']:.3f})")
    t0 = now()
    te = AD.parts()["test"]
    m = A.margins_on(te["cache_path"], dirs, DEV)
    tp = te[["patientId", "nih_patient", "view", "age", "sex", "class", "primary_label",
             "n_boxes", "adulto"]].copy()
    for j, s in enumerate(E.SEEDS):
        tp[f"adulto_s{s}"] = m[:, j]
    tp.to_csv(AD.TEST_PREDS, index=False, float_format="%.6f")
    log(f"teste_novo lido: {len(tp)} imagens")
    # Grad-CAM nas imagens adultas da tarefa principal (descritivo)
    g = te[te["adulto"].astype(bool) & te["primary_label"].notna()].reset_index(drop=True)
    x = torch.stack([D.XrayDataset(g["cache_path"], np.zeros(len(g), int))[i][0]
                     for i in range(len(g))])
    out = {"patientId": g["patientId"].to_numpy(), "y": g["primary_label"].to_numpy().astype(int),
           "view": g["view"].to_numpy()}
    for s, d in zip(E.SEEDS, dirs, strict=True):
        model, _ = load_checkpoint(d / "best.pt", "cuda")
        cam, mg = G.gradcam(model, AD.ARCH, x)
        out[f"massa_s{s}"] = G.to_mass(cam).astype(np.float32)
        out[f"margem_s{s}"] = mg
        del model
        torch.cuda.empty_cache()
        log(f"Grad-CAM s{s}: {len(x)} imagens")
    X.OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DIR / "rsna_ext" / "gradcam_adulto.npz", **out)
    (METRICS_DIR / "13e_teste_manifesto.json").write_text(json.dumps(
        {"inicio": t0, "fim": now(), "teste_novo": len(tp), "gradcam": len(g)}, indent=2),
        encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["5.9b", "5.9c"], required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    rc = stage_b(log) if a.etapa == "5.9b" else stage_c(log)
    log("concluído" if rc == 0 else "interrompido")
    return rc


if __name__ == "__main__":
    sys.exit(main())
