"""Etapa 5.9d: teste pediátrico externo no VinDr-PCXR, em duas fases.

1. ``--fase preparo`` (sem modelo): grava os critérios (pré-registro), lê os cabeçalhos, junta os
   rótulos e gera o cache 256 px nas duas janelas (percentil = principal; cabeçalho =
   sensibilidade). Nenhuma predição.
2. ``--fase teste`` (leitura única): margens de todos os modelos nas 1.397 imagens, nas duas
   janelas; Grad-CAM do módulo pediátrico nas pneumonias com caixas de opacidade; manifesto com
   o horário da leitura. Recusa rodar de novo se as predições já existem.

Uso:
    python scripts/run_vindr_59d.py --fase preparo
    python scripts/run_vindr_59d.py --fase teste

A análise está em notebooks/13f_img_vindr_pcxr_externo.ipynb.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import preprocess as P
from tcc_diag.vision import vindr as VD
from tcc_diag.vision.train import load_checkpoint

PREP_FILE = METRICS_DIR / "13f_vindr_preparo.json"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def cache_one(path, image_id: str) -> dict:
    out = {"image_id": image_id}
    for w in VD.WINDOWS:
        small = P.resize_square(VD.read_vindr(path, w))
        dst = D.CACHE_DIR / VD.cache_path(image_id, w)
        dst.parent.mkdir(parents=True, exist_ok=True)
        P.write_png(dst, small)
        if not np.array_equal(P.read_png(dst), small):
            raise OSError(f"PNG relido difere do gravado: {dst}")
        out[f"cache_{w}"] = VD.cache_path(image_id, w)
        out[f"sha_{w}"] = hashlib.sha256(small.tobytes()).hexdigest()
    return out


def prepare(log) -> int:
    crit = V.freeze_document(VD.CRITERIA_FILE, VD.CRITERIA)
    log(f"critérios pré-registrados em {crit['criado_em']}")
    files = sorted(VD.TEST_DIR.glob("*.dicom"))
    H = pd.DataFrame(Parallel(n_jobs=8)(delayed(VD.header)(f) for f in files))
    L = VD.label_table()
    if set(H["image_id"]) != set(L["image_id"]):
        log("ERRO: imagens e rótulos não coincidem")
        return 1
    C = pd.DataFrame(Parallel(n_jobs=8, batch_size=8)(
        delayed(cache_one)(f, f.stem) for f in files))
    log(f"cache gerado: {len(C)} imagens × {len(VD.WINDOWS)} janelas")
    T = L.merge(H, on="image_id").merge(C, on="image_id")
    T["age_band"] = VD.age_band(T["age"])
    T.to_csv(VD.TABLE, index=False)
    pop = VD.in_population(T)
    info = {"criado_em": now(), "n": len(T), "populacao_principal": int(pop.sum()),
            "positivos": int(T.loc[pop, "y"].sum()), "negativos": int((T.loc[pop, "y"] == 0).sum()),
            "grupos": T["group"].value_counts().to_dict(),
            "faixas_na_populacao": T.loc[pop, "age_band"].value_counts().to_dict(),
            "sintaxes": T["syntax"].value_counts().to_dict()}
    PREP_FILE.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"tabela: {VD.TABLE.name}; população principal {info['populacao_principal']} "
        f"({info['positivos']} pneumonias, {info['negativos']} sem achados)")
    return 0


def read_test(log) -> int:
    crit = V.freeze_document(VD.CRITERIA_FILE, VD.CRITERIA)  # recusa se o código mudou
    if VD.PREDS.exists():
        log(f"{VD.PREDS.name} já existe: o teste só é lido uma vez")
        return 1
    dev = torch.device("cuda")
    T = VD.table()
    M = VD.models()
    t0 = now()
    out = T[["image_id", "group", "y", "age", "age_band", "sex"]].copy()
    for name, m in M.items():
        for w in VD.WINDOWS:
            mg = A.margins_on(T[f"cache_{w}"], m["dirs"], dev)
            for j, s in enumerate(E.SEEDS):
                out[f"{name}_{w}_s{s}"] = mg[:, j]
        log(f"{name}: margens nas duas janelas")
    out.to_csv(VD.PREDS, index=False, float_format="%.6f")
    log(f"predições gravadas: {VD.PREDS.name} ({len(out)} imagens)")

    ann = pd.read_csv(VD.ANNOTATIONS)
    g = T[VD.in_population(T) & (T["y"] == 1)].reset_index(drop=True)
    masks = VD.box_masks(g, ann)
    keep = masks.reshape(len(g), -1).any(1)
    g, masks = g[keep].reset_index(drop=True), masks[keep]
    ds = VD.dataset(g)
    x = torch.stack([ds[i][0] for i in range(len(g))])
    cams = {"image_id": g["image_id"].to_numpy(), "masks": masks}
    for s, d in zip(E.SEEDS, M[VD.PRINCIPAL]["dirs"], strict=True):
        model, _ = load_checkpoint(d / "best.pt", "cuda")
        cam, mg = G.gradcam(model, A.ARCH, x)
        cams[f"massa_s{s}"] = G.to_mass(cam).astype(np.float32)
        cams[f"margem_s{s}"] = mg
        del model
        torch.cuda.empty_cache()
    VD.GRADCAM_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(VD.GRADCAM_FILE, **cams)
    log(f"Grad-CAM do principal: {len(g)} pneumonias com caixas de opacidade")
    VD.MANIFEST.write_text(json.dumps(
        {"criterios_criado_em": crit["criado_em"], "inicio": t0, "fim": now(), "n": len(out),
         "gradcam": len(g), "predicoes_sha256": V.file_sha256(VD.PREDS)}, indent=2),
        encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=["preparo", "teste"], required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    rc = prepare(log) if a.fase == "preparo" else read_test(log)
    log("concluído" if rc == 0 else "interrompido")
    return rc


if __name__ == "__main__":
    sys.exit(main())
