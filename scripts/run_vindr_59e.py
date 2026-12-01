"""Etapa 5.9e: adaptação do módulo pediátrico ao VinDr-PCXR, em três fases.

1. ``--fase preparo`` (sem modelo): grava os critérios (pré-registro); divide o treino oficial do
   VinDr em treino/validação só pelos rótulos; lê os cabeçalhos; gera o cache 256 px (janela por
   percentis, a principal da 5.9d); procura duplicatas pHash entre o treino e o teste do VinDr.
2. ``--fase treino``: 2 braços × 3 sementes (`vindr`, `kermany_vindr`).
3. ``--fase teste``: temperatura, limiar e escolha só com a validação do VinDr, congelados em
   JSON; depois, leitura única do teste do VinDr e da metade B do Kermany para os dois braços;
   Grad-CAM do escolhido; manifesto. Recusa rodar de novo se as predições já existem.

Uso:
    python scripts/run_vindr_59e.py --fase preparo
    python scripts/run_vindr_59e.py --fase treino
    python scripts/run_vindr_59e.py --fase teste

A análise está em notebooks/13g_img_vindr_adaptacao.ipynb.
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
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from tcc_diag.vision import adaptation as A
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import preprocess as P
from tcc_diag.vision import vindr as VD
from tcc_diag.vision import vindr_adapt as VA
from tcc_diag.vision.train import load_checkpoint


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def cache_one(path, image_id: str) -> dict:
    w = VD.PRIMARY_WINDOW
    small = P.resize_square(VD.read_vindr(path, w))
    dst = D.CACHE_DIR / VD.cache_path(image_id, w)
    dst.parent.mkdir(parents=True, exist_ok=True)
    P.write_png(dst, small)
    if not np.array_equal(P.read_png(dst), small):
        raise OSError(f"PNG relido difere do gravado: {dst}")
    return {"image_id": image_id, f"cache_{w}": VD.cache_path(image_id, w),
            "phash": f"{VA.phash(small):016x}"}


def test_phash(p: str) -> str:
    return f"{VA.phash(P.read_png(D.CACHE_DIR / p)):016x}"


def prepare(log) -> int:
    crit = V.freeze_document(VA.CRITERIA_FILE, VA.CRITERIA)
    log(f"critérios pré-registrados em {crit['criado_em']}")
    L = VA.split_train(VD.label_table(VA.TRAIN_LABELS))
    VA.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    L[["image_id", "group", "y", "part"]].to_csv(VA.SPLIT_FILE, index=False)
    log(f"divisão pelos rótulos: {L['part'].value_counts().to_dict()}")
    files = sorted(VA.TRAIN_DIR.glob("*.dicom"))
    if {f.stem for f in files} != set(L["image_id"]):
        log(f"ERRO: {len(files)} DICOMs no treino; os rótulos têm {len(L)}. Termine o download.")
        return 1
    H = pd.DataFrame(Parallel(n_jobs=8)(delayed(VD.header)(f) for f in files))
    C = pd.DataFrame(Parallel(n_jobs=8, batch_size=8)(delayed(cache_one)(f, f.stem) for f in files))
    T = L.merge(H, on="image_id").merge(C, on="image_id")
    T["age_band"] = VD.age_band(T["age"])
    T.to_csv(VA.TRAIN_TABLE, index=False)
    log(f"cache e tabela do treino: {len(T)} imagens")

    test = VD.table()
    th = Parallel(n_jobs=8)(delayed(test_phash)(p) for p in test["cache_percentil"])
    hT = [int(h, 16) for h in T["phash"]]
    pairs = VA.cross_pairs(hT, [int(h, 16) for h in th], max_dist=4)
    pairs["treino"] = T["image_id"].to_numpy()[pairs["i"]] if len(pairs) else []
    pairs["teste"] = test["image_id"].to_numpy()[pairs["j"]] if len(pairs) else []
    pairs["tipo"] = "treino_oficial x teste"
    pop = VD.in_population(T)
    test_pop = VD.in_population(test)
    dup_test_pop = int(len(set(pairs["j"]) & set(np.flatnonzero(test_pop)))) if len(pairs) else 0
    # dentro do treino oficial: parte treino × parte validação (a divisão é por imagem)
    itr = np.flatnonzero(pop & (T["part"] == "treino").to_numpy())
    iva = np.flatnonzero(pop & (T["part"] == "validacao").to_numpy())
    tv = VA.cross_pairs([hT[k] for k in itr], [hT[k] for k in iva], max_dist=4)
    if len(tv):
        tv = pd.DataFrame({"i": itr[tv["i"]], "j": iva[tv["j"]], "dist": tv["dist"],
                           "treino": T["image_id"].to_numpy()[itr[tv["i"]]],
                           "teste": T["image_id"].to_numpy()[iva[tv["j"]]],
                           "tipo": "treino x validacao"})
    info = {"criado_em": now(), "n_treino_oficial": len(T),
            "partes_na_populacao": T.loc[pop, "part"].value_counts().to_dict(),
            "positivos_por_parte": T.loc[pop].groupby("part")["y"].sum().astype(int).to_dict(),
            "excluidas_idade_18_ou_mais": int((T["y"].notna() & (T["age"] >= 18)).sum()),
            "faixas_na_populacao": T.loc[pop, "age_band"].value_counts().to_dict(),
            "fotometria": T["photometric"].value_counts().to_dict(),
            "sintaxe": T["syntax"].value_counts().to_dict(),
            "duplicatas_phash_treino_teste_dist_le_4": int(len(pairs)),
            "duplicatas_exatas_dist_0": int((pairs["dist"] == 0).sum()) if len(pairs) else 0,
            "imagens_do_teste_com_duplicata": int(pairs["j"].nunique()) if len(pairs) else 0,
            "imagens_do_teste_populacao_com_duplicata": dup_test_pop,
            "n_teste_populacao": int(test_pop.sum()),
            "analise_sem_duplicatas_e_principal": bool(
                VA.dup_analysis_is_primary(dup_test_pop, int(test_pop.sum()))),
            "duplicatas_treino_validacao_dist_le_4": int(len(tv)),
            "imagens_da_validacao_com_duplicata": int(tv["j"].nunique()) if len(tv) else 0}
    allp = pd.concat([p for p in (pairs, tv) if len(p)], ignore_index=True) if len(pairs) + len(
        tv) else None
    if allp is not None:
        allp.to_csv(VA.PREP_FILE.with_name("13g_duplicatas_phash.csv"), index=False)
    VA.PREP_FILE.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"preparo: {info}")
    return 0


def train(log) -> int:
    V.freeze_document(VA.CRITERIA_FILE, VA.CRITERIA)  # recusa se o código mudou
    done = VA.run_all(log=log)
    return 0 if len(done) == len(VA.grid()) else 1


def val_ensemble(dirs) -> pd.DataFrame:
    vs = [pd.read_csv(d / "val_preds.csv") for d in dirs]
    out = vs[0][["image_id", "y"]].copy()
    out["margin"] = np.mean([v["margin"].to_numpy() for v in vs], axis=0)
    return out


def read_test(log) -> int:
    crit = V.freeze_document(VA.CRITERIA_FILE, VA.CRITERIA)
    if VA.TEST_PREDS.exists():
        log(f"{VA.TEST_PREDS.name} já existe: o teste só é lido uma vez")
        return 1
    dirs = VA.model_dirs()
    if not all((d / "best.pt").is_file() for ds in dirs.values() for d in ds):
        log("ERRO: treinos incompletos")
        return 1
    op: dict = {}
    for arm, ds in dirs.items():
        v = val_ensemble(ds)
        op[arm] = {"T": V.fit_temperature(v["margin"], v["y"]),
                   "thr_principal": A.sens_threshold(v["margin"], v["y"], VA.SENS_TARGET),
                   "thr_secundario": 0.0, "auc_val": float(roc_auc_score(v["y"], v["margin"])),
                   "n_val": len(v)}
    chosen = VA.choose({a: op[a]["auc_val"] for a in VA.ARMS})
    op["escolha"] = {"escolhido": chosen, "auc_val": {a: op[a]["auc_val"] for a in VA.ARMS}}
    op = V.freeze_document(VA.OP_FILE, op)
    log(f"pontos de operação e escolha ({chosen}) congelados em {op['criado_em']}")

    dev = torch.device("cuda")
    t0 = now()
    T = VD.table()
    out = T[["image_id", "group", "y", "age", "age_band"]].copy()
    for arm, ds in dirs.items():
        m = A.margins_on(T["cache_percentil"], ds, dev)
        for j, s in enumerate(E.SEEDS):
            out[f"{arm}_s{s}"] = m[:, j]
    out.to_csv(VA.TEST_PREDS, index=False, float_format="%.6f")
    log(f"teste do VinDr lido: {len(out)} imagens")
    K = A.ab_table()
    B = K[K["ab_part"] == "B"].reset_index(drop=True)
    bp = B[["relpath", "patient_key", "group", "subtype", "y"]].copy()
    for arm, ds in dirs.items():
        m = A.margins_on(B["cache_path"], ds, dev)
        for j, s in enumerate(E.SEEDS):
            bp[f"{arm}_s{s}"] = m[:, j]
    bp.to_csv(VA.B_PREDS, index=False, float_format="%.6f")
    log(f"metade B do Kermany lida: {len(bp)} imagens")

    ann = pd.read_csv(VD.ANNOTATIONS)
    g = T[VD.in_population(T) & (T["y"] == 1)].reset_index(drop=True)
    masks = VD.box_masks(g, ann)
    keep = masks.reshape(len(g), -1).any(1)
    g, masks = g[keep].reset_index(drop=True), masks[keep]
    ds_ = VD.dataset(g)
    x = torch.stack([ds_[i][0] for i in range(len(g))])
    cams = {"image_id": g["image_id"].to_numpy(), "masks": masks}
    for s, d in zip(E.SEEDS, dirs[chosen], strict=True):
        model, _ = load_checkpoint(d / "best.pt", "cuda")
        cam, mg = G.gradcam(model, A.ARCH, x)
        cams[f"massa_s{s}"] = G.to_mass(cam).astype(np.float32)
        cams[f"margem_s{s}"] = mg
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(VA.GRADCAM_FILE, **cams)
    log(f"Grad-CAM do escolhido ({chosen}): {len(g)} pneumonias")
    VA.MANIFEST.write_text(json.dumps(
        {"criterios_criado_em": crit["criado_em"], "pontos_operacao_criado_em": op["criado_em"],
         "inicio": t0, "fim": now(), "vindr_teste": len(out), "kermany_B": len(bp),
         "gradcam": len(g), "predicoes_vindr_sha256": V.file_sha256(VA.TEST_PREDS),
         "predicoes_b_sha256": V.file_sha256(VA.B_PREDS)}, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=["preparo", "treino", "teste"], required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    rc = {"preparo": prepare, "treino": train, "teste": read_test}[a.fase](log)
    log("concluído" if rc == 0 else "interrompido")
    return rc


if __name__ == "__main__":
    sys.exit(main())
