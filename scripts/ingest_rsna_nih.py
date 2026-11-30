"""Etapa 5.9a: integração RSNA ↔ NIH (IDs de paciente reais e imagens rotuladas nunca usadas).

1. SHA-256 dos arquivos baixados da página do desafio (`data/raw/rsna_nih_2018/`).
2. Rótulos do grupo `Calculated` e concordância com o Kaggle nas 26.684 imagens.
3. Extração das imagens rotuladas que não estão no Kaggle (`novas_dicom/`), leitura dos metadados.
4. Conferência de pixels: amostra de imagens do Kaggle × as mesmas no .zip adjudicado.
5. Cache 256 px das imagens novas (mesmo pré-processamento da etapa 4.3).
6. Tabela `rsna_nih.csv`, divisão v2 por paciente real e caixas na escala do cache.

Uso:
    python scripts/ingest_rsna_nih.py

A análise está em notebooks/13c_img_rsna_nih_integracao.ipynb.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import pydicom
from joblib import Parallel, delayed

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import io as V
from tcc_diag.vision import preprocess as P
from tcc_diag.vision import rsna_nih as N

SUMMARY = METRICS_DIR / "13c_rsna_nih_ingestao.json"
N_PIXEL_CHECK = 200


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cache_one(src, dst) -> str:
    small = P.resize_square(V.read_rsna(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    P.write_png(dst, small)
    if not np.array_equal(P.read_png(dst), small):
        raise OSError(f"PNG relido difere do gravado: {dst}")
    return hashlib.sha256(small.tobytes()).hexdigest()


def main() -> int:
    t0 = time.perf_counter()

    def log(m):
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {m}", flush=True)

    out: dict = {"etapa": "5.9a"}
    out["arquivos"] = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                       for p in sorted(N.NIH_DIR.glob("*")) if p.is_file()}
    log("hashes dos arquivos")

    M = N.load_mapping()
    calc = N.calculated_annotations()
    lab = N.image_labels(calc)
    T0 = M.merge(lab, on="SOPInstanceUID", how="left")
    kag = set(pd.read_csv(N.KAGGLE_DIR / "stage_2_train_labels.csv")["patientId"])
    new = T0[~T0["patientId"].isin(kag) & T0["class"].notna()]
    log(f"{len(M)} imagens no mapa; {len(new)} novas rotuladas")

    members = N.zip_members()
    paths = N.extract(dict(zip(new["patientId"], new["SOPInstanceUID"], strict=True)), members)
    meta = pd.DataFrame(Parallel(n_jobs=8)(delayed(N.describe)(p) for p in paths))
    meta["patientId"] = new["patientId"].to_numpy()
    meta["sop_confere"] = meta["sop"] == new["SOPInstanceUID"].to_numpy()
    log(f"extraídas e lidas: {int(meta['readable'].sum())}/{len(meta)}")

    # conferência de pixels: Kaggle × .zip adjudicado
    rng = np.random.default_rng(N.SEED)
    old = T0[T0["patientId"].isin(kag)].iloc[rng.choice(len(kag), N_PIXEL_CHECK, replace=False)]
    same = []
    with zipfile.ZipFile(N.ZIP_ADJ) as z:
        for pid, sop in zip(old["patientId"], old["SOPInstanceUID"], strict=True):
            a = pydicom.dcmread(N.KAGGLE_DIR / "stage_2_train_images" / f"{pid}.dcm").pixel_array
            b = pydicom.dcmread(io.BytesIO(z.read(members[sop]))).pixel_array
            same.append(bool(a.shape == b.shape and np.array_equal(a, b)))
    out["pixels_iguais_amostra"] = {"n": len(same), "iguais": int(sum(same))}
    log(f"pixels iguais em {sum(same)}/{len(same)}")

    shas = Parallel(n_jobs=8)(delayed(cache_one)(p, N.CACHE_DIR / f"{p.stem}.png") for p in paths)
    meta["cache_pixels_sha256"] = shas
    log("cache 256 px das novas")

    T = N.build_table(meta)
    out["concordancia_kaggle"] = N.label_agreement(T)
    S = N.splits_v2(T)
    S.to_csv(N.SPLITS_V2, index=False)
    T.to_csv(N.TABLE, index=False)
    N.boxes_256(calc, M).to_csv(N.BOXES_V2, index=False)
    meta.to_csv(N.NIH_DIR / "novas_metadados.csv", index=False)
    out["novas"] = {"n": len(meta), "legiveis": int(meta["readable"].sum()),
                    "sop_confere": int(meta["sop_confere"].sum()),
                    "dimensoes": meta[["rows", "cols"]].value_counts().to_dict().__repr__()}
    out["split_v2"] = S["split_v2"].value_counts().to_dict()
    SUMMARY.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(f"concluído: {out['split_v2']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
