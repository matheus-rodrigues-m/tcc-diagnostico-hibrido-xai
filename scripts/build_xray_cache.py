"""Gera o cache de radiografias em 256×256 (etapa 4.3).

Para cada imagem: leitura em tons de cinza → redimensionamento por área para 256×256 → PNG sem
perdas em data/processed/xray_256/{kermany,rsna}/. O contraste (HE/CLAHE) NÃO é gravado: é aplicado
na leitura (`preprocess.apply_contrast`), para a ablação da etapa 5.2 usar o mesmo cache.

Também calcula, na mesma passada, medidas de intensidade e de textura fina na imagem ORIGINAL e na
de 256 px. Elas servem para medir o atalho de compressão (etapa 4.3).

Saídas:
- data/processed/xray_256/manifest_{kermany,rsna}.csv (não versionado)
- data/processed/xray_256/rsna_boxes_256.csv: caixas do RSNA na escala de 256 px
- reports/metrics/xray_cache_resumo.json (versionado)

Uso:  python scripts/build_xray_cache.py [--n-jobs 10]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tcc_diag.paths import INTERIM_DIR, KERMANY_RAW_DIR, METRICS_DIR, PROCESSED_DIR, RSNA_RAW_DIR
from tcc_diag.vision import io as V
from tcc_diag.vision import preprocess as P

CACHE_DIR = PROCESSED_DIR / "xray_256"


def process(read, src, dst) -> dict:
    img = V.read_kermany(src) if read == "kermany" else V.read_rsna(src)
    small = P.resize_square(img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    P.write_png(dst, small)
    back = P.read_png(dst)
    if not np.array_equal(back, small):
        raise OSError(f"PNG relido difere do gravado: {dst}")
    out = {
        "cache_pixels_sha256": hashlib.sha256(small.tobytes()).hexdigest(),
        "orig_h": img.shape[0],
        "orig_w": img.shape[1],
    }
    out.update(
        {f"orig_{k}": v for k, v in {**V.image_stats(img), **P.texture_features(img)}.items()}
    )
    out.update(
        {f"c256_{k}": v for k, v in {**V.image_stats(small), **P.texture_features(small)}.items()}
    )
    return out


def build(name: str, keys: list[str], srcs: list, dsts: list, n_jobs: int) -> pd.DataFrame:
    t = time.time()
    rows = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(process)(name, s, d) for s, d in zip(srcs, dsts, strict=True)
    )
    df = pd.DataFrame(rows)
    df.insert(0, "cache_path", [str(d.relative_to(CACHE_DIR)).replace("\\", "/") for d in dsts])
    df.insert(0, "key", keys)
    print(f"{name}: {len(df)} imagens em {time.time() - t:.0f} s")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=10)
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    k = pd.read_csv(INTERIM_DIR / "kermany_inventory.csv")
    km = build(
        "kermany",
        list(k["relpath"]),
        [KERMANY_RAW_DIR / r for r in k["relpath"]],
        [CACHE_DIR / "kermany" / (r.rsplit(".", 1)[0] + ".png") for r in k["relpath"]],
        args.n_jobs,
    )
    km.to_csv(CACHE_DIR / "manifest_kermany.csv", index=False)

    r = pd.read_csv(INTERIM_DIR / "rsna_inventory.csv")
    img_dir = RSNA_RAW_DIR / "stage_2_train_images"
    rm = build(
        "rsna",
        list(r["patientId"]),
        [img_dir / f"{p}.dcm" for p in r["patientId"]],
        [CACHE_DIR / "rsna" / f"{p}.png" for p in r["patientId"]],
        args.n_jobs,
    )
    rm.to_csv(CACHE_DIR / "manifest_rsna.csv", index=False)

    boxes = pd.read_csv(RSNA_RAW_DIR / "stage_2_train_labels.csv").dropna(subset=["x"])
    scale = P.CACHE_SIZE / 1024
    for c in ("x", "y", "width", "height"):
        boxes[c] = boxes[c] * scale
    boxes.to_csv(CACHE_DIR / "rsna_boxes_256.csv", index=False)

    agg = hashlib.sha256()
    for h in list(km["cache_pixels_sha256"]) + list(rm["cache_pixels_sha256"]):
        agg.update(h.encode())
    summary = {
        "size": P.CACHE_SIZE,
        "interpolation": "cv2.INTER_AREA",
        "format": "PNG (sem perdas)",
        "opencv": cv2.__version__,
        "n_kermany": len(km),
        "n_rsna": len(rm),
        "n_boxes": len(boxes),
        "pixels_sha256_aggregate": agg.hexdigest(),
    }
    (METRICS_DIR / "xray_cache_resumo.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
