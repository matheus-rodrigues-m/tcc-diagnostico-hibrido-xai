"""Etapa 7.8b, segunda rodada: conferência EXPLORATÓRIA (depois do veredito; não o muda).

Pergunta: o detector dos blocos 3 e 4 reconhece o hospital ou o jeito de ler o arquivo? O caso de
teste R18 (a radiografia do R02 salva em PNG de 16 bits, lida pela janela de percentis 0,5–99,5)
saiu "fora do domínio", e o teste do VinDr também é lido por essa janela. Duas trocas separam os
efeitos, com o detector pediátrico instalado:

(a) mesmo hospital, outra leitura: Kermany metade B (312) convertida para 16 bits e lida pela
    janela de percentis, como a ferramenta lê um PNG de 16 bits;
(b) outro hospital, outra janela: teste do VinDr (1.073) lido pela janela do cabeçalho DICOM.

    python scripts/explore_domain_78b_r2.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from tcc_diag.paths import KERMANY_RAW_DIR, METRICS_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import data as D
from tcc_diag.vision import domain as DM
from tcc_diag.vision import prepare as PR
from tcc_diag.vision import vindr as VD
from tcc_diag.vision.io import read_kermany
from tcc_diag.vision.preprocess import read_png

OUT = METRICS_DIR / "78b_dominio_r2_exploratorio.json"
CHUNK = 128


def as_16bit_percentile(gray: np.ndarray) -> np.ndarray:
    """O que a ferramenta faz com um PNG de 16 bits (`prepare._read_pil`)."""
    a = gray.astype(np.uint16).astype(np.float64) * 256
    lo, hi = np.percentile(a, VD.PERCENTILES)
    return VD.to_uint8(a, lo=lo, hi=hi, monochrome1=False)


def scores(det, mod, smalls) -> np.ndarray:
    out = []
    for i in range(0, len(smalls), CHUNK):
        x = torch.stack([PR.to_tensor(s, mod.contrast) for s in smalls[i:i + CHUNK]])
        out.append(det.score(det.extract(mod.models, x, mod.device)))
    return np.concatenate(out)


def summary(det, s) -> dict:
    return {"n": len(s), "fracao_marcada": float(det.outside(s).mean()),
            "escore_mediana": float(np.median(s))}


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = AR.XrayModule.load("pediatrico", dev)
    det = DM.DomainDetector.load(AR.module_dir("pediatrico"))
    K = A.ab_table()
    kb = K[K[A.SPLIT_COL] == "test"]
    T = VD.table()
    T = T[VD.in_population(T)]

    rows = {}
    base = [read_png(D.CACHE_DIR / p) for p in kb["cache_path"]]
    rows["kermany_B_leitura_original"] = summary(det, scores(det, mod, base))
    pct = [PR.to_cache(as_16bit_percentile(read_kermany(KERMANY_RAW_DIR / r)))
           for r in kb["relpath"]]
    rows["kermany_B_16bits_janela_percentis"] = summary(det, scores(det, mod, pct))
    for w in VD.WINDOWS:
        sm = [read_png(D.CACHE_DIR / p) for p in T[f"cache_{w}"]]
        rows[f"vindr_teste_janela_{w}"] = summary(det, scores(det, mod, sm))
    for k, v in rows.items():
        print(k, v, flush=True)
    OUT.write_text(json.dumps({"etapa": "7.8b, segunda rodada",
                               "tipo": "exploratório, depois do veredito; não muda a ferramenta",
                               "detector": "pediátrico instalado (blocos 3 e 4)",
                               "limiar": det.threshold, "linhas": rows},
                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
