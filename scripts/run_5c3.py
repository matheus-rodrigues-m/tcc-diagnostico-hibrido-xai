"""Fase 5C.1c / 5C.3: teste final da Fase 5C (ver `tcc_diag.vision.final_test`).

Fases:
    python scripts/run_5c3.py --fase criterios  # 5C.1c: limiar do Kermany e pré-registro

A fase `criterios` só lê a validação do Kermany (para o limiar de 90% de sensibilidade do
`lj_kermany`) e o SHA-256 dos arquivos de predição dos comparadores. Nenhum teste é lido.
"""

from __future__ import annotations

import argparse
from datetime import datetime

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import METRICS_DIR, TABLES_DIR
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import final_test as FT
from tcc_diag.vision import hospital_shift as HS
from tcc_diag.vision import lung_crop as LC
from tcc_diag.vision import pooled_probe as PP

COMPARATOR_FILES = {
    "coorte_54c_vindr (5.9d)": TABLES_DIR / "13f_vindr_predicoes.csv",
    "coorte_54c_metade_b (5.9b)": TABLES_DIR / "13d_b_predicoes.csv",
    "kermany_vindr_vindr (5.9e)": TABLES_DIR / "13g_vindr_teste_predicoes.csv",
    "duplicatas_vindr (5.9e)": METRICS_DIR / "13g_duplicatas_phash.csv",
}


def kermany_threshold(log) -> tuple[float, dict]:
    """Limiar de 90% de sensibilidade do `lj_kermany` na validação do Kermany."""
    arrays, doc = PP.load_probe(PP.K_ONLY)
    df = HS.loho_sets()["k_validacao"]
    stats = pd.read_csv(LC.STATS_FILE)
    st = stats[stats["conjunto"] == "k_validacao"].set_index("cache_path").loc[df["cache_path"]]
    boxes = LC.boxes_for(st.reset_index(), mode="justo")
    paths, y = df["cache_path"].to_numpy(), df["y"].to_numpy()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = HS.xrv_outputs(paths, dev, dataset=LC.CropDataset(paths, y, boxes))[1]
    m = PP.margin(arrays, feats)
    t = PP.sens_threshold(y, m)
    op = PP.operating_point(y, m, t)
    log(f"lj_kermany na validação do Kermany: limiar {t:.4f}, sensibilidade "
        f"{op['sensibilidade']:.3f}, especificidade {op['especificidade']:.3f}")
    return t, {"n": int(len(y)), "positivos": int(y.sum()), "ponto": op,
               "auc": float(roc_auc_score(y, m))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", required=True, choices=["criterios"])
    ap.parse_args()  # por enquanto, só a fase de critérios

    def log(msg: str) -> None:
        print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)

    if not PP.SUMMARY_E.exists():
        raise SystemExit("rode antes a 5C.2e (scripts/run_5c2.py --fase final_treinar)")
    t, info = kermany_threshold(log)
    art = {n: PP.load_probe(n)[1]["sha256"] for n in (PP.K_ONLY, PP.FINAL)}
    comp = {k: CP.sha256(p) for k, p in COMPARATOR_FILES.items()}
    crit = V.freeze_document(FT.CRITERIA_FILE, FT.criteria(
        kermany_threshold=t, artifacts=art, comparators=comp) | {"limiar_do_kermany_info": info})
    log(f"teste final pré-registrado em {crit['criado_em']} ({FT.CRITERIA_FILE.name})")


if __name__ == "__main__":
    main()
