"""Etapa 5.5: Grad-CAM das redes da 5.3, em fases nesta ordem.

1. **Pré-registro** dos critérios (`reports/metrics/12_criterios_gradcam.json`).
2. **S1, teste de sanidade** por randomização em cascata (`reports/tables/12_sanidade_cascata.csv`).
   Se S1 falhar em alguma arquitetura, o script para: o Grad-CAM não seria confiável.
3. **Mapas** dos 9 modelos na validação e no teste (`data/processed/gradcam/cams_*.npz`).
4. **Oclusão** (referência, 3 sementes) num subconjunto do teste (`oclusao_teste.npz`).
5. **Intervenções** nas normais da validação (`intervencoes_val.npz`).

Uso:
    python scripts/run_xray_gradcam.py

A análise está em notebooks/12_img_gradcam.ipynb.
"""

from __future__ import annotations

import sys
import time

from tcc_diag.vision import evaluation as V
from tcc_diag.vision import gradcam_study as S


def main() -> int:
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:5.1f} min | {msg}", flush=True)

    crit = V.freeze_document(S.CRITERIA_FILE, S.CRITERIA)
    log(f"critérios pré-registrados em {crit['criado_em']}")
    table, _ = S.run_sanity(log=log)
    verdict = S.sanity_verdict(table)
    log(f"S1: {verdict[['spearman_mediana', 'S1']].to_dict('index')}")
    if not verdict["S1"].all():
        log("S1 falhou: o Grad-CAM não passa no teste de sanidade; análises interrompidas")
        return 2
    for split in ("val", "test"):
        S.compute_cams(split, log=log)
    S.run_occlusion(S.occlusion_subset(S.load_cams("test")), log=log)
    S.run_interventions(log=log)
    log("concluído")
    return 0


if __name__ == "__main__":
    sys.exit(main())
