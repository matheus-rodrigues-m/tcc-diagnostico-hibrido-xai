"""Etapa 5.7: replicação do vazamento nas imagens, em fases nesta ordem.

1. **Pré-registro** das hipóteses (`reports/metrics/13b_criterios_vazamento.json`).
2. **Treinos:** EfficientNet-B0 × 3 variantes com vazamento × 3 sementes
   (`models/xray/runs/57_vazamento/`).
3. **Predições:** no teste de cada variante (`13b_predicoes.csv`) e no teste do RSNA
   (`13b_rsna_predicoes.csv`).

Uso:
    python scripts/run_xray_leakage.py              # etapa 5.7 (3 variantes)
    python scripts/run_xray_leakage.py --controle   # etapa 5.7b (controle misturado_paciente)

A análise está em notebooks/13b_img_replicacao_vazamento.ipynb.
"""

from __future__ import annotations

import argparse
import sys
import time

from tcc_diag.vision import evaluation as V
from tcc_diag.vision import leakage as L


def main() -> int:
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--controle", action="store_true", help="etapa 5.7b")
    a = ap.parse_args()
    if a.controle:
        crit = V.freeze_document(L.CONTROL_CRITERIA_FILE, L.CONTROL_CRITERIA)
        variants, files = L.CONTROLS, {"preds_file": L.CONTROL_PREDS_FILE,
                                       "rsna_file": L.CONTROL_RSNA_FILE}
    else:
        crit = V.freeze_document(L.CRITERIA_FILE, L.CRITERIA)
        variants, files = L.VARIANTS, {}
    log(f"hipóteses pré-registradas em {crit['criado_em']}")
    done = L.run_all(variants, log=log)
    if len(done) != len(L.grid(variants)):
        return 1
    L.predict_all(variants, log=log, **files)
    log("concluído")
    return 0


if __name__ == "__main__":
    sys.exit(main())
