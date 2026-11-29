"""Executa a ablação da etapa 5.2 (20 treinos da EfficientNet-B0; ~2–2,5 h na RTX 3050).

Uso:
    python scripts/run_xray_ablation.py           # pula as execuções já completas
    python scripts/run_xray_ablation.py --force   # refaz tudo

Cada execução grava em models/xray/runs/52_ablacao/<estratégia>_<contraste>_s<semente>/:
history.csv, best.pt, val_preds.csv, run.json, rsna_ftval_preds.csv e post.json. Uma
interrupção perde só a execução em andamento. A análise está em notebooks/09b_img_ablacao.ipynb.
"""

from __future__ import annotations

import argparse
import sys
import time

from tcc_diag.vision.ablation import grid, run_all


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="refaz as execuções já completas")
    args = ap.parse_args()
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    done = run_all(force=args.force, log=log)
    log(f"{len(done)}/{len(grid())} execuções completas")
    return 0 if len(done) == len(grid()) else 1


if __name__ == "__main__":
    sys.exit(main())
