"""Executa o experimento principal da etapa 5.3 (3 arquiteturas × 3 sementes).

Uso:
    python scripts/run_xray_main.py            # pula as execuções completas; copia 2 da ablação
    python scripts/run_xray_main.py --force    # refaz tudo
    python scripts/run_xray_main.py --no-reuse # treina também as 2 execuções da ablação

Saídas em models/xray/runs/53_principal/<arquitetura>_s<semente>/ (as mesmas da ablação, mais
origin.json). A análise está em notebooks/10_img_transfer_learning_principal.ipynb.
"""

from __future__ import annotations

import argparse
import sys
import time

from tcc_diag.vision.experiment import grid, run_all


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="refaz as execuções já completas")
    ap.add_argument("--no-reuse", action="store_true", help="não copia execuções da ablação")
    args = ap.parse_args()
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    done = run_all(force=args.force, reuse=not args.no_reuse, log=log)
    log(f"{len(done)}/{len(grid())} execuções completas")
    return 0 if len(done) == len(grid()) else 1


if __name__ == "__main__":
    sys.exit(main())
