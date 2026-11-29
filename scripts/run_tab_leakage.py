"""Executa (ou confere no cache) os cinco experimentos de replicação do vazamento (etapa 2.6).

Uso:
    python scripts/run_tab_leakage.py            # todos
    python scripts/run_tab_leakage.py --force    # ignora o cache

Resultados em reports/metrics/leak_<experimento>.csv (+ _meta.json com a assinatura do código de
`src/tcc_diag/tabular/leakage.py` e os parâmetros). O notebook 04b só lê esses arquivos.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

from tcc_diag.paths import METRICS_DIR, RAW_DIR
from tcc_diag.tabular import leakage as L
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.models import SPECS
from tcc_diag.tabular.preprocessing import make_xy

SEEDS = list(range(30))
SEEDS_SPLIT = list(range(200))
# (a): 50 tentativas como na CV aninhada; RF com 20 (busca de 2 dimensões já convergida na 20ª,
# etapa 2.2) por custo. Menos tentativas = menos otimismo: o vazamento medido é conservador.
TRIALS_A = {"lr": 50, "xgb": 50, "rf": 20}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    X, y = make_xy(load_cleveland_raw())
    nj = args.n_jobs

    def run(name, fn, params):
        t0 = time.perf_counter()
        df, cached = L.cached(name, METRICS_DIR, fn, params=params, force=args.force)
        took = "cache" if cached else f"{time.perf_counter() - t0:.0f} s"
        print(f"[{name}] {len(df)} linhas | {took}", flush=True)

    run(
        "e_split_unico",
        lambda: L.exp_single_split(X, y, SEEDS_SPLIT, n_jobs=nj),
        {"seeds": len(SEEDS_SPLIT)},
    )
    Xk, yk = L.load_kaggle_as_cleveland(RAW_DIR / "heart_kaggle" / "heart.csv")
    run("d_duplicatas", lambda: L.exp_duplicates(Xk, yk, SEEDS, n_jobs=nj), {"seeds": len(SEEDS)})
    run("b_smote", lambda: L.exp_smote(X, y, SEEDS, n_jobs=nj), {"seeds": len(SEEDS)})
    run("c_selecao", lambda: L.exp_selection(X, y, SEEDS, n_jobs=nj), {"seeds": len(SEEDS)})
    for m in ("lr", "xgb", "rf"):
        run(
            f"a_nao_aninhada_{m}",
            lambda m=m: L.exp_non_nested(SPECS[m], X, y, SEEDS, n_trials=TRIALS_A[m], n_jobs=nj),
            {"seeds": len(SEEDS), "n_trials": TRIALS_A[m], "spec": m},
        )
    print("concluído", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
