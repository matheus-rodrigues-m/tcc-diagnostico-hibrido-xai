"""Executa (ou confere no cache) a CV aninhada e a sentinela dos modelos tabulares.

Uso:
    python scripts/run_tab_nested_cv.py                    # todos os modelos + sentinelas
    python scripts/run_tab_nested_cv.py --models svm lgbm  # só alguns
    python scripts/run_tab_nested_cv.py --no-sentinel
    python scripts/run_tab_nested_cv.py --force            # ignora o cache

Os resultados vão para reports/metrics/ (tab_folds_/tab_oof_/tab_meta_<modelo>, tab_sentinela_*).
Cada modelo é gravado assim que termina: uma interrupção perde só o modelo em andamento.

Dummy e LR já foram executados no notebook 03 (etapa 2.1), sem metadados de cache. Se os arquivos
existirem sem metadados, o script refaz a CV e só grava os metadados se o resultado for IDÊNTICO
ao salvo (hiperparâmetros, métricas e cada probabilidade), o que é uma prova de reprodutibilidade.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import pandas as pd

from tcc_diag.paths import METRICS_DIR
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.models import SPECS
from tcc_diag.tabular.nested_cv import outer_splits, run_or_load, sentinel_or_load
from tcc_diag.tabular.preprocessing import make_xy

# do mais barato ao mais caro; modelos reduzidos (etapa 2.5b) no fim
ORDER = ["dummy", "lr", "svm", "lgbm", "xgb", "cat", "rf", "lr_red", "cat_red"]
SENTINEL = {"n_permutations": 5, "n_trials": 20}  # LR já tem a sentinela 10 × 50 (notebook 03)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--no-sentinel", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)

    X, y = make_xy(load_cleveland_raw())
    splits = outer_splits(y)
    models = [m for m in ORDER if m in args.models]

    for name in models:
        spec = SPECS[name]
        legacy = (METRICS_DIR / f"tab_folds_{name}.csv").is_file() and not (
            METRICS_DIR / f"tab_meta_{name}.json"
        ).is_file()
        t0 = time.perf_counter()
        if legacy and not args.force:
            # refaz numa pasta temporária e compara com o arquivo da etapa 2.1
            tmp = METRICS_DIR / "_verify"
            res, _ = run_or_load(spec, X, y, splits, tmp, n_jobs=args.n_jobs, force=True)
            saved_f = pd.read_csv(METRICS_DIR / f"tab_folds_{name}.csv")
            saved_o = pd.read_csv(METRICS_DIR / f"tab_oof_{name}.csv")
            new_f = pd.read_csv(tmp / f"tab_folds_{name}.csv")
            new_o = pd.read_csv(tmp / f"tab_oof_{name}.csv")
            cols = [c for c in saved_f.columns if c != "seconds"]
            same = saved_f[cols].equals(new_f[cols]) and saved_o.equals(new_o)
            print(f"[{name}] reexecução idêntica ao notebook 03: {same}", flush=True)
            if not same:
                print(f"[{name}] DIVERGÊNCIA: arquivos novos mantidos em {tmp}", flush=True)
                return 1
            for f in (f"tab_folds_{name}.csv", f"tab_oof_{name}.csv", f"tab_meta_{name}.json"):
                os.replace(tmp / f, METRICS_DIR / f)
            tmp.rmdir()
            cached = False
        else:
            res, cached = run_or_load(
                spec, X, y, splits, METRICS_DIR, n_jobs=args.n_jobs, force=args.force
            )
        s = res.summary()
        print(
            f"[{name}] AUC {s['auc_mean']:.3f} ± {s['auc_sd']:.3f} | "
            f"{'cache' if cached else f'{time.perf_counter() - t0:.0f} s'}",
            flush=True,
        )

    if not args.no_sentinel:
        for name in models:
            if name in ("dummy", "lr"):
                continue  # Dummy não aprende; LR tem a sentinela completa no notebook 03
            t0 = time.perf_counter()
            sent, cached = sentinel_or_load(
                SPECS[name], X, y, METRICS_DIR, n_jobs=args.n_jobs, force=args.force, **SENTINEL
            )
            g = sent.groupby("permutation")[["auc", "inner_auc"]].mean()
            print(
                f"[{name}] sentinela: externa {g['auc'].mean():.3f}, interna "
                f"{g['inner_auc'].mean():.3f} | "
                f"{'cache' if cached else f'{time.perf_counter() - t0:.0f} s'}",
                flush=True,
            )
    print("concluído", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
