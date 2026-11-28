"""Validação cruzada aninhada para o Cleveland (etapa 2.1).

Laço externo (estimação): `RepeatedStratifiedKFold(10, 3, seed 42)` = 30 folds de teste. Kuhn &
Johnson (2013) recomendam a CV 10-fold repetida para amostras pequenas (p. 78) e usar as MESMAS
reamostras em todos os modelos, para permitir comparações pareadas (p. 79).

Laço interno (ajuste de hiperparâmetros): `StratifiedKFold(5)` só dentro do treino externo, com
busca Optuna/TPE maximizando a AUC média. O melhor valor do laço interno é otimista, porque é o
máximo entre muitos candidatos (Varma & Simon 2006, citado por Kuhn p. 78). Por isso o
desempenho é sempre medido no fold externo, que não participou da busca.

Sementes: o laço interno de cada fold externo usa uma semente derivada de (seed, repetição, fold).
Assim, todos os modelos veem as mesmas partições internas no mesmo fold externo, e o resultado é
reprodutível.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score

from tcc_diag.metrics import binary_metrics
from tcc_diag.stats import corrected_resampled_ci

OUTER_SPLITS = 10
OUTER_REPEATS = 3
INNER_SPLITS = 5
N_TRIALS = 50
SEED = 42


@dataclass(frozen=True)
class Split:
    repeat: int
    fold: int
    train: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class ModelSpec:
    """Receita de um modelo para a CV aninhada.

    Attributes:
        name: identificador curto (usado em nomes de arquivos).
        build: recebe os hiperparâmetros e devolve um Pipeline NÃO ajustado
            (pré-processamento + modelo).
        space: recebe um `optuna.Trial` e devolve os hiperparâmetros sugeridos.
            `None` = sem ajuste (ex.: DummyClassifier).
    """

    name: str
    build: Callable[[dict], BaseEstimator]
    space: Callable[[optuna.Trial], dict] | None = None


def outer_splits(
    y, n_splits: int = OUTER_SPLITS, n_repeats: int = OUTER_REPEATS, seed: int = SEED
) -> list[Split]:
    """Folds externos fixos, estratificados pelo alvo."""
    y = np.asarray(y)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return [
        Split(i // n_splits, i % n_splits, tr, te)
        for i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y))
    ]


def splits_table(splits: list[Split], n: int) -> pd.DataFrame:
    """Uma linha por paciente; coluna `rep{r}` = fold de teste do paciente na repetição r."""
    n_rep = max(s.repeat for s in splits) + 1
    table = np.full((n, n_rep), -1, dtype=int)
    for s in splits:
        table[s.test, s.repeat] = s.fold
    if (table < 0).any():
        raise ValueError("há pacientes fora de todos os folds de teste em alguma repetição")
    return pd.DataFrame(table, columns=[f"rep{r}" for r in range(n_rep)]).rename_axis("row")


def splits_hash(splits: list[Split], n: int) -> str:
    """SHA-256 da atribuição paciente → fold. Prova que todos os modelos usam os mesmos folds."""
    arr = splits_table(splits, n).to_numpy(dtype=np.int16)
    return hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()


def inner_seed(seed: int, repeat: int, fold: int) -> int:
    return seed * 1000 + 100 * repeat + fold


def tune(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    seed: int,
    n_trials: int = N_TRIALS,
    inner_splits: int = INNER_SPLITS,
) -> tuple[dict, float, pd.DataFrame]:
    """Busca Optuna/TPE no laço interno. Só recebe o treino externo.

    Returns:
        (melhores hiperparâmetros, melhor AUC interna, histórico das tentativas).
    """
    if spec.space is None:
        return {}, float("nan"), pd.DataFrame()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = spec.space(trial)
        scores = cross_val_score(
            spec.build(params), X, y, cv=cv, scoring="roc_auc", n_jobs=1, error_score="raise"
        )
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    history = study.trials_dataframe(attrs=("number", "value", "params"))
    return dict(study.best_params), float(study.best_value), history


def _run_outer_fold(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    split: Split,
    *,
    seed: int,
    n_trials: int,
    inner_splits: int,
) -> tuple[dict, pd.DataFrame]:
    t0 = time.perf_counter()
    X_tr, y_tr = X.iloc[split.train], y.iloc[split.train]
    X_te, y_te = X.iloc[split.test], y.iloc[split.test]

    params, inner_auc, history = tune(
        spec, X_tr, y_tr,
        seed=inner_seed(seed, split.repeat, split.fold),
        n_trials=n_trials, inner_splits=inner_splits,
    )  # fmt: skip
    model = spec.build(params).fit(X_tr, y_tr)
    proba_te = model.predict_proba(X_te)[:, 1]
    proba_tr = model.predict_proba(X_tr)[:, 1]

    row = {
        "model": spec.name,
        "repeat": split.repeat,
        "fold": split.fold,
        "n_train": len(split.train),
        "n_test": len(split.test),
        **binary_metrics(y_te, proba_te),
        "inner_auc": inner_auc,
        "train_auc": float(roc_auc_score(y_tr, proba_tr)),
        "params": json.dumps(params, sort_keys=True),
        "seconds": time.perf_counter() - t0,
    }
    oof = pd.DataFrame({
        "row": split.test,
        "repeat": split.repeat,
        "fold": split.fold,
        "y": y_te.to_numpy(),
        "proba": proba_te,
    })  # fmt: skip
    if not history.empty:
        row["best_trial"] = int(history.loc[history["value"].idxmax(), "number"])
        # AUC interna de cada tentativa, em ordem: mostra se 50 tentativas bastam.
        row["trace"] = json.dumps([round(float(v), 6) for v in history["value"]])
    return row, oof


@dataclass
class NestedCVResult:
    name: str
    folds: pd.DataFrame
    oof: pd.DataFrame
    seconds: float
    meta: dict = field(default_factory=dict)

    def summary(self) -> dict:
        """Média ± dp nos folds externos, IC corrigido da AUC e AUC agregada por repetição."""
        f = self.folds
        out: dict = {"model": self.name, "n_folds": len(f), "seconds": round(self.seconds, 1)}
        for m in ("auc", "brier", "accuracy", "sensitivity", "specificity", "mcc", "f1"):
            out[f"{m}_mean"] = float(f[m].mean())
            out[f"{m}_sd"] = float(f[m].std(ddof=1))
        _, lo, hi = corrected_resampled_ci(f["auc"], f["n_train"].mean(), f["n_test"].mean())
        out["auc_ci95_corrected"] = [lo, hi]
        pooled = self.oof.groupby("repeat").apply(
            lambda d: roc_auc_score(d["y"], d["proba"]), include_groups=False
        )
        out["auc_pooled_by_repeat"] = [float(v) for v in pooled]
        if f["inner_auc"].notna().any():
            out["inner_auc_mean"] = float(f["inner_auc"].mean())
            out["optimism_mean"] = float((f["inner_auc"] - f["auc"]).mean())
        out["train_auc_mean"] = float(f["train_auc"].mean())
        return out


def run_nested_cv(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[Split],
    *,
    seed: int = SEED,
    n_trials: int = N_TRIALS,
    inner_splits: int = INNER_SPLITS,
    n_jobs: int = -1,
) -> NestedCVResult:
    """Executa a CV aninhada. Os folds externos rodam em paralelo; o laço interno é serial.

    Cada fold externo é independente e tem semente própria, então o resultado não depende do
    número de processos.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    t0 = time.perf_counter()
    out = Parallel(n_jobs=n_jobs)(
        delayed(_run_outer_fold)(
            spec, X, y, s, seed=seed, n_trials=n_trials, inner_splits=inner_splits
        )
        for s in splits
    )
    folds = pd.DataFrame([r for r, _ in out]).sort_values(["repeat", "fold"], ignore_index=True)
    oof = pd.concat([o for _, o in out]).sort_values(["repeat", "row"], ignore_index=True)
    meta = {"n_trials": n_trials if spec.space else 0, "inner_splits": inner_splits, "seed": seed}
    return NestedCVResult(spec.name, folds, oof, time.perf_counter() - t0, meta)


def shuffled_label_sentinel(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_permutations: int = 10,
    n_splits: int = OUTER_SPLITS,
    seed: int = SEED,
    n_trials: int = N_TRIALS,
    inner_splits: int = INNER_SPLITS,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Sentinela de vazamento do PROCEDIMENTO COMPLETO (busca + avaliação) com rótulos embaralhados.

    Para cada permutação, roda a CV aninhada (1 repetição × `n_splits` folds externos) com os
    rótulos embaralhados. Sem sinal nos dados, a AUC externa deve ficar em ~0,5. A AUC interna
    (o melhor valor da busca) mostra o otimismo de uma estimativa sem laço externo (Varma & Simon
    2006): ela é o máximo entre muitas tentativas e fica acima de 0,5 mesmo sem sinal.

    Todas as permutações × folds rodam num único lote paralelo.

    Returns:
        Uma linha por (permutação, fold externo), com `auc` (externa) e `inner_auc`.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    tasks = []
    for p in range(n_permutations):
        y_perm = pd.Series(rng.permutation(y.to_numpy()), name=y.name)
        for s in outer_splits(y_perm, n_splits=n_splits, n_repeats=1, seed=seed + 1 + p):
            # repeat = índice da permutação: a semente interna também muda a cada permutação.
            tasks.append((p, y_perm, Split(p, s.fold, s.train, s.test)))
    out = Parallel(n_jobs=n_jobs)(
        delayed(_run_outer_fold)(
            spec, X, yp, s, seed=seed, n_trials=n_trials, inner_splits=inner_splits
        )
        for _, yp, s in tasks
    )
    rows = pd.DataFrame([r for r, _ in out]).rename(columns={"repeat": "permutation"})
    cols = ["permutation", "fold", "auc", "inner_auc", "train_auc", "params", "seconds"]
    return rows[cols].sort_values(["permutation", "fold"], ignore_index=True)
