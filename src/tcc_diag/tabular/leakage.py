"""Replicação controlada de protocolos com vazamento da literatura (etapa 2.6).

Cada experimento roda o MESMO modelo sob o protocolo com vazamento e sob o protocolo correto,
com as mesmas sementes (pareado), e devolve uma linha por (semente, modelo, protocolo). A
diferença mede quanto do desempenho publicado pode vir do vazamento, e não do modelo.

Experimentos:
    (a) CV não aninhada: o melhor valor da busca de hiperparâmetros é relatado como desempenho
        (Varma & Simon 2006; Kuhn & Johnson p. 78).
    (b) SMOTE antes do split + split único 80/20 (Alsabhan & Alfadhly 2025).
    (c) Seleção de variáveis (ANOVA F) no conjunto inteiro + k escolhido na mesma CV
        (Ahmadian et al. 2025; Ambroise & McLachlan 2002; Kuhn & Johnson p. 500–501).
    (d) `heart.csv` do Kaggle (Cleveland duplicado) com split aleatório (Upadhyayula 2025)
        × o mesmo arquivo deduplicado.
    (e) Variabilidade do split único 80/20 ("split de sorte").

Nos experimentos (b)–(e), os modelos usam hiperparâmetros padrão das bibliotecas, como costuma
fazer a literatura. A comparação isola o vazamento, não o ajuste.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from tcc_diag.tabular.nested_cv import ModelSpec, tune
from tcc_diag.tabular.preprocessing import BINARY, FEATURES, NOMINAL, ORDINAL, make_preprocessor

LEAK_MODELS = ("lr", "rf", "xgb")
FAMILY = {"lr": "linear", "rf": "rf", "xgb": "gbm"}
CATEGORICAL = BINARY + NOMINAL + ORDINAL  # códigos inteiros: SMOTENC não interpola entre eles


# ---------------------------------------------------------------- modelos "de literatura"


def _clf(name: str, seed: int):
    if name == "lr":
        return LogisticRegression(max_iter=2000)  # C = 1 (padrão)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)
    if name == "xgb":
        return XGBClassifier(n_jobs=1, random_state=seed, tree_method="hist")
    raise ValueError(name)


def default_model(name: str, seed: int = 0, exclude: tuple[str, ...] = ()) -> Pipeline:
    """Pré-processamento correto da família (etapa 1.2) + classificador com parâmetros padrão."""
    return Pipeline(
        [("prep", make_preprocessor(FAMILY[name], exclude=exclude)), ("model", _clf(name, seed))]
    )


def _scores(y_true, p) -> dict[str, float]:
    y_true = np.asarray(y_true)
    pred = (np.asarray(p) >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, p),
        "accuracy": accuracy_score(y_true, pred),
        "mcc": matthews_corrcoef(y_true, pred),
    }


# ---------------------------------------------------------------- (a) CV não aninhada


def exp_non_nested(
    spec: ModelSpec, X, y, seeds, *, n_trials: int, n_splits: int = 10, n_jobs: int = -1
) -> pd.DataFrame:
    """Busca nos 303 com CV de `n_splits` folds; o melhor valor é o "desempenho relatado"."""

    def one(seed):
        _, best, _ = tune(spec, X, y, seed=seed, n_trials=n_trials, inner_splits=n_splits)
        return {"seed": seed, "model": spec.name, "protocol": "não aninhada", "auc": best}

    return pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds))


# ---------------------------------------------------------------- (b) SMOTE antes do split


def _impute_codes(X: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Imputa mediana (numéricas) e moda (categóricas) estimadas em `ref`."""
    X = X.copy()
    num = [c for c in X.columns if c not in CATEGORICAL]
    X[num] = SimpleImputer(strategy="median").fit(ref[num]).transform(X[num])
    cat = [c for c in X.columns if c in CATEGORICAL]
    X[cat] = SimpleImputer(strategy="most_frequent").fit(ref[cat]).transform(X[cat])
    return X


def _smote(X: pd.DataFrame, y: pd.Series, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    cat_idx = [X.columns.get_loc(c) for c in CATEGORICAL]
    Xs, ys = SMOTENC(categorical_features=cat_idx, random_state=seed).fit_resample(X, y)
    return pd.DataFrame(Xs, columns=X.columns), pd.Series(ys, name=y.name)


def exp_smote(X, y, seeds, *, test_size: float = 0.2, n_jobs: int = -1) -> pd.DataFrame:
    """Vazamento: imputação + SMOTE no conjunto inteiro e depois split (Alsabhan 2025).
    Correto: split nos dados reais; imputação + SMOTE só no treino; teste só com pacientes reais.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    def one(seed):
        rows = []
        # --- com vazamento
        Xi = _impute_codes(X, X)
        Xs, ys = _smote(Xi, y, seed)
        synthetic = np.r_[np.zeros(len(X), bool), np.ones(len(Xs) - len(X), bool)]
        tr, te = train_test_split(
            np.arange(len(Xs)), test_size=test_size, stratify=ys, random_state=seed
        )
        for m in LEAK_MODELS:
            mod = default_model(m, seed).fit(Xs.iloc[tr], ys.iloc[tr])
            rows.append(
                {
                    "seed": seed,
                    "model": m,
                    "protocol": "SMOTE antes do split",
                    "synthetic_in_test": float(synthetic[te].mean()),
                    **_scores(ys.iloc[te], mod.predict_proba(Xs.iloc[te])[:, 1]),
                }
            )
        # --- correto
        tr, te = train_test_split(
            np.arange(len(X)), test_size=test_size, stratify=y, random_state=seed
        )
        Xtr = _impute_codes(X.iloc[tr], X.iloc[tr])
        Xs, ys = _smote(Xtr, y.iloc[tr].reset_index(drop=True), seed)
        for m in LEAK_MODELS:
            mod = default_model(m, seed).fit(Xs, ys)
            rows.append(
                {
                    "seed": seed,
                    "model": m,
                    "protocol": "SMOTE só no treino",
                    "synthetic_in_test": 0.0,
                    **_scores(y.iloc[te], mod.predict_proba(X.iloc[te])[:, 1]),
                }
            )
        return rows

    out = Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds)
    return pd.DataFrame([r for rows in out for r in rows])


# ---------------------------------------------------------------- (c) seleção fora da CV


def anova_rank(X: pd.DataFrame, y) -> list[str]:
    """Variáveis ordenadas pelo F da ANOVA (como em Ahmadian 2025), após imputação simples."""
    F, _ = f_classif(_impute_codes(X, X), y)
    return list(pd.Series(F, index=X.columns).sort_values(ascending=False).index)


class SelectKThenModel(BaseEstimator, ClassifierMixin):
    """Seleção ANOVA das k melhores variáveis FEITA NO `fit` (dentro do fold) + modelo padrão."""

    def __init__(self, name: str = "lr", k: int = 13, seed: int = 0):
        self.name, self.k, self.seed = name, k, seed

    def fit(self, X, y):
        keep = anova_rank(X, y)[: self.k]
        self.model_ = default_model(
            self.name, self.seed, exclude=tuple(c for c in FEATURES if c not in keep)
        ).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def exp_selection(
    X, y, seeds, *, ks=range(4, 14), n_splits: int = 10, inner_splits: int = 5, n_jobs: int = -1
) -> pd.DataFrame:
    """Vazamento: ranking ANOVA no conjunto inteiro; para cada k, CV 10-fold; relata-se o melhor
    k (escolhido olhando a mesma CV). Correto: seleção dentro de cada fold e k escolhido por CV
    interna (aninhada)."""
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    ks = list(ks)
    rank = anova_rank(X, y)  # vazamento: usa todos os pacientes

    def one(seed):
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        rows = []
        for m in LEAK_MODELS:
            best = None
            for k in ks:
                ex = tuple(c for c in FEATURES if c not in rank[:k])
                p = cross_val_predict(
                    default_model(m, seed, exclude=ex), X, y, cv=cv, method="predict_proba"
                )[:, 1]
                sc = _scores(y, p)
                if best is None or sc["accuracy"] > best["accuracy"]:
                    best = {**sc, "k": k}
            rows.append({"seed": seed, "model": m, "protocol": "seleção fora da CV", **best})
            grid = GridSearchCV(
                SelectKThenModel(m, seed=seed),
                {"k": ks},
                scoring="accuracy",
                cv=StratifiedKFold(inner_splits, shuffle=True, random_state=seed),
            )
            p = cross_val_predict(grid, X, y, cv=cv, method="predict_proba")[:, 1]
            rows.append(
                {
                    "seed": seed,
                    "model": m,
                    "protocol": "seleção dentro da CV (aninhada)",
                    **_scores(y, p),
                    "k": np.nan,
                }
            )
        return rows

    out = Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds)
    return pd.DataFrame([r for rows in out for r in rows])


# ---------------------------------------------------------------- (d) duplicatas do Kaggle

# Codificação do heart.csv do Kaggle → codificação do Cleveland (verificada linha a linha:
# as 302 linhas únicas do Kaggle são pacientes do Cleveland). O alvo vem INVERTIDO.
KAGGLE_TO_CLEVELAND = {
    "cp": {0: 4, 1: 2, 2: 3, 3: 1},
    "slope": {0: 3, 1: 2, 2: 1},
    "restecg": {0: 2, 1: 0, 2: 1},
    "thal": {0: np.nan, 1: 6, 2: 3, 3: 7},
    "ca": {0: 0, 1: 1, 2: 2, 3: 3, 4: np.nan},
}


def load_kaggle_as_cleveland(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    d = pd.read_csv(path)
    for col, mapping in KAGGLE_TO_CLEVELAND.items():
        d[col] = d[col].map(mapping).astype(float)
    y = (1 - d.pop("target")).rename("y")  # target = 1 significa SEM doença
    return d[FEATURES].astype(float), y.astype(int)


def exp_duplicates(Xk, yk, seeds, *, test_size: float = 0.2, n_jobs: int = -1) -> pd.DataFrame:
    """Split aleatório 80/20 no arquivo com duplicatas × no mesmo arquivo deduplicado."""
    dedup = ~pd.concat([Xk, yk], axis=1).duplicated()
    datasets = {
        "com duplicatas (1025)": (Xk, yk),
        "deduplicado (302)": (Xk[dedup.values], yk[dedup.values]),
    }

    def one(seed):
        rows = []
        for lab, (Xd, yd) in datasets.items():
            Xd, yd = Xd.reset_index(drop=True), yd.reset_index(drop=True)
            tr, te = train_test_split(
                np.arange(len(Xd)), test_size=test_size, stratify=yd, random_state=seed
            )
            keys = pd.util.hash_pandas_object(pd.concat([Xd, yd], axis=1), index=False)
            copy_in_train = keys.iloc[te].isin(set(keys.iloc[tr])).mean()
            for m in LEAK_MODELS:
                mod = default_model(m, seed).fit(Xd.iloc[tr], yd.iloc[tr])
                rows.append(
                    {
                        "seed": seed,
                        "model": m,
                        "protocol": lab,
                        "test_rows_with_copy_in_train": float(copy_in_train),
                        **_scores(yd.iloc[te], mod.predict_proba(Xd.iloc[te])[:, 1]),
                    }
                )
        return rows

    out = Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds)
    return pd.DataFrame([r for rows in out for r in rows])


# ---------------------------------------------------------------- (e) split único


def exp_single_split(X, y, seeds, *, test_size: float = 0.2, n_jobs: int = -1) -> pd.DataFrame:
    """O que um estudo com UM split 80/20 relataria, para cada semente."""
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    def one(seed):
        tr, te = train_test_split(
            np.arange(len(X)), test_size=test_size, stratify=y, random_state=seed
        )
        return [
            {
                "seed": seed,
                "model": m,
                "protocol": "split único 80/20",
                **_scores(
                    y.iloc[te],
                    default_model(m, seed)
                    .fit(X.iloc[tr], y.iloc[tr])
                    .predict_proba(X.iloc[te])[:, 1],
                ),
            }
            for m in LEAK_MODELS
        ]

    out = Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds)
    return pd.DataFrame([r for rows in out for r in rows])


# ---------------------------------------------------------------- cache


def module_signature() -> str:
    """Hash do código deste módulo: qualquer mudança invalida os resultados salvos."""
    src = inspect.getsource(inspect.getmodule(module_signature))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def cached(
    name: str, directory: Path, fn, *, params: dict, force: bool = False
) -> tuple[pd.DataFrame, bool]:
    """Executa `fn()` ou carrega `leak_<name>.csv` se assinatura e parâmetros conferirem."""
    directory = Path(directory)
    data_p, meta_p = directory / f"leak_{name}.csv", directory / f"leak_{name}_meta.json"
    expected = {"module_signature": module_signature(), **params}
    if not force and data_p.is_file() and meta_p.is_file():
        saved = json.loads(meta_p.read_text(encoding="utf-8"))
        if all(saved.get(k) == v for k, v in expected.items()):
            return pd.read_csv(data_p), True
    df = fn()
    directory.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_p, index=False)
    meta_p.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return df, False


def paired_delta(df: pd.DataFrame, leaky: str, correct: str, metric: str) -> pd.DataFrame:
    """Δ (vazamento − correto) por modelo, pareado por semente: média e intervalo de 95%."""
    piv = df.pivot_table(index=["seed", "model"], columns="protocol", values=metric)
    d = (piv[leaky] - piv[correct]).rename("delta").reset_index()
    g = d.groupby("model")["delta"]
    return pd.DataFrame(
        {
            "delta_mean": g.mean(),
            "p2.5": g.quantile(0.025),
            "p97.5": g.quantile(0.975),
            "frac_positive": g.apply(lambda s: (s > 0).mean()),
        }
    )
