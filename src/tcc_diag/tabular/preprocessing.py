"""Pré-processamento do Cleveland por família de modelos (etapa 1.2).

Princípio: todo passo que aprende algo dos dados (moda, mediana, média/desvio, lambdas do
Yeo-Johnson, categorias do one-hot) fica DENTRO de um `Pipeline` do scikit-learn. Assim ele é
reajustado em cada fold de treino e nunca enxerga o fold de teste (Kuhn & Johnson 2013, p. 42:
"a imputação deve ser incorporada à reamostragem"; p. 500–501: viés de seleção).

Famílias (decisões D1.4–D1.8 da etapa 1.1):

| família    | numéricas           | binárias | nominais*          | ca (ordinal)  |
|------------|---------------------|----------|--------------------|---------------|
| "linear"   | mediana + padr./YJ  | moda     | moda + one-hot     | moda + padr.  |
| "rf"       | mediana             | moda     | moda + one-hot     | moda          |
| "gbm"      | NaN nativo          | NaN nat. | moda + one-hot     | NaN nativo    |
| "catboost" | NaN nativo          | categ.   | categorias nativas | NaN nativo    |
(* nominais = cp, restecg, slope, thal)

- One-hot também nas árvores: Kuhn (p. 400, seção 14.7) não encontrou diferença prática entre
  categorias agrupadas e independentes. O one-hot evita impor uma ordem artificial aos códigos
  (cp 1–4, thal 3/6/7) e dá a mesma base de variáveis para comparar o SHAP entre modelos.
- XGBoost/LightGBM aprendem uma "direção padrão" para ausentes (Chen & Guestrin 2016, §3.4).
  Nas nominais o one-hot exige imputar (um NaN não tem dummy), então lá usamos a moda.
- CatBoost usa estatísticas-alvo ordenadas, que evitam o vazamento do alvo das codificações
  ingênuas (Prokhorenkova et al. 2018, §3.2). As categorias entram como texto; ausente = "NA".
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PowerTransformer,
    StandardScaler,
)

from tcc_diag.tabular.data import NUMERIC_COLUMNS, TARGET

Family = Literal["linear", "rf", "gbm", "catboost"]
FAMILIES: tuple[str, ...] = ("linear", "rf", "gbm", "catboost")

BINARY: list[str] = ["sex", "fbs", "exang"]
NOMINAL: list[str] = ["cp", "restecg", "slope", "thal"]
ORDINAL: list[str] = ["ca"]
NUMERIC: list[str] = list(NUMERIC_COLUMNS)
FEATURES: list[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]  # fmt: skip
# Tupla (imutável): o `clone` do scikit-learn >= 1.8 exige que get_params devolva o mesmo objeto;
# o CatBoost faz deepcopy dos parâmetros, e uma lista quebraria o clone.
CATBOOST_CAT_FEATURES: tuple[str, ...] = tuple(BINARY + NOMINAL)
MISSING_CATEGORY = "NA"


def make_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X (13 preditores, ordem oficial) e y binário = (num > 0) (decisão D1.1)."""
    X = df[FEATURES].copy()
    y = (df[TARGET] > 0).astype(int).rename("y")
    return X, y


def _merge_restecg(X: pd.DataFrame) -> pd.DataFrame:
    """Sensibilidade D1.7: ST-T (1) ∪ HVE (2) -> 'anormal' (2). Sem parâmetros aprendidos."""
    X = X.copy()
    X["restecg"] = X["restecg"].replace({1: 2})
    return X


def _select(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mantém só as colunas usadas (modelo reduzido). Sem parâmetros aprendidos."""
    return X[cols].copy()


def _onehot() -> OneHotEncoder:
    # handle_unknown="ignore": um nível ausente do fold de treino (ex.: restecg=1, n=4) vira
    # vetor de zeros no teste em vez de erro.
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)


class CatBoostFrame(BaseEstimator, TransformerMixin):
    """Converte binárias/nominais em texto (exigência do CatBoost para `cat_features`).

    Sem parâmetros aprendidos: é uma transformação linha a linha, segura contra vazamento.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401 - API do scikit-learn
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[list(self.feature_names_in_)].copy()
        for c in CATBOOST_CAT_FEATURES:
            if c in X:
                X[c] = X[c].map(lambda v: MISSING_CATEGORY if pd.isna(v) else str(int(v)))
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


def make_preprocessor(
    family: Family,
    *,
    yeo_johnson: bool = False,
    merge_restecg: bool = False,
    exclude: tuple[str, ...] = (),
) -> Pipeline:
    """Pré-processador (não ajustado) para uma família de modelos.

    Args:
        family: "linear" (LR, SVM), "rf" (Random Forest), "gbm" (XGBoost, LightGBM) ou
            "catboost".
        yeo_johnson: só para "linear". Troca StandardScaler por Yeo-Johnson + padronização
            nas numéricas (decisão D1.8; Box-Cox é inviável com os zeros de `oldpeak`).
        merge_restecg: análise de sensibilidade D1.7 (agrupa restecg 1 e 2).
        exclude: variáveis que o modelo NÃO usa (etapa 2.5b: modelo reduzido sem `ca`/`thal`).
            As colunas excluídas são descartadas; o restante do pré-processamento é idêntico.

    Saída em pandas, com nomes legíveis (ex.: `cp_4.0`), para o SHAP agrupar as dummies.
    """
    if family not in FAMILIES:
        raise ValueError(f"família desconhecida: {family!r}; use uma de {FAMILIES}")
    if yeo_johnson and family != "linear":
        raise ValueError("yeo_johnson só se aplica à família 'linear'")
    unknown = set(exclude) - set(FEATURES)
    if unknown:
        raise ValueError(f"variáveis desconhecidas em `exclude`: {sorted(unknown)}")

    def keep(cols: list[str]) -> list[str]:
        return [c for c in cols if c not in exclude]

    steps: list[tuple[str, object]] = []
    if merge_restecg:
        steps.append(("merge_restecg", FunctionTransformer(_merge_restecg)))

    if family == "catboost":
        if exclude:
            steps.append(("select", FunctionTransformer(_select, kw_args={"cols": keep(FEATURES)})))
        steps.append(("catboost_frame", CatBoostFrame()))
        return Pipeline(steps).set_output(transform="pandas")

    mode = SimpleImputer(strategy="most_frequent")
    nominal = Pipeline([("impute", mode), ("onehot", _onehot())])

    if family == "linear":
        scaler = (
            PowerTransformer(method="yeo-johnson", standardize=True)
            if yeo_johnson
            else StandardScaler()
        )
        transformers = [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scaler)]),
             NUMERIC),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
            ("nom", nominal, NOMINAL),
            ("ord", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("scale", StandardScaler())]), ORDINAL),
        ]  # fmt: skip
    elif family == "rf":
        transformers = [
            ("num", SimpleImputer(strategy="median"), NUMERIC),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
            ("nom", nominal, NOMINAL),
            ("ord", SimpleImputer(strategy="most_frequent"), ORDINAL),
        ]
    else:  # "gbm": NaN nativo fora das nominais
        transformers = [
            ("num", "passthrough", NUMERIC),
            ("bin", "passthrough", BINARY),
            ("nom", nominal, NOMINAL),
            ("ord", "passthrough", ORDINAL),
        ]

    transformers = [(name, tr, keep(cols)) for name, tr, cols in transformers if keep(cols)]
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    steps.append(("columns", ct))
    return Pipeline(steps).set_output(transform="pandas")


def original_feature(column: str) -> str:
    """Variável clínica de origem de uma coluna transformada (`cp_4.0` -> `cp`).

    Usado na Fase 3 para somar os valores SHAP das dummies por variável original, o que
    preserva a aditividade (Lundberg & Lee 2017).
    """
    if column in FEATURES:
        return column
    base = column.rsplit("_", 1)[0]
    if base in FEATURES:
        return base
    raise KeyError(f"coluna sem variável de origem conhecida: {column!r}")
