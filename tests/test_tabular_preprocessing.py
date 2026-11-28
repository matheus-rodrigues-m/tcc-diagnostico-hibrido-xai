"""Etapa 1.2 — pré-processamento por família: contrato, ausência de vazamento e determinismo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.preprocessing import (
    CATBOOST_CAT_FEATURES,
    FAMILIES,
    FEATURES,
    MISSING_CATEGORY,
    NUMERIC,
    make_preprocessor,
    make_xy,
    original_feature,
)

N_ONEHOT_COLS = 5 + 3 + (4 + 3 + 3 + 3) + 1  # numéricas + binárias + dummies + ca = 22


@pytest.fixture(scope="module")
def xy():
    return make_xy(load_cleveland_raw())


@pytest.fixture(scope="module")
def fold(xy):
    """Primeiro fold de uma CV 10-fold estratificada (seed 42)."""
    X, y = xy
    tr, te = next(StratifiedKFold(10, shuffle=True, random_state=42).split(X, y))
    return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]


def test_make_xy_contract(xy):
    X, y = xy
    assert list(X.columns) == FEATURES and "num" not in X
    assert set(y.unique()) == {0, 1} and (y == 0).sum() == 164 and y.sum() == 139


@pytest.mark.parametrize("family", FAMILIES)
def test_output_shape_and_missing(fold, family):
    X_tr, X_te, _, _ = fold
    Z = make_preprocessor(family).fit(X_tr).transform(X_te)
    assert len(Z) == len(X_te)
    if family == "catboost":
        assert list(Z.columns) == FEATURES
        cats = Z[list(CATBOOST_CAT_FEATURES)]
        assert cats.notna().all().all() and cats.map(lambda v: isinstance(v, str)).all().all()
    else:
        assert Z.shape[1] == N_ONEHOT_COLS
        nan_cols = set(Z.columns[Z.isna().any()])
        assert nan_cols <= ({"ca"} if family == "gbm" else set())


def test_full_data_nan_handling(xy):
    """Nos 303: só a família gbm mantém NaN (em ca, 4 células); thal é imputado antes do one-hot."""
    X, _ = xy
    for family in ("linear", "rf"):
        assert make_preprocessor(family).fit_transform(X).isna().sum().sum() == 0
    Z = make_preprocessor("gbm").fit_transform(X)
    assert Z.isna().sum()[lambda s: s > 0].to_dict() == {"ca": 4}
    Zc = make_preprocessor("catboost").fit_transform(X)
    assert (Zc["thal"] == MISSING_CATEGORY).sum() == 2 and Zc["ca"].isna().sum() == 4


def test_scaler_learns_only_from_train_fold(fold, xy):
    X_tr, _, _, _ = fold
    X, _ = xy
    pre = make_preprocessor("linear").fit(X_tr)
    scaler = pre.named_steps["columns"].named_transformers_["num"].named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, X_tr[NUMERIC].mean().to_numpy())
    assert not np.allclose(scaler.mean_, X[NUMERIC].mean().to_numpy())


def test_imputer_learns_only_from_train_fold():
    """Moda calculada no treino, mesmo quando o teste tem outra moda."""
    X, _ = make_xy(load_cleveland_raw())
    X_tr = X.iloc[:100].copy()
    X_tr.loc[X_tr.index[:5], "thal"] = np.nan
    X_te = X.iloc[100:110].copy()
    X_te["thal"] = np.nan
    pre = make_preprocessor("linear").fit(X_tr)
    mode_tr = X_tr["thal"].mode().iloc[0]
    Z = pre.transform(X_te)
    assert (Z[f"thal_{mode_tr}"] == 1).all()


def test_unseen_category_becomes_zero_vector(xy):
    """restecg=1 (n=4) ausente do treino não quebra o teste: dummies todas zero."""
    X, _ = xy
    X_tr, X_te = X[X.restecg != 1], X[X.restecg == 1]
    Z = make_preprocessor("linear").fit(X_tr).transform(X_te)
    restecg_cols = [c for c in Z.columns if c.startswith("restecg_")]
    assert restecg_cols == ["restecg_0.0", "restecg_2.0"]
    assert (Z[restecg_cols] == 0).all().all()


def test_merge_restecg_sensitivity(xy):
    X, _ = xy
    Z = make_preprocessor("linear", merge_restecg=True).fit_transform(X)
    assert Z.shape[1] == N_ONEHOT_COLS - 1 and "restecg_1.0" not in Z
    assert Z["restecg_2.0"].sum() == 4 + 148


def test_yeo_johnson_fitted_on_train_only(fold):
    X_tr, X_te, _, _ = fold
    pre = make_preprocessor("linear", yeo_johnson=True).fit(X_tr)
    pt = pre.named_steps["columns"].named_transformers_["num"].named_steps["scale"]
    ref = PowerTransformer(method="yeo-johnson").fit(X_tr[NUMERIC])
    np.testing.assert_allclose(pt.lambdas_, ref.lambdas_)
    np.testing.assert_allclose(
        pre.transform(X_te)[NUMERIC].to_numpy(), ref.transform(X_te[NUMERIC]), atol=1e-12
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_deterministic_and_input_untouched(xy, family):
    X, _ = xy
    before = X.copy()
    a = make_preprocessor(family).fit_transform(X)
    b = make_preprocessor(family).fit_transform(X)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(X, before)


def test_original_feature_mapping(xy):
    X, _ = xy
    cols = make_preprocessor("linear").fit_transform(X).columns
    assert {original_feature(c) for c in cols} == set(FEATURES)
    assert original_feature("cp_4.0") == "cp" and original_feature("oldpeak") == "oldpeak"
    with pytest.raises(KeyError):
        original_feature("num")


def test_invalid_arguments():
    with pytest.raises(ValueError):
        make_preprocessor("knn")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_preprocessor("rf", yeo_johnson=True)


def test_catboost_estimator_is_cloneable():
    """cat_features como tupla: o clone do scikit-learn (usado em toda CV) funciona."""
    m = CatBoostClassifier(cat_features=CATBOOST_CAT_FEATURES, verbose=0)
    assert clone(m).get_params()["cat_features"] == CATBOOST_CAT_FEATURES


def test_shuffled_labels_give_chance_auc(xy):
    """Sentinela de vazamento (versão rápida; a completa está no notebook 02)."""
    X, y = xy
    pipe = Pipeline(
        [("prep", make_preprocessor("linear")), ("model", LogisticRegression(max_iter=2000))]
    )
    _, null, _ = permutation_test_score(
        pipe,
        X,
        y,
        cv=StratifiedKFold(10, shuffle=True, random_state=42),
        scoring="roc_auc",
        n_permutations=20,
        random_state=42,
        n_jobs=-1,
    )
    assert abs(null.mean() - 0.5) < 0.05
