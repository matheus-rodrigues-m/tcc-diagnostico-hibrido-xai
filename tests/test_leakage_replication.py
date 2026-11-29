"""Etapa 2.6 — replicação do vazamento: os protocolos fazem o que dizem fazer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcc_diag.paths import RAW_DIR
from tcc_diag.tabular import leakage as L
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.preprocessing import make_xy, original_feature

KAGGLE = RAW_DIR / "heart_kaggle" / "heart.csv"


@pytest.fixture(scope="module")
def xy():
    return make_xy(load_cleveland_raw())


def test_kaggle_file_is_cleveland_duplicated_with_inverted_target(xy):
    """As 302 linhas únicas do heart.csv do Kaggle são pacientes do Cleveland (recodificados)."""
    if not KAGGLE.is_file():
        pytest.skip("execute scripts/ingest_heart_kaggle.py")
    X, y = xy
    Xk, yk = L.load_kaggle_as_cleveland(KAGGLE)
    assert len(Xk) == 1025
    full = pd.concat([Xk, yk], axis=1).drop_duplicates()
    assert len(full) == 302
    ref = pd.concat([X, y], axis=1)
    key = list(X.columns) + ["y"]
    merged = full.merge(ref, on=key, how="left", indicator=True)
    # após a recodificação (incluindo o alvo invertido), toda linha única existe no Cleveland
    assert (merged["_merge"] == "both").all()


def test_select_k_happens_inside_fit(xy):
    X, y = xy
    m = L.SelectKThenModel("lr", k=5).fit(X.iloc[:150], y.iloc[:150])
    out_cols = m.model_.named_steps["prep"].get_feature_names_out()
    used = {original_feature(c) for c in out_cols}  # colunas que o modelo realmente recebe
    assert used == set(L.anova_rank(X.iloc[:150], y.iloc[:150])[:5])
    assert m.predict_proba(X.iloc[150:]).shape == (153, 2)
    assert m.predict(X.iloc[150:]).shape == (153,)


def test_smote_protocols(xy):
    X, y = xy
    df = L.exp_smote(X, y, [0], n_jobs=1)
    leaky = df[df["protocol"] == "SMOTE antes do split"]
    correct = df[df["protocol"] == "SMOTE só no treino"]
    assert (leaky["synthetic_in_test"] > 0).all() and (correct["synthetic_in_test"] == 0).all()
    assert set(df["model"]) == set(L.LEAK_MODELS)


def test_duplicates_experiment_measures_copies():
    if not KAGGLE.is_file():
        pytest.skip("execute scripts/ingest_heart_kaggle.py")
    Xk, yk = L.load_kaggle_as_cleveland(KAGGLE)
    df = L.exp_duplicates(Xk, yk, [0], n_jobs=1)
    with_dups = df[df["protocol"].str.startswith("com")]["test_rows_with_copy_in_train"]
    dedup = df[df["protocol"].str.startswith("dedup")]["test_rows_with_copy_in_train"]
    assert (with_dups > 0.9).all() and (dedup == 0).all()


def test_paired_delta():
    df = pd.DataFrame({
        "seed": [0, 0, 1, 1], "model": ["lr"] * 4,
        "protocol": ["vaz", "ok", "vaz", "ok"], "auc": [0.9, 0.8, 0.95, 0.85],
    })  # fmt: skip
    d = L.paired_delta(df, "vaz", "ok", "auc")
    assert d.loc["lr", "delta_mean"] == pytest.approx(0.1)
    assert d.loc["lr", "frac_positive"] == 1.0
    assert np.isfinite(d.to_numpy()).all()
