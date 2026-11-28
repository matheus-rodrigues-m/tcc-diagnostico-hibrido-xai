"""Etapa 2.1 — framework de CV aninhada: folds, ausência de vazamento, determinismo e métricas."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.pipeline import Pipeline

from tcc_diag.metrics import binary_metrics
from tcc_diag.paths import METRICS_DIR, SPLITS_DIR
from tcc_diag.stats import corrected_resampled_ci
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.models import DUMMY, LR, build_lr
from tcc_diag.tabular.nested_cv import (
    ModelSpec,
    inner_seed,
    outer_splits,
    run_nested_cv,
    shuffled_label_sentinel,
    splits_hash,
    splits_table,
)
from tcc_diag.tabular.preprocessing import make_preprocessor, make_xy

FOLDS_CSV = SPLITS_DIR / "heart_outer_folds.csv"
SUMMARY_JSON = METRICS_DIR / "03_cv_aninhada_resumo.json"


@pytest.fixture(scope="module")
def xy():
    return make_xy(load_cleveland_raw())


@pytest.fixture(scope="module")
def splits(xy):
    return outer_splits(xy[1])


# ------------------------------------------------------------------ folds externos


def test_outer_splits_partition_each_repeat(xy, splits):
    _, y = xy
    assert len(splits) == 30
    for r in range(3):
        tests = [s.test for s in splits if s.repeat == r]
        allrows = np.concatenate(tests)
        assert len(tests) == 10 and np.array_equal(np.sort(allrows), np.arange(len(y)))
    for s in splits:
        assert not set(s.train) & set(s.test)
        assert len(s.test) in (30, 31)
        assert y.iloc[s.test].sum() in (13, 14)  # estratificado: 139/10 positivos por fold


def test_repeats_differ_and_hash_is_stable(xy, splits):
    _, y = xy
    t = splits_table(splits, len(y))
    assert (t["rep0"] != t["rep1"]).mean() > 0.5
    assert splits_hash(splits, len(y)) == splits_hash(outer_splits(y), len(y))
    assert splits_hash(splits, len(y)) != splits_hash(outer_splits(y, seed=7), len(y))


def test_inner_seeds_are_unique(splits):
    seeds = {inner_seed(42, s.repeat, s.fold) for s in splits}
    assert len(seeds) == 30


def test_saved_folds_match_regenerated(xy, splits):
    if not FOLDS_CSV.is_file():
        pytest.skip("execute o notebook 03 para gerar os folds")
    _, y = xy
    saved = pd.read_csv(FOLDS_CSV, index_col="row")
    pd.testing.assert_frame_equal(saved, splits_table(splits, len(y)))


# ------------------------------------------------------------------ ausência de vazamento

_SEEN: list[set[int]] = []


class _RecordRows(BaseEstimator, TransformerMixin):
    """Registra as linhas usadas em cada `fit` (o índice de X = posição do paciente)."""

    def fit(self, X, y=None):
        _SEEN.append(set(X.index))
        return self

    def transform(self, X):
        return X


def _build_recorder(params: dict) -> Pipeline:
    return Pipeline([
        ("record", _RecordRows()),
        ("prep", make_preprocessor("linear")),
        ("model", DummyClassifier(strategy="prior")),
    ])  # fmt: skip


def test_inner_loop_never_sees_outer_test(xy, splits):
    X, y = xy
    spec = ModelSpec("rec", _build_recorder, space=lambda t: {"k": t.suggest_int("k", 0, 1)})
    _SEEN.clear()
    run_nested_cv(spec, X, y, splits[:1], n_trials=2, n_jobs=1)
    test = set(splits[0].test)
    # 2 tentativas × 5 folds internos + 1 ajuste final no treino externo
    assert len(_SEEN) == 2 * 5 + 1
    assert all(not (seen & test) for seen in _SEEN)
    assert _SEEN[-1] == set(splits[0].train)


# ------------------------------------------------------------------ determinismo e contrato


def test_nested_cv_is_deterministic_and_parallel_safe(xy, splits):
    X, y = xy
    a = run_nested_cv(LR, X, y, splits[:2], n_trials=3, n_jobs=1)
    b = run_nested_cv(LR, X, y, splits[:2], n_trials=3, n_jobs=2)
    drop = ["seconds"]
    pd.testing.assert_frame_equal(a.folds.drop(columns=drop), b.folds.drop(columns=drop))
    pd.testing.assert_frame_equal(a.oof, b.oof)


def test_dummy_is_chance_and_oof_covers_each_row_once_per_repeat(xy, splits):
    X, y = xy
    res = run_nested_cv(DUMMY, X, y, splits, n_jobs=2)
    assert np.allclose(res.folds["auc"], 0.5)
    counts = res.oof.groupby("row").size()
    assert len(counts) == len(y) and (counts == 3).all()
    assert (res.oof.groupby(["repeat", "row"]).size() == 1).all()
    s = res.summary()
    assert s["n_folds"] == 30 and s["auc_mean"] == pytest.approx(0.5)


def test_lr_build_respects_params():
    m = build_lr({"C": 0.1, "penalty": "l1", "yeo_johnson": True})
    assert m.named_steps["model"].l1_ratio == 1.0 and m.named_steps["model"].C == 0.1
    num = m.named_steps["prep"].named_steps["columns"].transformers[0][1]
    assert type(num.named_steps["scale"]).__name__ == "PowerTransformer"


def test_sentinel_shape_and_chance(xy):
    X, y = xy
    s = shuffled_label_sentinel(LR, X, y, n_permutations=2, n_splits=3, n_trials=3, n_jobs=2)
    assert len(s) == 6 and set(s["permutation"]) == {0, 1}
    assert abs(s["auc"].mean() - 0.5) < 0.15


# ------------------------------------------------------------------ métricas e IC


def test_binary_metrics_against_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 200), 0, 1)
    m = binary_metrics(y, p)
    pred = (p >= 0.5).astype(int)
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, pred))
    assert m["sensitivity"] == pytest.approx(pred[y == 1].mean())
    assert m["specificity"] == pytest.approx(1 - pred[y == 0].mean())
    with pytest.raises(ValueError):
        binary_metrics([0, 1], [0.5])
    with pytest.raises(ValueError):
        binary_metrics([0, 2], [0.1, 0.9])


def test_corrected_ci_is_wider_than_naive():
    s = np.array([0.88, 0.91, 0.93, 0.86, 0.95, 0.90, 0.89, 0.92, 0.94, 0.87])
    mean, lo, hi = corrected_resampled_ci(s, n_train=272, n_test=31)
    naive = 2.262 * s.std(ddof=1) / np.sqrt(len(s))
    assert mean == pytest.approx(s.mean())
    assert (hi - lo) / 2 > naive
    # fator de correção: sqrt((1/10 + 31/272) / (1/10)) ≈ 1,46
    assert (hi - lo) / 2 / naive == pytest.approx(np.sqrt((0.1 + 31 / 272) / 0.1), rel=1e-3)
    with pytest.raises(ValueError):
        corrected_resampled_ci([0.9], 10, 1)


# ------------------------------------------------------------------ resultados do notebook 03


def test_notebook_results_are_consistent(xy, splits):
    if not SUMMARY_JSON.is_file():
        pytest.skip("execute o notebook 03 para gerar o resumo")
    _, y = xy
    s = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert s["splits_sha256"] == splits_hash(splits, len(y))
    assert s["models"]["dummy"]["auc_mean"] == pytest.approx(0.5)
    assert 0.85 <= s["models"]["lr"]["auc_mean"] <= 0.95
    assert abs(s["sentinel"]["lr"]["outer_auc_mean"] - 0.5) < 0.05
    assert all(c["ok"] for c in s["checks"])


# ------------------------------------------------------------------ etapa 2.2: receitas e cache


@pytest.mark.parametrize("name", ["rf", "svm", "xgb", "lgbm", "cat"])
def test_all_specs_fit_and_predict_probabilities(xy, splits, name):
    from tcc_diag.tabular.models import SPECS

    X, y = xy
    s = splits[0]
    model = SPECS[name].build({}).fit(X.iloc[s.train], y.iloc[s.train])
    p = model.predict_proba(X.iloc[s.test])[:, 1]
    assert p.shape == (len(s.test),) and np.all((p >= 0) & (p <= 1))
    assert roc_auc_score(y.iloc[s.test], p) > 0.7  # sinal real com hiperparâmetros padrão


def test_spec_signature_tracks_recipe_changes():
    from tcc_diag.tabular.models import SPECS
    from tcc_diag.tabular.nested_cv import spec_signature

    sigs = {k: spec_signature(v) for k, v in SPECS.items()}
    assert len(set(sigs.values())) == len(sigs)  # receitas distintas → assinaturas distintas
    assert spec_signature(SPECS["xgb"]) == sigs["xgb"]  # estável
    changed = ModelSpec("lr", SPECS["lr"].build, space=lambda t: {"C": t.suggest_float("C", 1, 2)})
    assert spec_signature(changed) != sigs["lr"]


def test_run_or_load_uses_cache_only_when_protocol_matches(xy, splits, tmp_path):
    from tcc_diag.tabular.nested_cv import run_or_load

    X, y = xy
    a, cached_a = run_or_load(LR, X, y, splits[:2], tmp_path, n_trials=2, n_jobs=1)
    b, cached_b = run_or_load(LR, X, y, splits[:2], tmp_path, n_trials=2, n_jobs=1)
    assert not cached_a and cached_b
    cols = [c for c in a.folds.columns if c != "seconds"]
    pd.testing.assert_frame_equal(a.folds[cols], b.folds[cols], check_dtype=False)
    _, cached_c = run_or_load(LR, X, y, splits[:2], tmp_path, n_trials=3, n_jobs=1)
    assert not cached_c  # protocolo diferente (n_trials) → reexecuta
    _, cached_d = run_or_load(LR, X, y, splits[:2], tmp_path, n_trials=3, n_jobs=1, force=True)
    assert not cached_d


def test_sentinel_or_load_cache(xy, tmp_path):
    from tcc_diag.tabular.nested_cv import sentinel_or_load

    X, y = xy
    kw = {"n_permutations": 1, "n_trials": 2, "n_splits": 3, "n_jobs": 1}
    a, ca = sentinel_or_load(LR, X, y, tmp_path, **kw)
    b, cb = sentinel_or_load(LR, X, y, tmp_path, **kw)
    assert not ca and cb and len(a) == len(b) == 3


def test_notebook_03b_results_are_consistent(xy, splits):
    path = METRICS_DIR / "03b_cv_aninhada_modelos_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 03b para gerar o resumo")
    _, y = xy
    s = json.loads(path.read_text(encoding="utf-8"))
    assert s["splits_sha256"] == splits_hash(splits, len(y))
    for m in ("lr", "svm", "rf", "xgb", "lgbm", "cat"):
        assert 0.85 <= s["models"][m]["auc_mean"] <= 0.95
    assert all(c["ok"] for c in s["checks"])
