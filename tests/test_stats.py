"""Etapa 2.3 — testes das funções estatísticas (DeLong, t corrigido, t bayesiano correlacionado)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score

from tcc_diag.stats import (
    bayesian_correlated_ttest,
    corrected_paired_ttest,
    corrected_resampled_ci,
    corrected_se,
    delong_test,
    hanley_mcneil_ci,
    wilson_ci,
)


def _delong_bruteforce(y, p1, p2):
    """DeLong pela definição: componentes estruturais V10/V01 calculadas par a par (O(m·n))."""
    y = np.asarray(y)
    out = []
    for p in (p1, p2):
        pos, neg = p[y == 1], p[y == 0]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        out.append((psi.mean(), psi.mean(axis=1), psi.mean(axis=0)))
    (a1, v10_1, v01_1), (a2, v10_2, v01_2) = out
    m, n = len(v10_1), len(v01_1)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    s = s10 / m + s01 / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    return a1, a2, np.sqrt(var)


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 150)
    p1 = np.clip(0.35 * y + rng.normal(0.3, 0.2, 150), 0, 1).round(2)  # com empates
    p2 = np.clip(0.25 * y + rng.normal(0.35, 0.2, 150), 0, 1).round(2)
    return y, p1, p2


def test_delong_matches_bruteforce_and_sklearn(scores):
    y, p1, p2 = scores
    r = delong_test(y, p1, p2)
    a1, a2, se = _delong_bruteforce(y, p1, p2)
    assert r["auc1"] == pytest.approx(roc_auc_score(y, p1)) == pytest.approx(a1)
    assert r["auc2"] == pytest.approx(a2)
    assert r["se"] == pytest.approx(se, rel=1e-9)
    assert r["p"] == pytest.approx(2 * stats.norm.sf(abs(r["diff"] / se)))


def test_delong_identical_predictions(scores):
    y, p1, _ = scores
    r = delong_test(y, p1, p1)
    assert r["diff"] == 0 and r["p"] == 1.0


def test_delong_needs_both_classes():
    with pytest.raises(ValueError):
        delong_test([1, 1, 1, 0], [0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1])


def test_corrected_ttest_matches_formula():
    d = np.array([0.01, -0.02, 0.03, 0.0, 0.015, -0.005, 0.02, 0.01, -0.01, 0.025])
    mean, t, p = corrected_paired_ttest(d, n_train=272, n_test=31)
    se = np.sqrt((1 / 10 + 31 / 272) * d.var(ddof=1))
    assert mean == pytest.approx(d.mean()) and t == pytest.approx(d.mean() / se)
    assert p == pytest.approx(2 * stats.t.sf(abs(t), 9))
    assert corrected_se(d, 272, 31) == pytest.approx(se)
    # coerente com o IC corrigido da etapa 2.1
    m, lo, hi = corrected_resampled_ci(d, 272, 31)
    assert (hi - m) == pytest.approx(stats.t.ppf(0.975, 9) * se)
    assert corrected_paired_ttest(np.zeros(5), 10, 2) == (0.0, 0.0, 1.0)


def test_bayesian_ttest_properties():
    rng = np.random.default_rng(1)
    big = 0.05 + rng.normal(0, 0.01, 30)
    r = bayesian_correlated_ttest(big, 272, 31, rope=0.01)
    assert r["p_right"] > 0.95 and abs(sum(r.values()) - 1) < 1e-12
    sym = bayesian_correlated_ttest(-big, 272, 31, rope=0.01)
    assert sym["p_left"] == pytest.approx(r["p_right"])
    tiny = rng.normal(0, 0.001, 30)
    assert bayesian_correlated_ttest(tiny, 272, 31, rope=0.01)["p_rope"] > 0.95
    assert bayesian_correlated_ttest(np.zeros(30), 272, 31)["p_rope"] == 1.0


def test_notebook_04_champion_and_checks():
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / "04_comparacao_campeao_resumo.json"
    if not path.is_file():
        pytest.skip("execute o notebook 04 para gerar o resumo")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert s["campeao"]["modelo"] == "lr" and s["campeao"]["mesmo_campeao_nas_duas_variantes"]
    assert s["friedman"]["auc"]["p"] > 0.05
    assert all(c["ok"] for c in s["checks"])


def test_wilson_ci_reference_values_and_statsmodels():
    """Fase 8: IC de Wilson (Brown, Cai & DasGupta 2001) para proporções sem IC gravado."""
    from statsmodels.stats.proportion import proportion_confint

    lo, hi = wilson_ci(8, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.4902, 0.9433)  # valor de tabela
    assert wilson_ci(0, 10)[0] == 0.0 and round(wilson_ci(0, 10)[1], 4) == 0.2775
    assert wilson_ci(10, 10)[1] == pytest.approx(1.0)
    for k, n in [(1, 7), (170, 1073), (15, 170), (3000, 3000)]:
        assert wilson_ci(k, n) == pytest.approx(proportion_confint(k, n, method="wilson"))
    with pytest.raises(ValueError):
        wilson_ci(5, 0)
    with pytest.raises(ValueError):
        wilson_ci(6, 5)


def test_hanley_mcneil_table_value_and_bootstrap():
    """Fase 8: IC da AUC sem as predições (Hanley & McNeil 1982), onde elas não foram gravadas."""
    # Tabela II do artigo: AUC 0,90 com 50 positivos e 50 negativos → EP 0,032
    lo, hi = hanley_mcneil_ci(0.9, 50, 50)
    assert round((hi - lo) / 2 / stats.norm.ppf(0.975), 3) == 0.032
    # mais casos → IC mais estreito; limites em [0, 1]
    assert hanley_mcneil_ci(0.9, 500, 500)[1] - hanley_mcneil_ci(0.9, 500, 500)[0] < hi - lo
    assert hanley_mcneil_ci(0.999, 5, 5)[1] <= 1.0
    # é uma aproximação: com escores binormais, o EP fica perto do EP de bootstrap
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(300), np.zeros(400)].astype(int)
    p = np.r_[rng.normal(1.5, 1, 300), rng.normal(0, 1, 400)]
    auc = roc_auc_score(y, p)
    boot = []
    for _ in range(400):
        i = np.r_[rng.choice(300, 300), 300 + rng.choice(400, 400)]
        boot.append(roc_auc_score(y[i], p[i]))
    lo, hi = hanley_mcneil_ci(auc, 300, 400)
    assert lo < auc < hi
    assert 0.7 < ((hi - lo) / (2 * stats.norm.ppf(0.975))) / np.std(boot) < 1.4
    with pytest.raises(ValueError):
        hanley_mcneil_ci(0.8, 0, 10)
