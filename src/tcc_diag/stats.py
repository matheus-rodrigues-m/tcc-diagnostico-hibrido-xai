"""Estatística sobre resultados de reamostragem.

Os folds de uma validação cruzada compartilham ~89% dos dados de treino (10-fold), então as
estimativas por fold NÃO são independentes. O desvio-padrão ingênuo subestima a incerteza e
um IC t comum fica estreito demais. A correção de Nadeau & Bengio (2003), estendida para a
CV k-fold repetida por Bouckaert & Frank (2004), infla a variância pelo fator
(1/J + n_teste/n_treino), em que J é o número total de folds (k × repetições).

Referências externas (não estão em `explore/`): Nadeau & Bengio 2003, Machine Learning 52,
239–281; Bouckaert & Frank 2004, PAKDD, LNCS 3056, 3–12.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def corrected_resampled_ci(
    scores, n_train: float, n_test: float, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Média e IC (1 − alpha) corrigido para scores de CV k-fold repetida.

    Args:
        scores: um valor por fold externo (J valores).
        n_train, n_test: tamanhos médios dos conjuntos de treino e de teste de cada fold.

    Returns:
        (média, limite inferior, limite superior).
    """
    s = np.asarray(scores, dtype=float)
    j = s.size
    if j < 2:
        raise ValueError("são necessários pelo menos 2 scores")
    mean = float(s.mean())
    var = float(s.var(ddof=1))
    se = np.sqrt((1.0 / j + n_test / n_train) * var)
    t = stats.t.ppf(1 - alpha / 2, df=j - 1)
    return mean, float(mean - t * se), float(mean + t * se)


def corrected_se(scores, n_train: float, n_test: float) -> float:
    """Erro-padrão corrigido (Nadeau–Bengio / Bouckaert–Frank) da média dos scores."""
    s = np.asarray(scores, dtype=float)
    return float(np.sqrt((1.0 / s.size + n_test / n_train) * s.var(ddof=1)))


def corrected_paired_ttest(diffs, n_train: float, n_test: float) -> tuple[float, float, float]:
    """Teste t pareado corrigido para CV k-fold repetida (Bouckaert & Frank 2004).

    Args:
        diffs: diferença (modelo A − modelo B) em cada fold, nos MESMOS folds.

    Returns:
        (média da diferença, estatística t, p bilateral). Diferenças todas iguais → p = 1.
    """
    d = np.asarray(diffs, dtype=float)
    se = corrected_se(d, n_train, n_test)
    if se == 0:
        return float(d.mean()), 0.0, 1.0
    t = float(d.mean() / se)
    p = float(2 * stats.t.sf(abs(t), df=d.size - 1))
    return float(d.mean()), t, p


def bayesian_correlated_ttest(
    diffs, n_train: float, n_test: float, rope: float = 0.01
) -> dict[str, float]:
    """Teste t bayesiano correlacionado (Corani & Benavoli 2015; Benavoli et al. 2017).

    A posteriori da diferença média é uma t de Student com média = média das diferenças e escala
    corrigida pela correlação entre folds, ρ = n_teste / (n_treino + n_teste). Com a ROPE (*region
    of practical equivalence*) ± `rope`, devolve:
        p_left  = P(Δ < −rope)  → B melhor
        p_rope  = P(|Δ| ≤ rope) → praticamente equivalentes
        p_right = P(Δ > rope)   → A melhor

    Referências externas: Corani & Benavoli 2015 (Machine Learning 100, 285–304);
    Benavoli et al. 2017 (JMLR 18, 1–36).
    """
    d = np.asarray(diffs, dtype=float)
    n = d.size
    rho = n_test / (n_train + n_test)
    mean, var = float(d.mean()), float(d.var(ddof=1))
    scale = np.sqrt((1.0 / n + rho / (1.0 - rho)) * var)
    if scale == 0:
        inside = abs(mean) <= rope
        return {
            "p_left": float(mean < -rope),
            "p_rope": float(inside),
            "p_right": float(mean > rope),
        }
    post = stats.t(df=n - 1, loc=mean, scale=scale)
    p_left = float(post.cdf(-rope))
    p_right = float(post.sf(rope))
    return {"p_left": p_left, "p_rope": 1.0 - p_left - p_right, "p_right": p_right}


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y_true, p1, p2) -> dict[str, float]:
    """Teste de DeLong para duas AUCs correlacionadas, nos mesmos pacientes (DeLong et al. 1988).

    Implementação rápida por *midranks* (Sun & Xu 2014). Kuhn & Johnson (p. 264) indicam o
    método para comparar curvas ROC formalmente.

    Returns:
        auc1, auc2, diff (auc1 − auc2), se, z, p (bilateral).
    """
    y = np.asarray(y_true).astype(int)
    preds = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        raise ValueError("são necessários ≥ 2 positivos e ≥ 2 negativos")
    tx = np.vstack([_midrank(r) for r in pos])
    ty = np.vstack([_midrank(r) for r in neg])
    both = preds[:, np.r_[np.flatnonzero(y == 1), np.flatnonzero(y == 0)]]
    tz = np.vstack([_midrank(r) for r in both])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if var <= 0:
        return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff, "se": 0.0,
                "z": 0.0, "p": 1.0}  # fmt: skip
    se = float(np.sqrt(var))
    z = diff / se
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff, "se": se, "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}  # fmt: skip


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """IC de Wilson (escore) para uma proporção k/n.

    Usado na Fase 8 para sensibilidade, especificidade e frações cujo IC não foi gravado. O
    intervalo de Wald (p ± z·EP) tem cobertura ruim perto de 0 e 1 e com n pequeno, justamente
    onde estão vários resultados do TCC (sensibilidade 0,088 no VinDr; recusa de 100% no
    portão); o de Wilson mantém a cobertura perto da nominal (Brown, Cai & DasGupta 2001,
    Statistical Science 16(2), 101–133; Wilson 1927, JASA 22, 209–212).
    """
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"proporção inválida: {k}/{n}")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    meia = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return float(max(0.0, centro - meia)), float(min(1.0, centro + meia))


def hanley_mcneil_ci(
    auc: float, n_pos: int, n_neg: int, alpha: float = 0.05
) -> tuple[float, float]:
    """IC aproximado da AUC só com a AUC e os tamanhos das classes (Hanley & McNeil 1982,
    Radiology 143, 29–36, eq. 2).

    Usado na Fase 8 apenas onde as predições não foram gravadas (por exemplo, o modelo reduzido
    nos outros centros do UCI); onde há predições, vale o IC gravado (DeLong ou bootstrap).
    Supõe escores com distribuição exponencial; é mais largo ou mais estreito que o DeLong
    conforme os dados, por isso a tabela indica o método.
    """
    if n_pos < 1 or n_neg < 1 or not 0 <= auc <= 1:
        raise ValueError("AUC em [0, 1] e pelo menos 1 caso de cada classe")
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (
        n_pos * n_neg)
    z = stats.norm.ppf(1 - alpha / 2)
    se = float(np.sqrt(max(var, 0.0)))
    return float(max(0.0, auc - z * se)), float(min(1.0, auc + z * se))
