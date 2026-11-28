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
