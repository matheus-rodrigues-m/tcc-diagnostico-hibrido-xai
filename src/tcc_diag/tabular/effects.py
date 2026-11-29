"""Efeitos das variáveis: ALE e PDP (Etapa 3.5).

- **PDP** (dependência parcial): fixa a variável num valor para TODOS os pacientes e faz a média
  das predições. Com variáveis correlacionadas, mistura combinações improváveis (ex.: 75 anos com
  FC máxima de 200 bpm) e pode distorcer o efeito (Molnar, `ale.qmd`, l. 17–29).
- **ALE** (*accumulated local effects*; Apley & Zhu 2020): divide a variável em intervalos pelos
  quantis e, DENTRO de cada intervalo, mede a diferença média da predição entre os extremos,
  usando só os pacientes daquele intervalo. Depois acumula e centra (média zero nos dados). Assim
  evita combinações improváveis (Molnar, l. 118, 246–298).

Ambos descrevem o MODELO, não o mundo (Carriero et al. 2025, p. 2–3). Num modelo aditivo, ALE e
PDP coincidem a menos de uma constante: é o teste de correção desta implementação.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Limites dos intervalos pelos quantis (sem repetição; variáveis com muitos empates, como a
    depressão do ST, ficam com menos intervalos)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))


def ale_1d(predict, X: pd.DataFrame, feature: str, *, n_bins: int = 10) -> pd.DataFrame:
    """ALE de primeira ordem de uma variável contínua.

    `predict(X) -> array` deve devolver uma saída por paciente (ex.: log-odds). Devolve, para cada
    limite de intervalo, o ALE centrado e o número de pacientes do intervalo que termina nele.
    """
    x = X[feature].to_numpy(dtype=float)
    ok = ~np.isnan(x)
    Xo, x = X.loc[ok], x[ok]
    edges = quantile_edges(x, n_bins)
    # intervalo k = (edges[k-1], edges[k]]; o mínimo entra no primeiro intervalo
    k = np.clip(np.searchsorted(edges, x, side="left"), 1, len(edges) - 1)
    lo, hi = Xo.copy(), Xo.copy()
    lo[feature], hi[feature] = edges[k - 1], edges[k]
    diff = np.asarray(predict(hi), dtype=float) - np.asarray(predict(lo), dtype=float)
    n = np.bincount(k, minlength=len(edges))[1:]
    local = np.bincount(k, weights=diff, minlength=len(edges))[1:] / np.maximum(n, 1)
    ale = np.concatenate([[0.0], np.cumsum(local)])
    # centragem: média do ALE nos pacientes (cada intervalo representado pelo ponto médio)
    mid = (ale[:-1] + ale[1:]) / 2
    ale = ale - (mid * n).sum() / n.sum()
    return pd.DataFrame({"x": edges, "ale": ale, "n": np.concatenate([[0], n])})


def pdp_1d(predict, X: pd.DataFrame, feature: str, grid) -> pd.DataFrame:
    """PDP: média da predição com a variável fixada em cada valor da grade, para todos."""
    out = []
    for g in np.asarray(grid, dtype=float):
        Xg = X.copy()
        Xg[feature] = g
        out.append(float(np.mean(predict(Xg))))
    return pd.DataFrame({"x": np.asarray(grid, dtype=float), "pdp": out})


def category_effects(phi: pd.DataFrame, X: pd.DataFrame, y: pd.Series,
                     feature: str) -> pd.DataFrame:
    """Para uma variável categórica: n, prevalência observada de doença e contribuição SHAP média
    por categoria. Mostra a direção por CATEGORIA, sem supor que o código numérico seja ordinal."""
    d = pd.DataFrame({"cat": X[feature], "phi": phi[feature], "y": y})
    g = d.groupby("cat", dropna=False).agg(n=("y", "size"), prevalencia=("y", "mean"),
                                            shap_medio=("phi", "mean"))
    return g
