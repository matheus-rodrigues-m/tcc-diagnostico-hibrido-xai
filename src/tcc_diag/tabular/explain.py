"""Explicações SHAP dos modelos tabulares (Fase 3).

Todas as explicações são EXATAS (nada de amostragem) e na escala de log-odds (margem), onde vale
a propriedade de acurácia local (Lundberg & Lee 2017, Propriedade 1, p. 4):

    f(x) = φ0 + Σ_j φ_j(x)       (φ0 = valor base = média da margem no conjunto de referência)

- **Regressão logística** (Linear SHAP; Lundberg & Lee 2017, Corolário 1, p. 6): com variáveis
  tratadas como independentes (versão *interventional*), φ_j = β_j · (z_j − E[z_j]), em que z é a
  coluna JÁ pré-processada (padronização ou Yeo-Johnson, one-hot). Como a LR é aditiva nas colunas,
  isto é o valor de Shapley exato do modelo.
- **Saída recalibrada** (Platt + sexo, etapa 2.4): logit p' = a + b·margem + c·sexo continua linear
  nas colunas. Logo, φ'_j = b·φ_j, mais c·(sexo − E[sexo]) na coluna `sex`. É a explicação exata do
  número que a interface mostra.
- **CatBoost** (TreeSHAP *interventional* com conjunto de referência; Lundberg et al. 2020, p. 59):
  calculado pela própria CatBoost (`get_feature_importance(type="ShapValues", reference_data=...)`).
  A CatBoost exige rótulos nos `Pool`s, mas eles NÃO entram no cálculo (verificado: rótulos
  diferentes dão valores idênticos).

Dummies do one-hot são somadas por variável original (`cp_1.0 + … + cp_4.0 → cp`). A soma
preserva a acurácia local, porque o SHAP é aditivo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import Pool
from scipy import stats

from tcc_diag.tabular.preprocessing import CATBOOST_CAT_FEATURES, FEATURES, original_feature


def group_by_feature(phi: pd.DataFrame) -> pd.DataFrame:
    """Soma as colunas de SHAP por variável clínica de origem (mantém a ordem de FEATURES)."""
    grouped = phi.T.groupby(original_feature).sum().T
    return grouped[[c for c in FEATURES if c in grouped.columns]]


def lr_shap(pipeline, X: pd.DataFrame, background: pd.DataFrame, recalibrator=None):
    """SHAP exato de um Pipeline (prep + LogisticRegression) na escala de log-odds.

    Args:
        pipeline: Pipeline AJUSTADO com passos "prep" e "model".
        X: pacientes a explicar (13 variáveis originais).
        background: conjunto de referência (normalmente o treino) que define E[z] e o valor base.
        recalibrator: `LogisticRecalibrator` com grupo (Platt + sexo). Se dado, explica a margem
            recalibrada (a saída da ferramenta) em vez da margem crua.

    Returns:
        (phi: DataFrame n × colunas pré-processadas, base: float, margin: ndarray n).
    """
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    Z, Zb = prep.transform(X), prep.transform(background)
    beta, b0 = model.coef_[0], float(model.intercept_[0])
    mu = Zb.to_numpy().mean(axis=0)
    phi = (Z.to_numpy() - mu) * beta
    base = b0 + float(mu @ beta)
    margin = Z.to_numpy() @ beta + b0
    if recalibrator is not None:
        a, b, c = map(float, recalibrator.coef_)
        sex, sex_bg = X["sex"].to_numpy(float), background["sex"].to_numpy(float).mean()
        phi = b * phi
        phi[:, list(Z.columns).index("sex")] += c * (sex - sex_bg)
        base = a + b * base + c * sex_bg
        margin = a + b * margin + c * sex
    return pd.DataFrame(phi, columns=Z.columns, index=X.index), base, margin


def _pools(pipeline, X, y, cats):
    frame = pipeline.named_steps["prep"]
    Z = frame.transform(X)
    # rótulo exigido pela API da CatBoost; não entra no cálculo do SHAP
    label = np.zeros(len(Z), int) if y is None else np.asarray(y)
    return Z, Pool(Z, label=label, cat_features=cats)


def catboost_shap(pipeline, X: pd.DataFrame, background: pd.DataFrame, y_background=None):
    """TreeSHAP *interventional* exato da CatBoost (log-odds), relativo ao conjunto de referência.

    Returns:
        (phi: DataFrame n × variáveis, base: float, margin: ndarray n).
    """
    model = pipeline.named_steps["model"]
    cats = [
        c
        for c in CATBOOST_CAT_FEATURES
        if c in pipeline.named_steps["prep"].transform(X.head(1)).columns
    ]
    Z, pool = _pools(pipeline, X, None, cats)
    yb = np.zeros(len(background), int) if y_background is None else y_background
    _, ref = _pools(pipeline, background, yb, cats)
    sv = model.get_feature_importance(pool, type="ShapValues", reference_data=ref)
    margin = model.predict(Pool(Z, cat_features=cats), prediction_type="RawFormulaVal")
    phi = pd.DataFrame(sv[:, :-1], columns=Z.columns, index=X.index)
    return phi, float(sv[0, -1]), margin


def catboost_interactions(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Valores de interação SHAP (TreeSHAP *path-dependent*; Lundberg et al. 2020, p. 59).

    Returns:
        array n × p × p; a diagonal são os efeitos principais e fora dela as interações.
    """
    model = pipeline.named_steps["model"]
    cats = [
        c
        for c in CATBOOST_CAT_FEATURES
        if c in pipeline.named_steps["prep"].transform(X.head(1)).columns
    ]
    _, pool = _pools(pipeline, X, None, cats)
    iv = model.get_feature_importance(pool, type="ShapInteractionValues")
    return iv[:, :-1, :-1]


def additivity_error(phi: pd.DataFrame, base: float, margin) -> float:
    """max |f(x) − (φ0 + Σφ)| — deve ser ~0 (acurácia local)."""
    return float(np.abs(phi.to_numpy().sum(axis=1) + base - np.asarray(margin)).max())


def importance(phi_grouped: pd.DataFrame) -> pd.Series:
    """Importância global = média de |SHAP| por variável (Lundberg et al. 2020)."""
    return phi_grouped.abs().mean().sort_values(ascending=False)


def rank_stability(importances: pd.DataFrame) -> dict[str, float]:
    """Concordância do ranking de importância entre folds (linhas = folds, colunas = variáveis).

    Returns:
        mediana, mínimo e percentil 5 do ρ de Spearman entre todos os pares de folds, e o W de
        Kendall (concordância de todos os folds ao mesmo tempo; 1 = rankings idênticos).
    """
    M = importances.to_numpy()
    rhos = [
        stats.spearmanr(M[i], M[j]).statistic for i in range(len(M)) for j in range(i + 1, len(M))
    ]
    R = np.apply_along_axis(stats.rankdata, 1, M)
    m, n = R.shape
    S = ((R.sum(axis=0) - m * (n + 1) / 2) ** 2).sum()
    W = 12 * S / (m**2 * (n**3 - n))
    return {"rho_median": float(np.median(rhos)), "rho_min": float(np.min(rhos)),
            "rho_p5": float(np.percentile(rhos, 5)), "kendall_w": float(W)}  # fmt: skip
