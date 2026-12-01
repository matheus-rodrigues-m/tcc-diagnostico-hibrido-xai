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
    return lr_shap_from_reference(pipeline, X, lr_shap_reference(pipeline, background),
                                  recalibrator=recalibrator)


def lr_shap_reference(pipeline, background: pd.DataFrame) -> dict:
    """O que o SHAP linear usa do conjunto de referência: a média de cada coluna pré-processada
    e a fração de homens (etapa 7.1). Guardar só isto permite explicar na interface sem os
    dados de treino, com o mesmo resultado de `lr_shap(..., background)`."""
    Zb = pipeline.named_steps["prep"].transform(background)
    return {"columns": list(Zb.columns), "mu": Zb.to_numpy().mean(axis=0).tolist(),
            "sex_mean": float(background["sex"].to_numpy(float).mean()), "n": len(background)}


def lr_shap_from_reference(pipeline, X: pd.DataFrame, ref: dict, recalibrator=None):
    """`lr_shap` com a referência pré-calculada (`lr_shap_reference`)."""
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    Z = prep.transform(X)
    if list(Z.columns) != ref["columns"]:
        raise ValueError("referência do SHAP calculada para outras colunas")
    beta, b0 = model.coef_[0], float(model.intercept_[0])
    mu = np.asarray(ref["mu"], dtype=float)
    phi = (Z.to_numpy() - mu) * beta
    base = b0 + float(mu @ beta)
    margin = Z.to_numpy() @ beta + b0
    if recalibrator is not None:
        a, b, c = map(float, recalibrator.coef_)
        sex, sex_bg = X["sex"].to_numpy(float), ref["sex_mean"]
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


# ---------------------------------------------------------------- etapa 3.2: demais modelos


def logit_of(pipeline):
    """f(X) = logit da probabilidade prevista (escala comum de log-odds para qualquer modelo)."""

    def f(A):
        X = A if isinstance(A, pd.DataFrame) else pd.DataFrame(A, columns=FEATURES)
        p = np.clip(pipeline.predict_proba(X[FEATURES])[:, 1], 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))

    return f


def permutation_shap(pipeline, X: pd.DataFrame, background: pd.DataFrame, *, seed: int = 0,
                     max_evals: int = 2 * 13 * 10 + 1):  # fmt: skip
    """SHAP *interventional* agnóstico pelo método de permutação (Molnar, `shap.qmd` l. 251–282).

    Usado na SVM (sem algoritmo exato) e na RF (o TreeSHAP interventional do `shap` 0.54 erra a
    soma com o scikit-learn 1.9; ver notebook 05b). A acurácia local é exata por construção, e
    para modelos aditivos o resultado é o Shapley exato (verificado na LR).

    Returns:
        (phi: DataFrame n × 13 variáveis originais, base: ndarray n, margin: ndarray n).
    """
    import shap

    f = logit_of(pipeline)
    masker = shap.maskers.Independent(background[FEATURES], max_samples=len(background))
    ex = shap.PermutationExplainer(lambda A: f(A), masker, seed=seed)
    sv = ex(X[FEATURES], max_evals=max_evals, silent=True)
    phi = pd.DataFrame(sv.values, columns=FEATURES, index=X.index)
    return phi, np.asarray(sv.base_values, float), f(X)


def tree_shap(pipeline, X: pd.DataFrame, background: pd.DataFrame):
    """TreeSHAP *interventional* (XGBoost, LightGBM) na margem, sobre as colunas pré-processadas.

    O XGBoost armazena valores em float32: a soma tem erro ~1e-6 (aritmética da biblioteca).
    """
    import shap

    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    Z, Zb = prep.transform(X), prep.transform(background)
    te = shap.TreeExplainer(model, data=Zb, feature_perturbation="interventional",
                            model_output="raw")  # fmt: skip
    sv = te(Z, check_additivity=False)
    name = type(model).__name__
    margin = (model.predict(Z, output_margin=True) if name == "XGBClassifier"
              else model.predict(Z, raw_score=True))  # fmt: skip
    phi = pd.DataFrame(sv.values, columns=Z.columns, index=X.index)
    return phi, float(np.ravel(sv.base_values)[0]), np.asarray(margin, float)


def additivity_error_vec(phi: pd.DataFrame, base, margin) -> float:
    """Como `additivity_error`, mas aceita um valor base por paciente."""
    return float(np.abs(phi.to_numpy().sum(axis=1) + np.asarray(base) - np.asarray(margin)).max())


def topk_agreement(phi_a: pd.DataFrame, phi_b: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Concordância LOCAL entre dois modelos, por paciente: Jaccard do top-k (|φ|), mesmo top-1 e
    ρ de Spearman entre os vetores de contribuição (com sinal)."""
    A, B = phi_a[FEATURES].to_numpy(), phi_b[FEATURES].to_numpy()
    rows = []
    for a, b in zip(A, B, strict=True):
        ta, tb = set(np.argsort(-np.abs(a))[:k]), set(np.argsort(-np.abs(b))[:k])
        rows.append({"jaccard_topk": len(ta & tb) / len(ta | tb),
                     "same_top1": int(np.argmax(np.abs(a)) == np.argmax(np.abs(b))),
                     "spearman": stats.spearmanr(a, b).statistic})  # fmt: skip
    return pd.DataFrame(rows, index=phi_a.index)


# ---------------------------------------------------------------- etapa 3.3: casos fora-da-amostra


def out_of_fold_case(spec, X: pd.DataFrame, y: pd.Series, split, params: dict, rows, *,
                     seed: int = 42, target_sens_low: float = 0.95,
                     target_spec_high: float = 0.90) -> dict:  # fmt: skip
    """Explica pacientes do fold de TESTE com o modelo do próprio fold (que não os viu).

    Reproduz o procedimento aninhado da etapa 2.4: modelo ajustado no treino do fold com os
    hiperparâmetros do fold; recalibração Platt + sexo e limiares das três faixas ajustados nas
    predições internas do treino do fold. A probabilidade explicada é a mesma das métricas
    aninhadas.

    Returns:
        dict com phi (DataFrame linhas × 13 variáveis, log-odds recalibrado), base, margin,
        proba, t_low, t_high.
    """
    from tcc_diag.tabular.evaluation import (
        LogisticRecalibrator,
        _inner_oof_one,
        sensitivity_threshold,
        specificity_threshold,
    )

    rows = list(rows)
    if set(rows) - set(split.test):
        raise ValueError("os pacientes explicados precisam estar no fold de teste")
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    inner = _inner_oof_one(spec, X, y, split, params, seed, 5)
    sex = X["sex"].to_numpy()
    rec = LogisticRecalibrator().fit(inner["proba"], inner["y"], group=sex[inner["row"]])
    pin = rec.transform(inner["proba"], group=sex[inner["row"]])
    t_lo = sensitivity_threshold(inner["y"], pin, target_sens_low)
    t_hi = specificity_threshold(inner["y"], pin, target_spec_high)
    pipe = spec.build(params).fit(X.iloc[split.train], y.iloc[split.train])
    phi, base, margin = lr_shap(pipe, X.iloc[rows], X.iloc[split.train], recalibrator=rec)
    return {
        "phi": group_by_feature(phi), "base": base, "margin": margin,
        "proba": 1 / (1 + np.exp(-margin)), "t_low": min(t_lo, t_hi), "t_high": max(t_lo, t_hi),
    }  # fmt: skip


# ------------------------------------------------ rótulos clínicos (relatórios e interface)

FEATURE_LABELS: dict[str, str] = {
    "age": "idade", "sex": "sexo", "cp": "tipo de dor torácica", "trestbps": "PA em repouso",
    "chol": "colesterol", "fbs": "glicemia de jejum > 120", "restecg": "ECG em repouso",
    "thalach": "FC máxima no esforço", "exang": "angina no esforço", "oldpeak": "depressão do ST",
    "slope": "inclinação do ST", "ca": "vasos na fluoroscopia", "thal": "cintilografia",
}  # fmt: skip
_CODES: dict[str, dict[int, str]] = {
    "sex": {0: "feminino", 1: "masculino"},
    "cp": {1: "angina típica", 2: "angina atípica", 3: "dor não anginosa", 4: "assintomática"},
    "fbs": {0: "não", 1: "sim"},
    "restecg": {0: "normal", 1: "alteração ST-T", 2: "hipertrofia VE"},
    "exang": {0: "não", 1: "sim"},
    "slope": {1: "ascendente", 2: "plano", 3: "descendente"},
    "thal": {3: "normal", 6: "defeito fixo", 7: "defeito reversível"},
}
CODES = _CODES  # nomes das categorias, para a interface (D3.11, D3.19)
_UNITS = {
    "age": " anos", "trestbps": " mmHg", "chol": " mg/dL", "thalach": " bpm", "oldpeak": " mm",
}  # fmt: skip


def format_value(feature: str, value) -> str:
    """Valor clínico legível em português (ex.: cp = 4 → "assintomática"; chol → "243 mg/dL")."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "não informado"
    if feature in _CODES:
        return _CODES[feature].get(int(value), str(value))
    if feature == "ca":
        return f"{int(value)} vaso(s)"
    v = float(value)
    txt = f"{v:.1f}".replace(".", ",") if feature == "oldpeak" else f"{v:.0f}"
    return txt + _UNITS.get(feature, "")
