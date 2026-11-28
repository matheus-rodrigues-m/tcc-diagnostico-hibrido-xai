"""Especificações dos modelos tabulares para a CV aninhada (etapa 2.1: Dummy e LR).

Cada `ModelSpec` junta o pré-processamento da família (etapa 1.2) e o estimador num único
Pipeline. O mesmo objeto é usado no treino e na inferência, o que evita *training-serving skew*
(Sculley et al. 2015, p. 5). A etapa 2.2 acrescenta RF, SVM, XGBoost, LightGBM e CatBoost.
"""

from __future__ import annotations

import optuna
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tcc_diag.tabular.nested_cv import SEED, ModelSpec
from tcc_diag.tabular.preprocessing import make_preprocessor

# ---------------------------------------------------------------- Dummy (piso de desempenho)


def build_dummy(params: dict) -> Pipeline:
    """Prevê sempre a prevalência do treino. AUC = 0,5 por construção (piso de referência)."""
    return Pipeline([
        ("prep", make_preprocessor("rf")),
        ("model", DummyClassifier(strategy="prior")),
    ])  # fmt: skip


DUMMY = ModelSpec("dummy", build_dummy, space=None)

# ---------------------------------------------------------------- Regressão logística

# Faixa de C (inverso da regularização): 1e-3 encolhe quase todos os coeficientes; 1e2 é
# praticamente sem penalização com 22 colunas padronizadas e ~270 pacientes.
LR_C_RANGE = (1e-3, 1e2)


def build_lr(params: dict) -> Pipeline:
    """LR regularizada (L1 ou L2) sobre o pré-processamento da família 'linear'.

    `liblinear` resolve L1 e L2 de forma determinística. No scikit-learn 1.9 o tipo de
    penalidade é dado por `l1_ratio` (0 = L2, 1 = L1), porque `penalty` está obsoleto.
    """
    return Pipeline([
        ("prep", make_preprocessor("linear", yeo_johnson=params.get("yeo_johnson", False))),
        ("model", LogisticRegression(
            C=params.get("C", 1.0),
            l1_ratio=1.0 if params.get("penalty", "l2") == "l1" else 0.0,
            solver="liblinear",
            max_iter=5000,
            random_state=SEED,
        )),
    ])  # fmt: skip


def space_lr(trial: optuna.Trial) -> dict:
    return {
        "C": trial.suggest_float("C", *LR_C_RANGE, log=True),
        "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
        # D1.13: padronização simples × Yeo-Johnson decidido pela CV interna.
        "yeo_johnson": trial.suggest_categorical("yeo_johnson", [False, True]),
    }


LR = ModelSpec("lr", build_lr, space=space_lr)

SPECS: dict[str, ModelSpec] = {s.name: s for s in (DUMMY, LR)}
