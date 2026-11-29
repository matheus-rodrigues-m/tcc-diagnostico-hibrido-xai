"""Especificações dos modelos tabulares para a CV aninhada.

Etapa 2.1: Dummy e LR. Etapa 2.2: RF, SVM, XGBoost, LightGBM e CatBoost.

Cada `ModelSpec` junta o pré-processamento da família (etapa 1.2) e o estimador num único
Pipeline. O mesmo objeto é usado no treino e na inferência, o que evita *training-serving skew*
(Sculley et al. 2015, p. 5).

Todos os modelos rodam com 1 thread: o paralelismo fica no laço externo (um processo por fold).
As sementes são fixas, então os resultados não dependem do número de processos.
"""

from __future__ import annotations

import optuna
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from tcc_diag.tabular.nested_cv import SEED, ModelSpec
from tcc_diag.tabular.preprocessing import CATBOOST_CAT_FEATURES, make_preprocessor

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

# ---------------------------------------------------------------- Random Forest

RF_TREES = 1000  # Kuhn p. 200: "pelo menos 1.000 árvores"; mais árvores não sobreajustam


def build_rf(params: dict) -> Pipeline:
    """RF sobre as 22 colunas da família 'rf'. `max_features` = mtry (Kuhn p. 199)."""
    return Pipeline([
        ("prep", make_preprocessor("rf")),
        ("model", RandomForestClassifier(
            n_estimators=RF_TREES,
            max_features=params.get("max_features", 4),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            n_jobs=1,
            random_state=SEED,
        )),
    ])  # fmt: skip


def space_rf(trial: optuna.Trial) -> dict:
    return {
        # mtry de 1 a P (22 colunas). Kuhn (p. 199) sugere 2..P; a 1ª rodada (2..22) escolheu
        # mtry = 2 em 21/30 folds, no limite, então a faixa foi estendida até o mínimo natural.
        "max_features": trial.suggest_int("max_features", 1, 22),
        # folhas maiores suavizam as probabilidades em n pequeno
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
    }


RF = ModelSpec("rf", build_rf, space=space_rf)

# ---------------------------------------------------------------- SVM (kernel RBF)

SVM_C_RANGE = (2.0**-3, 2.0**8)  # Kuhn p. 75 explora 2^-2 a 2^7; ampliado uma potência
SVM_GAMMA_RANGE = (1e-4, 1.0)


def build_svm(params: dict) -> Pipeline:
    """SVM-RBF com probabilidades por Platt.

    No scikit-learn 1.9, `SVC(probability=True)` está obsoleto; a recomendação oficial é
    `CalibratedClassifierCV(SVC(), ensemble=False)`. A sigmoide é monotônica na função de decisão,
    então a AUC é a mesma da SVM pura; só as probabilidades (Brier) dependem dela.
    """
    svc = SVC(kernel="rbf", C=params.get("C", 1.0), gamma=params.get("gamma", "scale"))
    return Pipeline([
        ("prep", make_preprocessor("linear", yeo_johnson=params.get("yeo_johnson", False))),
        ("model", CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False)),
    ])  # fmt: skip


def space_svm(trial: optuna.Trial) -> dict:
    return {
        "C": trial.suggest_float("C", *SVM_C_RANGE, log=True),
        "gamma": trial.suggest_float("gamma", *SVM_GAMMA_RANGE, log=True),
        "yeo_johnson": trial.suggest_categorical("yeo_johnson", [False, True]),  # D1.13
    }


SVM = ModelSpec("svm", build_svm, space=space_svm)

# ---------------------------------------------------------------- Boosting: espaço comum
# Kuhn (p. 205–206): profundidade, número de árvores e *shrinkage* são os parâmetros centrais;
# subamostragem de linhas e colunas reduz variância (Chen & Guestrin 2016, §2.3).


def _space_boosting(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


# ---------------------------------------------------------------- XGBoost


def build_xgb(params: dict) -> Pipeline:
    """XGBoost com NaN nativo (família 'gbm'; Chen & Guestrin §3.4)."""
    return Pipeline([
        ("prep", make_preprocessor("gbm")),
        ("model", XGBClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 3),
            min_child_weight=params.get("min_child_weight", 1.0),
            subsample=params.get("subsample", 1.0),
            colsample_bytree=params.get("colsample_bytree", 1.0),
            reg_lambda=params.get("reg_lambda", 1.0),
            tree_method="hist",
            n_jobs=1,
            random_state=SEED,
        )),
    ])  # fmt: skip


def space_xgb(trial: optuna.Trial) -> dict:
    return {
        **_space_boosting(trial),
        "max_depth": trial.suggest_int("max_depth", 1, 6),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0, log=True),
    }


XGB = ModelSpec("xgb", build_xgb, space=space_xgb)

# ---------------------------------------------------------------- LightGBM


def build_lgbm(params: dict) -> Pipeline:
    """LightGBM com NaN nativo.

    O LightGBM cresce as árvores folha a folha (Ke et al. 2017, p. 6). Com 303 pacientes, isso
    sobreajusta fácil, então `num_leaves` é pequeno e `min_child_samples` é ajustado.
    """
    return Pipeline([
        ("prep", make_preprocessor("gbm")),
        ("model", LGBMClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.1),
            num_leaves=params.get("num_leaves", 8),
            min_child_samples=params.get("min_child_samples", 10),
            subsample=params.get("subsample", 1.0),
            subsample_freq=1,
            colsample_bytree=params.get("colsample_bytree", 1.0),
            reg_lambda=params.get("reg_lambda", 0.0),
            n_jobs=1,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )),
    ])  # fmt: skip


def space_lgbm(trial: optuna.Trial) -> dict:
    return {
        **_space_boosting(trial),
        "num_leaves": trial.suggest_int("num_leaves", 2, 16),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
    }


LGBM = ModelSpec("lgbm", build_lgbm, space=space_lgbm)

# ---------------------------------------------------------------- CatBoost


def build_cat(params: dict) -> Pipeline:
    """CatBoost com categorias nativas (família 'catboost').

    - `one_hot_max_size=4`: as categóricas têm ≤ 4 níveis, então viram one-hot interno em vez de
      *target statistics* (decisão D1.15; Prokhorenkova §3.1).
    - `boosting_type`: "Plain" na busca, por custo (12× mais rápido). O modo "Ordered" é testado
      como sensibilidade pareada no notebook 03b (Prokhorenkova p. 8: útil em dados pequenos).
    """
    return Pipeline([
        ("prep", make_preprocessor("catboost")),
        ("model", CatBoostClassifier(
            iterations=params.get("iterations", 300),
            learning_rate=params.get("learning_rate", 0.05),
            depth=params.get("depth", 4),
            l2_leaf_reg=params.get("l2_leaf_reg", 3.0),
            one_hot_max_size=4,
            boosting_type=params.get("boosting_type", "Plain"),
            cat_features=CATBOOST_CAT_FEATURES,
            random_seed=SEED,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )),
    ])  # fmt: skip


def space_cat(trial: optuna.Trial) -> dict:
    return {
        # 1ª rodada: depth 2–6 e learning_rate 0,01–0,3 deixaram depth = 2 em 15/30 folds (limite).
        # A faixa foi estendida até o mínimo natural (depth 1 = tocos) e o learning_rate até 0,003.
        "iterations": trial.suggest_int("iterations", 50, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.3, log=True),
        "depth": trial.suggest_int("depth", 1, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
    }


CAT = ModelSpec("cat", build_cat, space=space_cat)

# ---------------------------------------------------------------- modelos reduzidos (etapa 2.5b)
# Sem os dois exames extras: `ca` (fluoroscopia) e `thal` (cintilografia com tálio). `slope` fica,
# porque vem do mesmo teste ergométrico que `oldpeak`, `exang` e `thalach` (Detrano 1989, p. 304).
REDUCED_EXCLUDE: tuple[str, ...] = ("ca", "thal")


def build_lr_reduced(params: dict) -> Pipeline:
    """LR idêntica à do campeão, sem `ca` e `thal`."""
    return Pipeline([
        ("prep", make_preprocessor(
            "linear", yeo_johnson=params.get("yeo_johnson", False), exclude=REDUCED_EXCLUDE
        )),
        ("model", LogisticRegression(
            C=params.get("C", 1.0),
            l1_ratio=1.0 if params.get("penalty", "l2") == "l1" else 0.0,
            solver="liblinear",
            max_iter=5000,
            random_state=SEED,
        )),
    ])  # fmt: skip


def build_cat_reduced(params: dict) -> Pipeline:
    """CatBoost idêntica à da etapa 2.2, sem `ca` e `thal`."""
    cats = tuple(c for c in CATBOOST_CAT_FEATURES if c not in REDUCED_EXCLUDE)
    return Pipeline([
        ("prep", make_preprocessor("catboost", exclude=REDUCED_EXCLUDE)),
        ("model", CatBoostClassifier(
            iterations=params.get("iterations", 300),
            learning_rate=params.get("learning_rate", 0.05),
            depth=params.get("depth", 4),
            l2_leaf_reg=params.get("l2_leaf_reg", 3.0),
            one_hot_max_size=4,
            boosting_type="Plain",
            cat_features=cats,
            random_seed=SEED,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )),
    ])  # fmt: skip


LR_RED = ModelSpec("lr_red", build_lr_reduced, space=space_lr)
CAT_RED = ModelSpec("cat_red", build_cat_reduced, space=space_cat)

SPECS: dict[str, ModelSpec] = {
    s.name: s for s in (DUMMY, LR, RF, SVM, XGB, LGBM, CAT, LR_RED, CAT_RED)
}
