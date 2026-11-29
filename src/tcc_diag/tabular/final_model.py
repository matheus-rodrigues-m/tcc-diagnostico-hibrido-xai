"""Modelo cardíaco final: ajuste em todos os dados, recalibração, limiares e artefato (etapa 2.5).

Receita, idêntica ao que a CV aninhada avaliou (etapas 2.1–2.4):
1. hiperparâmetros: a mesma busca Optuna/TPE (50 tentativas, CV 5-fold, AUC) nos 303 pacientes;
2. modelo: Pipeline (pré-processamento + LR) reajustado nos 303 com esses hiperparâmetros;
3. recalibração Platt + sexo e limiares da zona equívoca: ajustados em predições fora-da-amostra
   de uma CV estratificada 5-fold × 10 repetições sobre os 303. Nunca nas predições de treino,
   que seriam otimistas (Kuhn & Johnson, p. 425).

O desempenho esperado do modelo final é o estimado pela CV aninhada, não o do ajuste nos 303.

O mesmo objeto `HeartRiskModel` é usado na avaliação e na interface (Sculley et al. 2015, p. 5).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from tcc_diag.tabular.evaluation import (
    LogisticRecalibrator,
    sensitivity_threshold,
    specificity_threshold,
)
from tcc_diag.tabular.nested_cv import N_TRIALS, SEED, ModelSpec, tune
from tcc_diag.tabular.preprocessing import FEATURES

ZONES = ("baixo risco", "indeterminado", "alto risco")
TARGET_SENS_LOW = 0.95  # faixa de baixo risco: perde ≤ 5% dos doentes (nas predições OOF)
TARGET_SPEC_HIGH = 0.90  # faixa de alto risco: ≤ 10% dos sadios
BINARY_THRESHOLD = 0.5  # D2.20: 0,5 sobre a probabilidade calibrada


@dataclass
class HeartRiskModel:
    """Modelo pronto para uso: probabilidade calibrada, decisão binária e três faixas de risco."""

    pipeline: object
    recalibrator: LogisticRecalibrator
    t_low: float
    t_high: float
    params: dict
    metadata: dict = field(default_factory=dict)
    threshold: float = BINARY_THRESHOLD
    # Variáveis exigidas na entrada. Modelo completo: as 13; reduzido (2.5b): sem `ca` e `thal`.
    features: tuple[str, ...] = tuple(FEATURES)

    def _check(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(f"colunas ausentes: {missing}")
        if X["sex"].isna().any() or not X["sex"].isin([0, 1]).all():
            raise ValueError("`sex` deve ser 0 (feminino) ou 1 (masculino), sem ausentes")
        return X[list(self.features)]

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilidade do modelo antes da recalibração (uso interno e auditoria)."""
        return self.pipeline.predict_proba(self._check(X))[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilidade calibrada (Platt + sexo) de doença coronariana (num > 0)."""
        X = self._check(X)
        return self.recalibrator.transform(self.predict_proba_raw(X), group=X["sex"].to_numpy())

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def predict_zone(self, X: pd.DataFrame) -> np.ndarray:
        """'baixo risco' (p < t_low), 'indeterminado' ou 'alto risco' (p ≥ t_high)."""
        p = self.predict_proba(X)
        idx = np.where(p < self.t_low, 0, np.where(p >= self.t_high, 2, 1))
        return np.asarray(ZONES, dtype=object)[idx]


def oof_predictions(
    spec: ModelSpec, params: dict, X: pd.DataFrame, y: pd.Series, *, n_splits=5, n_repeats=10,
    seed: int = SEED,
) -> pd.DataFrame:  # fmt: skip
    """Predições fora-da-amostra empilhadas (cada paciente aparece `n_repeats` vezes)."""
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    parts = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        m = spec.build(params).fit(X.iloc[tr], y.iloc[tr])
        parts.append(pd.DataFrame({
            "repeat": i // n_splits, "row": te, "y": y.iloc[te].to_numpy(),
            "sex": X["sex"].iloc[te].to_numpy(), "proba": m.predict_proba(X.iloc[te])[:, 1],
        }))  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def train_final_model(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    seed: int = SEED,
    n_trials: int = N_TRIALS,
    features: tuple[str, ...] = tuple(FEATURES),
) -> tuple[HeartRiskModel, pd.DataFrame]:
    """Ajusta o modelo final segundo a receita do módulo. Devolve o modelo e as predições OOF.

    `features` são as variáveis exigidas na entrada (todas as 13, ou o subconjunto do reduzido).
    """
    X = X.reset_index(drop=True)[list(features)]
    y = y.reset_index(drop=True)
    params, inner_auc, _ = tune(spec, X, y, seed=seed, n_trials=n_trials)
    pipeline = spec.build(params).fit(X, y)
    oof = oof_predictions(spec, params, X, y, seed=seed)
    recal = LogisticRecalibrator().fit(oof["proba"], oof["y"], group=oof["sex"])
    oof["proba_cal"] = recal.transform(oof["proba"], group=oof["sex"])
    t_low = sensitivity_threshold(oof["y"], oof["proba_cal"], TARGET_SENS_LOW)
    t_high = specificity_threshold(oof["y"], oof["proba_cal"], TARGET_SPEC_HIGH)
    if t_low >= t_high:
        raise RuntimeError(f"limiares cruzados: t_low={t_low:.3f} ≥ t_high={t_high:.3f}")
    model = HeartRiskModel(
        pipeline=pipeline, recalibrator=recal, t_low=t_low, t_high=t_high, params=params,
        features=tuple(features),
        metadata={"model": spec.name, "inner_auc_full_data": inner_auc, "seed": seed,
                  "n_trials": n_trials, "oof": "RepeatedStratifiedKFold 5 × 10"},
    )  # fmt: skip
    return model, oof


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model(model: HeartRiskModel, path: Path) -> str:
    """Grava com joblib e devolve o SHA-256 do arquivo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return sha256_file(path)


def load_model(path: Path, expected_sha256: str | None = None) -> HeartRiskModel:
    """Carrega o artefato; se `expected_sha256` for dado, recusa arquivos alterados."""
    path = Path(path)
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError(f"SHA-256 de {path.name} não confere com o manifesto")
    model = joblib.load(path)
    if not isinstance(model, HeartRiskModel):
        raise TypeError(f"objeto inesperado em {path.name}: {type(model).__name__}")
    return model
