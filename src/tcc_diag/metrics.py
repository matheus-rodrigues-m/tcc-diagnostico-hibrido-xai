"""Métricas de classificação binária, comuns aos módulos tabular e de visão.

- ROC-AUC é a métrica primária: não depende de limiar (Fawcett 2006, p. 864 e 868).
- MCC é co-primária no limiar operacional: só é alta quando as quatro células da matriz de
  confusão são boas (Chicco & Jurman 2020, p. 2–5).
- Brier e log-loss medem a qualidade das probabilidades, o que importa para a calibração
  (Kuhn & Johnson 2013, p. 249).

O limiar padrão de 0,5 é PROVISÓRIO. O limiar operacional é escolhido sem tocar no teste
(etapa 2.4 no tabular; etapa 5.4 nas imagens).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

METRIC_NAMES: tuple[str, ...] = (
    "auc", "brier", "log_loss", "accuracy", "sensitivity", "specificity",
    "ppv", "npv", "f1", "mcc",
)  # fmt: skip


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def binary_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    """Métricas de um conjunto de predições (rótulo positivo = 1).

    Args:
        y_true: rótulos 0/1.
        proba: probabilidade prevista da classe 1.
        threshold: limiar para as métricas que dependem de classe (padrão provisório 0,5).
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    if y_true.shape != proba.shape:
        raise ValueError(f"tamanhos diferentes: {y_true.shape} × {proba.shape}")
    if set(np.unique(y_true)) - {0, 1}:
        raise ValueError("y_true deve conter apenas 0 e 1")

    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "auc": float(roc_auc_score(y_true, proba)) if both_classes else float("nan"),
        "brier": float(brier_score_loss(y_true, proba)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "accuracy": _safe_div(tp + tn, tp + tn + fp + fn),
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "ppv": _safe_div(tp, tp + fp),
        "npv": _safe_div(tn, tn + fn),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
    }
