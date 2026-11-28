"""Treina o modelo cardíaco final (etapa 2.5) e grava artefato, manifesto e predições de referência.

Uso:
    python scripts/train_heart_final.py

Saídas:
    models/heart/heart_lr.joblib           artefato (fora do git; regenerável por este script)
    models/heart/manifest.json             SHA-256, hiperparâmetros, recalibração, limiares,
                                           desempenho esperado (CV aninhada) e versões
    models/heart/golden_predictions.csv    predições de referência nos 303 pacientes (testes de
                                           recarga e paridade em tests/test_heart_final_model.py)
    reports/metrics/heart_final_oof.csv    predições OOF usadas na recalibração e nos limiares
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import date
from importlib.metadata import version

import pandas as pd

from tcc_diag.paths import HEART_MODELS_DIR, HEART_RAW_DIR, METRICS_DIR
from tcc_diag.tabular.data import CLEVELAND_FILE, load_cleveland_raw
from tcc_diag.tabular.final_model import (
    BINARY_THRESHOLD,
    TARGET_SENS_LOW,
    TARGET_SPEC_HIGH,
    save_model,
    sha256_file,
    train_final_model,
)
from tcc_diag.tabular.models import LR
from tcc_diag.tabular.nested_cv import outer_splits, spec_signature, splits_hash
from tcc_diag.tabular.preprocessing import make_xy

ARTIFACT = HEART_MODELS_DIR / "heart_lr.joblib"
MANIFEST = HEART_MODELS_DIR / "manifest.json"
GOLDEN = HEART_MODELS_DIR / "golden_predictions.csv"
LIBS = ("scikit-learn", "numpy", "pandas", "optuna", "joblib", "statsmodels", "scipy")


def expected_performance() -> dict:
    """Desempenho esperado = CV aninhada (etapas 2.1 e 2.4), nunca o ajuste nos 303."""
    s21 = json.loads((METRICS_DIR / "03_cv_aninhada_resumo.json").read_text(encoding="utf-8"))
    s24 = json.loads(
        (METRICS_DIR / "04a_overfitting_calibracao_resumo.json").read_text(encoding="utf-8")
    )
    lr = s21["models"]["lr"]
    cal = next(
        r for r in s24["calibracao"] if r["modelo"] == "LR" and r["variante"] == "Platt + sexo"
    )
    thr = next(r for r in s24["limiares"] if r["modelo"] == "LR" and r["regra"] == "0,5")
    return {
        "fonte": "CV aninhada 10×3 / 5 (notebooks 03 e 04a)",
        "auc_mean": lr["auc_mean"],
        "auc_ci95_corrected": lr["auc_ci95_corrected"],
        "brier_recalibrado": cal["Brier"],
        "calibracao": {k: cal[k] for k in ("inclinação", "CITL", "CITL mulheres", "CITL homens")},
        "limiar_0_5": {k: thr[k] for k in ("sens", "esp", "VPP", "VPN", "acurácia", "MCC")},
        "zona_equivoca": s24["zona_equivoca"]["LR"],
    }


def main() -> int:
    X, y = make_xy(load_cleveland_raw())
    model, oof = train_final_model(LR, X, y)
    sha = save_model(model, ARTIFACT)
    oof.to_csv(METRICS_DIR / "heart_final_oof.csv", index=False)

    golden = pd.DataFrame({
        "row": range(len(X)),
        "proba_raw": model.predict_proba_raw(X),
        "proba": model.predict_proba(X),
        "zone": model.predict_zone(X),
    })  # fmt: skip
    golden.to_csv(GOLDEN, index=False, float_format="%.17g")

    manifest = {
        "model": "regressão logística (campeão da etapa 2.3)",
        "created": date.today().isoformat(),
        "artifact": {"file": ARTIFACT.name, "sha256": sha},
        "data": {
            "file": CLEVELAND_FILE,
            "sha256": sha256_file(HEART_RAW_DIR / CLEVELAND_FILE),
            "n": len(X),
            "prevalence": float(y.mean()),
        },
        "target": "num > 0 (estenose > 50% em ≥ 1 vaso)",
        "features": list(X.columns),
        "spec_signature": spec_signature(LR),
        "splits_sha256_avaliacao": splits_hash(outer_splits(y), len(y)),
        "hyperparameters": model.params,
        "inner_auc_full_data": model.metadata["inner_auc_full_data"],
        "recalibration": {
            "tipo": "Platt + sexo: logit p' = a + b·logit(p) + c·sexo",
            "coef": dict(zip(["a", "b", "c"], map(float, model.recalibrator.coef_), strict=True)),
            "ajustada_em": "predições OOF de CV estratificada 5-fold × 10 nos 303",
        },
        "thresholds": {
            "binario": BINARY_THRESHOLD,
            "t_low": model.t_low,
            "t_high": model.t_high,
            "regra_t_low": f"sensibilidade ≥ {TARGET_SENS_LOW} nas predições OOF calibradas",
            "regra_t_high": f"especificidade ≥ {TARGET_SPEC_HIGH} nas predições OOF calibradas",
        },
        "expected_performance": expected_performance(),
        "seed": model.metadata["seed"],
        "versions": {"python": platform.python_version(), **{lib: version(lib) for lib in LIBS}},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"artefato: {ARTIFACT} (sha256 {sha[:16]}…)")
    print(f"hiperparâmetros: {model.params}")
    print(f"limiares: t_low = {model.t_low:.4f}, t_high = {model.t_high:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
