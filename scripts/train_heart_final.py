"""Treina os modelos cardíacos finais e grava artefatos, manifestos e predições de referência.

Uso:
    python scripts/train_heart_final.py                    # completo e reduzido
    python scripts/train_heart_final.py --modelo completo  # só o completo (etapa 2.5)
    python scripts/train_heart_final.py --modelo reduzido  # só o reduzido (etapa 2.5b)

Modelos:
    completo  LR com as 13 variáveis (campeão da etapa 2.3)
    reduzido  LR sem `ca` (fluoroscopia) e `thal` (cintilografia), para quem não fez esses exames

Saídas (por modelo; o reduzido leva o sufixo `_reduzido`):
    models/heart/heart_lr[_reduced].joblib            artefato (fora do git; regenerável)
    models/heart/manifest[_reduzido].json             SHA-256, hiperparâmetros, recalibração,
                                                      limiares, desempenho esperado e versões
    models/heart/golden_predictions[_reduzido].csv    predições de referência nos 303 pacientes
    reports/metrics/heart_final[_reduzido]_oof.csv    predições OOF da recalibração e dos limiares
"""

from __future__ import annotations

import argparse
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
from tcc_diag.tabular.models import LR, LR_RED, REDUCED_EXCLUDE
from tcc_diag.tabular.nested_cv import outer_splits, spec_signature, splits_hash
from tcc_diag.tabular.preprocessing import FEATURES, make_xy

LIBS = ("scikit-learn", "numpy", "pandas", "optuna", "joblib", "statsmodels", "scipy")


def _json(name: str) -> dict:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def performance_full() -> dict:
    """Desempenho esperado do completo = CV aninhada (etapas 2.1 e 2.4)."""
    lr = _json("03_cv_aninhada_resumo.json")["models"]["lr"]
    s24 = _json("04a_overfitting_calibracao_resumo.json")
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


def performance_reduced() -> dict:
    """Desempenho esperado do reduzido = CV aninhada da etapa 2.5b (notebook 04d)."""
    return _json("04d_modelo_reduzido_resumo.json")["desempenho_esperado_lr_red"]


MODELS = {
    "completo": {
        "spec": LR, "features": tuple(FEATURES), "artifact": "heart_lr.joblib",
        "manifest": "manifest.json", "golden": "golden_predictions.csv",
        "oof": "heart_final_oof.csv", "perf": performance_full,
        "descricao": "regressão logística (campeão da etapa 2.3)",
    },
    "reduzido": {
        "spec": LR_RED, "features": tuple(c for c in FEATURES if c not in REDUCED_EXCLUDE),
        "artifact": "heart_lr_reduced.joblib", "manifest": "manifest_reduzido.json",
        "golden": "golden_predictions_reduzido.csv", "oof": "heart_final_reduzido_oof.csv",
        "perf": performance_reduced,
        "descricao": "regressão logística sem ca e thal (etapa 2.5b)",
    },
}  # fmt: skip


def export(name: str) -> dict:
    """Treina, grava o artefato, as predições de referência e o manifesto de um modelo."""
    cfg = MODELS[name]
    X, y = make_xy(load_cleveland_raw())
    model, oof = train_final_model(cfg["spec"], X, y, features=cfg["features"])
    sha = save_model(model, HEART_MODELS_DIR / cfg["artifact"])
    oof.to_csv(METRICS_DIR / cfg["oof"], index=False)
    golden = pd.DataFrame({
        "row": range(len(X)),
        "proba_raw": model.predict_proba_raw(X),
        "proba": model.predict_proba(X),
        "zone": model.predict_zone(X),
    })  # fmt: skip
    golden.to_csv(HEART_MODELS_DIR / cfg["golden"], index=False, float_format="%.17g")
    manifest = {
        "model": cfg["descricao"],
        "created": date.today().isoformat(),
        "artifact": {"file": cfg["artifact"], "sha256": sha},
        "data": {
            "file": CLEVELAND_FILE,
            "sha256": sha256_file(HEART_RAW_DIR / CLEVELAND_FILE),
            "n": len(X),
            "prevalence": float(y.mean()),
        },
        "target": "num > 0 (estenose > 50% em ≥ 1 vaso)",
        "features": list(cfg["features"]),
        "spec_signature": spec_signature(cfg["spec"]),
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
        "expected_performance": cfg["perf"](),
        "seed": model.metadata["seed"],
        "versions": {"python": platform.python_version(), **{lib: version(lib) for lib in LIBS}},
    }
    path = HEART_MODELS_DIR / cfg["manifest"]
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{name}] artefato {cfg['artifact']} (sha256 {sha[:16]}…)")
    print(f"[{name}] hiperparâmetros: {model.params}")
    print(f"[{name}] limiares: t_low = {model.t_low:.4f}, t_high = {model.t_high:.4f}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modelo", choices=["completo", "reduzido", "ambos"], default="ambos")
    args = ap.parse_args()
    names = list(MODELS) if args.modelo == "ambos" else [args.modelo]
    for name in names:
        export(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
