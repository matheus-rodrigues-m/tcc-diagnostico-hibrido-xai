"""Rótulos clínicos em português das variáveis do Cleveland (relatórios e interface).

Separados de `tabular.explain` na etapa 7.6 para que a interface os importe sem carregar CatBoost
e SHAP (a API local passou a responder em ~1 s, em vez de ~8 s). `explain` reexporta tudo.
"""

from __future__ import annotations

import numpy as np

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
        n = int(value)
        return f"{n} vaso" if n == 1 else f"{n} vasos"  # 7.11: plural, como nas opções da ficha
    v = float(value)
    txt = f"{v:.1f}".replace(".", ",") if feature == "oldpeak" else f"{v:.0f}"
    return txt + _UNITS.get(feature, "")
