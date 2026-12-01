"""Grava a referência do SHAP dos modelos cardíacos (etapa 7.1).

A explicação da interface é o SHAP exato da regressão logística, com os 303 pacientes do Cleveland
como referência (Fase 3). O SHAP linear usa da referência só a média de cada coluna
pré-processada e a fração de homens (`explain.lr_shap_reference`). Gravar isso num JSON
versionado deixa a interface explicar sem os dados de treino (que ficam fora do git) e com
resultado idêntico ao da Fase 3.

Uso:
    python scripts/export_heart_shap_reference.py

Saídas: models/heart/shap_referencia.json e shap_referencia_reduzido.json, cada um com o SHA-256
do artefato para o qual foi calculado (o serviço recusa referência de outro artefato).
"""

from __future__ import annotations

import json
import sys

from tcc_diag.paths import HEART_MODELS_DIR, HEART_RAW_DIR
from tcc_diag.tabular.data import CLEVELAND_FILE, load_cleveland_raw
from tcc_diag.tabular.explain import lr_shap_reference
from tcc_diag.tabular.final_model import load_model, sha256_file
from tcc_diag.tabular.preprocessing import make_xy

OUT = {"manifest.json": "shap_referencia.json",
       "manifest_reduzido.json": "shap_referencia_reduzido.json"}


def main() -> int:
    X, _ = make_xy(load_cleveland_raw())
    for man_name, out_name in OUT.items():
        man = json.loads((HEART_MODELS_DIR / man_name).read_text(encoding="utf-8"))
        art = HEART_MODELS_DIR / man["artifact"]["file"]
        model = load_model(art, expected_sha256=man["artifact"]["sha256"])
        ref = lr_shap_reference(model.pipeline, X[list(model.features)])
        ref.update({"artifact": art.name, "artifact_sha256": man["artifact"]["sha256"],
                    "dados": CLEVELAND_FILE,
                    "dados_sha256": sha256_file(HEART_RAW_DIR / CLEVELAND_FILE),
                    "descricao": "média das colunas pré-processadas e fração de homens nos 303 "
                                 "pacientes do Cleveland (referência do SHAP da Fase 3)"})
        (HEART_MODELS_DIR / out_name).write_text(json.dumps(ref, indent=2, ensure_ascii=False)
                                                 + "\n", encoding="utf-8")
        print(f"{out_name}: {len(ref['columns'])} colunas, n = {ref['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
