"""Etapa 5.6: validação externa no RSNA, em fases nesta ordem.

1. **Pré-registro** (`reports/metrics/13_criterios_rsna.json`), antes de qualquer treino.
2. **Ajuste fino curto** no ft_train equilibrado: 3 arquiteturas × 3 sementes a partir do Kermany e
   EfficientNet-B0 × 3 sementes a partir do ImageNet (`models/xray/runs/56_rsna/`).
3. **Pontos de operação** no ft_val equilibrado, congelados (`13_pontos_operacao.json`).
4. **Leitura única do teste do RSNA** (8.007 imagens; 33 modelos): `13_rsna_teste_predicoes.csv` e
   `13_teste_manifesto.json`.
5. **Grad-CAM** da referência (zero-shot e ajustada) nas opacidades e normais do teste
   (`data/processed/rsna_ext/gradcam_teste.npz`).

Uso:
    python scripts/run_xray_external.py

A análise está em notebooks/13_img_validacao_externa_rsna.ipynb.
"""

from __future__ import annotations

import sys
import time

from tcc_diag.vision import evaluation as V
from tcc_diag.vision import external as X


def main() -> int:
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    crit = V.freeze_document(X.CRITERIA_FILE, X.CRITERIA)
    log(f"critérios pré-registrados em {crit['criado_em']}")
    done = X.run_all_ft(log=log)
    if len(done) != len(X.ft_grid()):
        return 1
    man = X.read_test(log=log)
    log(f"teste do RSNA lido de {man['teste_iniciado_em']} a {man['teste_concluido_em']}")
    X.run_gradcam(log=log)
    log("concluído")
    return 0


if __name__ == "__main__":
    sys.exit(main())
