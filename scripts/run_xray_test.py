"""Avaliação única no teste oficial do Kermany (etapa 5.4), em duas fases obrigatórias.

1. **Congela** temperatura, limiares e protocolo de análise a partir **só da validação**
   (`reports/metrics/11_pontos_operacao.json`, com data e hora).
2. **Só então** gera as margens do teste (624 imagens) para as 9 execuções da 5.3 e grava:
   - `reports/tables/11_teste_predicoes.csv` (uma coluna de margem por execução);
   - `reports/metrics/11_teste_manifesto.json` (hash do arquivo congelado e horários).

Uso:
    python scripts/run_xray_test.py          # não refaz se o manifesto já existir
    python scripts/run_xray_test.py --force  # regera as predições (determinísticas)

A análise está em notebooks/11_img_avaliacao_clinica.ipynb.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import pandas as pd

from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="regera as predições do teste")
    args = ap.parse_args()
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:5.1f} min | {msg}", flush=True)

    _, _, margins = E.collect()
    frozen = V.freeze_operating_points(margins, E.ARCHS, E.SEEDS)
    log(f"pontos de operação congelados em {frozen['criado_em']} "
        f"({len(frozen['modelos'])} modelos, só validação)")
    if V.TEST_MANIFEST.exists() and not args.force:
        log("manifesto já existe: predições do teste mantidas (use --force para regerar)")
        return 0

    started = datetime.now().isoformat(timespec="seconds")
    T = V.kermany_test_table()
    table = T[["relpath", "patient_key", "group", "label", "subtype", "test_dedup_keep",
               "width", "height", "y"]].copy()
    win = E.winner()
    for g in E.grid():
        d = E.run_dir(**g)
        out = V.predict_test(d, E.make_config(**g, win=win))
        table[V.model_key(**g)] = out["margin"].to_numpy()
        log(f"teste: {d.name} ({len(out)} imagens)")
    V.TEST_PREDS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(V.TEST_PREDS, index=False, float_format="%.6f")
    manifest = {"pontos_operacao": V.OP_FILE.name,
                "pontos_operacao_sha256": V.file_sha256(V.OP_FILE),
                "pontos_operacao_criado_em": frozen["criado_em"],
                "teste_iniciado_em": started,
                "teste_concluido_em": datetime.now().isoformat(timespec="seconds"),
                "n_imagens": len(table), "modelos": [V.model_key(**g) for g in E.grid()],
                "predicoes": V.TEST_PREDS.name,
                "predicoes_sha256": V.file_sha256(V.TEST_PREDS)}
    V.TEST_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                               encoding="utf-8")
    log(f"manifesto gravado: {V.TEST_MANIFEST.name}")
    assert pd.read_csv(V.TEST_PREDS).shape[0] == 624
    return 0


if __name__ == "__main__":
    sys.exit(main())
