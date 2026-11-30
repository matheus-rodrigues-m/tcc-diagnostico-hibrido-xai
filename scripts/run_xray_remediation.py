"""Etapa 5.4b: remediação do atalho geométrico, em fases obrigatórias e nesta ordem.

1. **Pré-registro** dos critérios de aceitação (`reports/metrics/11b_criterios.json`), antes
   de qualquer treino.
2. **Treinos:** EfficientNet-B0 × 2 braços de *augmentation* de proporção × 3 sementes
   (`models/xray/runs/54b_proporcao/`), com avaliação no RSNA ft_val.
3. **Intervenções na validação** (as mesmas da 5.4): `11b_contrafactual_validacao.csv`.
4. **Aceitação e escolha** só com validação e RSNA ft_val: `11b_aceitacao.json`.
5. **Releitura do teste do Kermany** (não independente), só se algum braço for aprovado:
   pontos de operação congelados (`11b_pontos_operacao.json`) e depois as predições
   (`11b_teste_predicoes.csv`, `11b_teste_manifesto.json`).

Uso:
    python scripts/run_xray_remediation.py            # retoma de onde parou
    python scripts/run_xray_remediation.py --no-test  # para antes do teste

A análise está em notebooks/11b_img_remediacao_proporcao.ipynb.
"""

from __future__ import annotations

import argparse
import sys
import time

from tcc_diag.vision import evaluation as V
from tcc_diag.vision import remediation as R


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-test", action="store_true", help="não lê o teste do Kermany")
    args = ap.parse_args()
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    crit = V.freeze_document(R.CRITERIA_FILE, R.CRITERIA)
    log(f"critérios pré-registrados em {crit['criado_em']}")
    done = R.run_all(log=log)
    if len(done) != len(R.grid()):
        return 1
    R.counterfactual()
    log("intervenções na validação concluídas")
    _, _, margins = R.collect()
    table = R.assess(margins, R.cf_summary(R.counterfactual()), R.rsna_margins())
    chosen, rule = R.choose(margins, table)
    acc = R.write_acceptance(table, chosen, rule)
    cols = ["braco", "C1", "C2", "C3", "C4", "C5", "aprovado"]
    log(f"aceitação: {table[cols].to_dict('records')}")
    log(f"escolhido: {acc['escolhido']}")
    if chosen is None or args.no_test:
        log("teste não lido")
        return 0
    R.read_test(chosen, margins, log=log)
    log("releitura do teste concluída")
    return 0


if __name__ == "__main__":
    sys.exit(main())
