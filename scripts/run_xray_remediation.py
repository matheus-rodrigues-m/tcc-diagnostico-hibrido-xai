"""Etapas 5.4b e 5.4c: remediação dos atalhos de enquadramento, em fases obrigatórias e nesta ordem.

1. **Pré-registro** dos critérios de aceitação (`reports/metrics/<prefixo>_criterios.json`), antes
   de qualquer treino.
2. **Treinos:** EfficientNet-B0 × 2 braços de *augmentation* × 3 sementes, com avaliação no RSNA
   ft_val (`models/xray/runs/54b_proporcao/`, `54c_proporcao_faixas/`).
3. **Intervenções na validação:** as 7 da 5.4 e as 4 variantes de faixas.
4. **Aceitação e escolha** só com validação e RSNA ft_val (`<prefixo>_aceitacao.json`).
5. **Releitura do teste do Kermany** (não independente), só se algum braço for aprovado:
   pontos de operação congelados e depois as predições (`<prefixo>_teste_*`).

Uso:
    python scripts/run_xray_remediation.py --etapa 5.4c            # retoma de onde parou
    python scripts/run_xray_remediation.py --etapa 5.4c --no-test  # para antes do teste

Análises: notebooks/11b_img_remediacao_proporcao.ipynb e 11c_img_remediacao_faixas.ipynb.
"""

from __future__ import annotations

import argparse
import sys
import time

from tcc_diag.vision import evaluation as V
from tcc_diag.vision import remediation as R


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--etapa", choices=sorted(R.STAGES), default="5.4c")
    ap.add_argument("--no-test", action="store_true", help="não lê o teste do Kermany")
    args = ap.parse_args()
    st = R.STAGES[args.etapa]
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"{(time.perf_counter() - t0) / 60:6.1f} min | {msg}", flush=True)

    crit = V.freeze_document(st.criteria_file, st.criteria)
    log(f"{st.etapa}: critérios pré-registrados em {crit['criado_em']}")
    done = R.run_all(st, log=log)
    if len(done) != len(R.grid(st)):
        return 1
    cfs = R.cf_summary(st, R.counterfactual(st))
    bands = R.band_summary(st, R.band_diagnostic(st))
    log("intervenções na validação concluídas")
    _, _, margins = R.collect(st)
    table = R.assess(st, margins, cfs, R.rsna_margins(st), bands)
    chosen, rule = R.choose(st, margins, table)
    acc = R.write_acceptance(st, table, chosen, rule)
    log(f"aceitação: {table[['braco', *st.gates, 'aprovado']].to_dict('records')}")
    log(f"escolhido: {acc['escolhido']}")
    if chosen is None or args.no_test:
        log("teste não lido")
        return 0
    R.read_test(st, chosen, margins, log=log)
    log("releitura do teste concluída")
    return 0


if __name__ == "__main__":
    sys.exit(main())
