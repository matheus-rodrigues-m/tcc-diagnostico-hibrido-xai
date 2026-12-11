"""Confere o que pode ser conferido sem repetir os experimentos (etapa 8.3).

Uso:
    python scripts/verificar_reprodutibilidade.py

Confere ambiente (`uv.lock`), dados (SHA-256 e contagens, se estiverem na máquina), modelos
(SHA-256 do índice), as verificações gravadas por notebooks e scripts e a ordem dos pré-registros
(critérios antes de cada leitura de teste). Base que não está na máquina aparece como "ausente" e
não reprova: as imagens do RSNA e do VinDr não podem ser redistribuídas. Saída 0 se nada falhou.
Ver `REPRODUTIBILIDADE.md`.
"""

from __future__ import annotations

import sys

from tcc_diag import reproducibility as R


def main() -> int:
    falhas = 0

    n, div = R.ambiente()
    print(
        f"[{'ok' if not div else 'FALHA'}] ambiente: {n} pacotes iguais ao uv.lock"
        if not div
        else f"[FALHA] ambiente: {len(div)} de {n} pacotes fora do uv.lock"
    )
    for d in div:
        print("        ", d)
    falhas += bool(div)

    print("[..] dados (pode levar alguns minutos: SHA-256 e contagem das imagens)")
    for d in R.dados():
        marca = {"ok": "ok", "ausente": "--", "divergente": "FALHA"}[d["estado"]]
        print(f"[{marca}] dados: {d['base']}: {d['detalhe']}")
        falhas += d["estado"] == "divergente"

    probs = R.modelos()
    print(
        "[ok] modelos: pesos e manifestos com o SHA-256 do índice"
        if not probs
        else f"[FALHA] modelos: {len(probs)} problema(s)"
    )
    for p in probs:
        print("        ", p)
    falhas += bool(probs)

    resumos, total, f = R.verificacoes_gravadas()
    print(
        f"[{'ok' if not f else 'FALHA'}] resultados: {total} verificações gravadas "
        f"em {resumos} resumos" + ("" if not f else f", {len(f)} falharam")
    )
    for p in f:
        print("        ", p)
    falhas += bool(f)

    c = R.cadeias()
    print(
        f"[{'ok' if not c else 'FALHA'}] pré-registros: {len(R.CADEIAS)} leituras com os critérios "
        "gravados antes" + ("" if not c else f"; {len(c)} problema(s)")
    )
    for p in c:
        print("        ", p)
    falhas += bool(c)

    print("\nresultado:", "tudo confere" if not falhas else f"{falhas} grupo(s) com falha")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
