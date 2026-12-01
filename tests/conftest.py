"""Configuração comum da suíte (etapa 6.3).

**Dados locais ausentes viram "pulado", não erro.** Os dados brutos, o cache, os checkpoints e os
pesos ficam fora do git (tamanho e termos de uso: Kermany, RSNA, VinDr-PCXR). Num clone novo, um
teste que precisa deles deve aparecer como *pulado, dado local ausente: <arquivo>*, e não como
falha. A regra é estreita: só um `FileNotFoundError` cujo arquivo está numa pasta local
(`data/`, `models/`) ou é uma das tabelas por imagem do VinDr fora do git. Qualquer outro erro
continua sendo falha.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tcc_diag.paths import DATA_DIR, MODELS_DIR, TABLES_DIR

LOCAL_ROOTS = (Path(DATA_DIR).resolve(), Path(MODELS_DIR).resolve())
LOCAL_FILES = {(Path(TABLES_DIR) / n).resolve() for n in (
    "13f_vindr_predicoes.csv", "13g_vindr_teste_predicoes.csv")}


def is_local_data(filename) -> bool:
    if not filename:
        return False
    p = Path(str(filename)).resolve()
    return p in LOCAL_FILES or any(p.is_relative_to(r) for r in LOCAL_ROOTS)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    exc = call.excinfo
    if rep.failed and exc is not None and isinstance(exc.value, FileNotFoundError) \
            and is_local_data(exc.value.filename):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0,
                        f"Skipped: dado local ausente: {exc.value.filename}")
