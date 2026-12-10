"""Etapa 8.1: as tabelas finais do TCC existem, passaram nas verificações e batem com as fontes.

Se um resumo de origem mudar (um notebook rodado de novo), estes testes acusam que o notebook 14
precisa ser executado outra vez: as tabelas do texto não podem ficar para trás.
"""

import json

import pandas as pd
import pytest

from tcc_diag import report as RP
from tcc_diag.paths import METRICS_DIR, PROJECT_ROOT, TABLES_DIR

RESUMO = METRICS_DIR / "14_consolidacao_resumo.json"
pytestmark = pytest.mark.skipif(not RESUMO.is_file(), reason="notebook 14 ainda não executado")


def _j(nome):
    return json.loads((METRICS_DIR / f"{nome}.json").read_text(encoding="utf-8"))


def test_all_checks_passed_and_files_exist():
    r = json.loads(RESUMO.read_text(encoding="utf-8"))
    assert r["checks"] and all(c["ok"] for c in r["checks"])
    assert len(r["tabelas"]) == 10
    for t in r["tabelas"]:
        assert (PROJECT_ROOT / t["CSV"]).is_file() and (PROJECT_ROOT / t["LaTeX"]).is_file()
        tex = (PROJECT_ROOT / t["LaTeX"]).read_text(encoding="utf-8")
        assert {c for c in tex if ord(c) > 127} <= RP.LATEX_OK  # compila no pdfLaTeX


def test_every_value_has_source_and_ci_contains_estimate():
    v = pd.read_csv(TABLES_DIR / "14_valores.csv")
    assert v["fonte"].notna().all()
    com_ic = v.dropna(subset=["ic_inf", "ic_sup"])
    assert ((com_ic["ic_inf"] <= com_ic["estimativa"] + 1e-12)
            & (com_ic["estimativa"] <= com_ic["ic_sup"] + 1e-12)).all()


def test_tables_match_their_sources():
    """Alguns números de cada módulo, relidos das fontes: as tabelas não estão desatualizadas."""
    pm = {x["index"]: x for x in _j("11_avaliacao_resumo")["principal"]["metricas"]}
    t06 = pd.read_csv(TABLES_DIR / "14_t06_pediatrico.csv", dtype=str)
    assert t06.loc[0, "AUC (IC 95%)"] == RP.fmt_ci(pm["auc"]["estimativa"], pm["auc"]["ic_inf"],
                                                   pm["auc"]["ic_sup"])
    lr = _j("03b_cv_aninhada_modelos_resumo")["models"]["lr"]
    t02 = pd.read_csv(TABLES_DIR / "14_t02_cardiaco_cv_aninhada.csv", dtype=str)
    assert t02.loc[1, "AUC"] == RP.fmt_ci(lr["auc_mean"], *lr["auc_ci95_corrected"])
    ad = {x["index"]: x for x in _j("13e_modulo_adulto_resumo")["teste_novo"]}["AUC geral"]
    t07 = pd.read_csv(TABLES_DIR / "14_t07_adulto_rsna.csv", dtype=str)
    assert t07.loc[2, "AUC geral"] == RP.fmt_ci(ad["valor"], ad["IC inf"], ad["IC sup"])


FIGS = METRICS_DIR / "15_figuras_resumo.json"


@pytest.mark.skipif(not FIGS.is_file(), reason="notebook 15 ainda não executado")
def test_final_figures_8_2():
    """Etapa 8.2: as figuras do texto existem, a 300 dpi e 16 cm, e passaram nas verificações."""
    from PIL import Image

    r = json.loads(FIGS.read_text(encoding="utf-8"))
    assert r["checks"] and all(c["ok"] for c in r["checks"])
    px = round(RP.LARGURA_CM / 2.54 * 300)
    for nome in r["figuras"]:
        png = PROJECT_ROOT / "reports" / "figures" / f"{nome}.png"
        im = Image.open(png)
        assert round(im.info["dpi"][0]) == 300 and abs(im.size[0] - px) <= 1, nome
        if "interface" not in nome:
            assert png.with_suffix(".pdf").is_file(), nome
