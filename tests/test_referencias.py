"""Etapa 8.4: lista única de referências (REFERENCIAS.md) e cobertura das citações."""

import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import montar_referencias as mr  # noqa: E402

SEMENTE = json.loads((RAIZ / "configs" / "referencias.json").read_text(encoding="utf-8"))
CACHE = json.loads((RAIZ / "configs" / "referencias_metadados.json").read_text(encoding="utf-8"))
GRUPOS = ("bibliografia", "dados", "normas", "web")
ENTRADAS = [e for g in GRUPOS for e in SEMENTE[g]]

# "Nome ano" que a busca acha mas não são citações (datas de registro, nomes de desafio,
# nome da revista depois da vírgula, a regra de 1 EP de Kuhn & Johnson etc.)
NAO_CITACOES = {
    ("autorizacao", "2026"),
    ("correcao", "2026"),
    ("nota", "2026"),
    ("rsna", "2026"),
    ("vindr-pcxr", "2026"),
    ("cleveland", "1981"),
    ("clinic", "1981"),
    ("lossless", "2000"),
    ("challenge", "2018"),  # "RSNA Pneumonia Detection Challenge 2018" (base RSNA 2018b)
    ("bmj", "2024"),  # "Collins et al., BMJ 2024" (TRIPOD+AI)
    ("ep", "2013"),
    ("johnson", "2013"),  # "regra de 1 EP, Kuhn & Johnson 2013"
}


def test_every_citation_has_a_reference():
    chaves = set()
    for e in ENTRADAS:
        chaves.add(mr.chave_token(e["chave"]))
        chaves.update(mr.chave_token(a) for a in e.get("tambem", []))
    faltando = {}
    for arq, texto in mr.textos_do_projeto().items():
        for k in mr.citacoes(texto):
            if k not in chaves and k not in NAO_CITACOES:
                faltando.setdefault(k, []).append(arq)
    assert not faltando, f"citações sem referência em configs/referencias.json: {faltando}"


def test_every_reference_was_checked_and_is_in_the_document():
    doc = (RAIZ / "REFERENCIAS.md").read_text(encoding="utf-8")
    chaves = [e["chave"] for e in ENTRADAS]
    assert len(chaves) == len(set(chaves)), "chave repetida na semente"
    for c in chaves:
        assert c in CACHE, f"{c} sem metadados: rode scripts/montar_referencias.py --buscar"
        assert CACHE[c]["ok"], f"{c} não conferida: {CACHE[c]['motivo']}"
        assert f"`{c}`" in doc, f"{c} fora do REFERENCIAS.md: rode scripts/montar_referencias.py"
    assert "[VERIFICAR" not in doc.split("## Pendências")[0]


def test_formatting_rules():
    assert mr.ponto("SILVA, J.") == "SILVA, J."
    assert mr.ponto("Should AI models be explainable?") == "Should AI models be explainable?"
    assert mr.ponto("SILVA, J. *et al.*") == "SILVA, J. *et al.*"
    assert mr.iniciais("Su\u2010In") == "S.-I."
    assert mr.divide_nome("Lee, Kimin") == ("Lee", "Kimin")
    assert mr.divide_nome("Mahdi Milani Fard") == ("Milani Fard", "Mahdi")
    assert mr.chave_token("Van Calster et al. 2019") == ("calster", "2019")
    assert mr.chave_token("Breiman 2001b") == ("breiman", "2001")
    quatro = [("A", "Ana"), ("B", "Bia"), ("C", "Caio"), ("D", "Davi")]
    assert mr.autores_abnt(quatro) == "A, A. *et al.*"
    assert mr.autores_abnt(quatro[:3]) == "A, A.; B, B.; C, C."
    assert mr.localizacao({"page": "770-778"}, {}, "IEEE") == "p. 770-778"
    assert mr.localizacao({"page": "e0256630"}, {}, "PLoS") == "e0256630"
    assert mr.localizacao({"page": "771"}, {}, "MDPI AG") == "art. 771"
    assert (
        mr.localizacao({"page": "837"}, {"first_page": "837", "last_page": "845"}, "JSTOR")
        == "p. 837-845"
    )


def test_same_author_same_year_gets_letters():
    doc = (RAIZ / "REFERENCIAS.md").read_text(encoding="utf-8")
    assert ", 2001a." in doc and ", 2001b." in doc


@pytest.mark.skipif(not (RAIZ / "explore").exists(), reason="explore/ fica fora do git")
def test_every_file_in_explore_is_mapped():
    mapa = {e["explore"] for e in ENTRADAS if e.get("explore")} | set(SEMENTE["explore_fora"])
    pastas = tuple(k for k in mapa if k.endswith("/"))
    soltos = []
    for f in (RAIZ / "explore").rglob("*"):
        rel = f.relative_to(RAIZ / "explore").as_posix()
        if f.is_file() and rel not in mapa and not rel.startswith(pastas):
            soltos.append(rel)
    assert not soltos, f"arquivos de explore/ sem referência: {soltos}"
