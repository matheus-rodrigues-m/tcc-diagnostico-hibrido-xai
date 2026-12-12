"""Monta o REFERENCIAS.md (ABNT NBR 6023:2025) a partir de configs/referencias.json (etapa 8.4).

Uso:
    python scripts/montar_referencias.py --buscar   # Crossref, DataCite, OpenAlex e páginas
    python scripts/montar_referencias.py            # só gera o REFERENCIAS.md a partir do cache

Trabalhos de conferência sem DOI (NeurIPS, ICML, ICLR) são conferidos no OpenAlex.
A busca grava os metadados em configs/referencias_metadados.json, para que o documento se
refaça sem internet. Uma referência só conta como conferida se a fonte devolver o primeiro
autor e o ano da chave; o que não confere vai para a seção de pendências, nunca é completado
por suposição. As consultas enviam só títulos, DOIs e nomes de autores dos trabalhos.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
import time
import tomllib
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SEMENTE = RAIZ / "configs" / "referencias.json"
CACHE = RAIZ / "configs" / "referencias_metadados.json"
SAIDA = RAIZ / "REFERENCIAS.md"
AGENTE = "tcc-referencias/1.0 (conferencia de referencias academicas)"
MESES = "jan. fev. mar. abr. maio jun. jul. ago. set. out. nov. dez.".split()
COMPOSTOS = ("Milani Fard", "Van Calster", "Lopez-Paz", "de Bruijne")
EDITORAS = {
    "Springer New York": "Springer",
    "Springer Berlin Heidelberg": "Springer",
    "Springer International Publishing": "Springer",
    "Springer Nature Switzerland": "Springer",
    "Springer US": "Springer",
    "Springer Science and Business Media LLC": "Springer",
}


# ---------------------------------------------------------------- utilidades
def sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def chave_token(chave: str) -> tuple[str, str]:
    """('kermany', '2018') para 'Kermany et al. 2018'; usa o último nome do primeiro autor."""
    m = re.match(r"(.+?)\s+((?:19|20)\d\d)[a-z]?$", chave)
    if not m:
        return (chave.lower(), "")
    primeiro = re.split(r",| & | et al\.?", m.group(1))[0].strip()
    return (sem_acento(primeiro.split()[-1]).lower(), m.group(2))


def get_json(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": AGENTE, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - a falha vira pendência, não exceção
        return {"_erro": str(e)}


def get_pagina(url: str) -> dict:
    r = _get_pagina(url)
    if not 200 <= r["status"] < 400:  # servidores intermitentes: uma segunda tentativa
        time.sleep(2)
        r = _get_pagina(url)
    if not 200 <= r["status"] < 400:
        import subprocess

        try:
            cod = subprocess.run(
                [
                    "curl",
                    "-s",
                    "-L",
                    "-o",
                    "NUL" if sys.platform == "win32" else "/dev/null",
                    "-w",
                    "%{http_code}",
                    "-A",
                    "Mozilla/5.0",
                    "--max-time",
                    "30",
                    url,
                ],
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout.strip()
            if cod.isdigit() and 200 <= int(cod) < 400:
                return {"status": int(cod), "titulo": "(conferida com curl)"}
        except Exception:  # noqa: BLE001
            pass
    return r


def _get_pagina(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 " + AGENTE})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            corpo = r.read(400_000).decode("utf-8", "replace")
            m = re.search(r"<title[^>]*>(.*?)</title>", corpo, re.S | re.I)
            titulo = html.unescape(m.group(1)).strip() if m else ""
            if "json" in r.headers.get("Content-Type", ""):
                titulo = corpo[:200]
            return {"status": r.status, "titulo": " ".join(titulo.split())[:200]}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "titulo": ""}
    except Exception as e:  # noqa: BLE001
        return {"status": 0, "titulo": str(e)[:200]}


def limpa(t: str) -> str:
    t = html.unescape(html.unescape(re.sub(r"<[^>]+>", "", t or "")))
    return " ".join(t.split()).rstrip(".")


def iniciais(prenome: str) -> str:
    prenome = prenome.replace("\u2010", "-").replace("\u2011", "-")
    partes = []
    for p in prenome.replace(".", ". ").split():
        if "-" in p.strip("."):
            partes.append("-".join(q[0] + "." for q in p.strip(".").split("-") if q))
        elif p[0].isalpha():
            partes.append(p[0] + ".")
    return " ".join(partes)


def nome_abnt(familia: str, prenome: str) -> str:
    familia = re.sub(r"\s+\d{4}$", "", familia).strip()
    return f"{familia.upper()}, {iniciais(prenome)}" if prenome else familia.upper()


def divide_nome(completo: str) -> tuple[str, str]:
    completo = re.sub(r"\s+\d{4}$", "", completo).strip()
    if "," in completo:  # "Lee, Kimin"
        familia, prenome = completo.split(",", 1)
        return familia.strip(), prenome.strip()
    for c in COMPOSTOS:
        if completo.endswith(c):
            return c, completo[: -len(c)].strip()
    partes = completo.split()
    return partes[-1], " ".join(partes[:-1])


def autores_abnt(nomes: list[tuple[str, str]]) -> str:
    """Até 3 autores: todos; 4 ou mais: o primeiro seguido de et al. (escolha declarada)."""
    if not nomes:
        return ""
    if len(nomes) > 3:
        return nome_abnt(*nomes[0]) + " *et al.*"
    return "; ".join(nome_abnt(*n) for n in nomes)


def ponto(s: str) -> str:
    s = s.strip()
    return s if not s or s[-1] in ".?!*" else s + "."


def titulo_destacado(titulo: str) -> str:
    if ":" in titulo:
        principal, sub = titulo.split(":", 1)
        return f"**{principal.strip()}**: {sub.strip()}"
    return f"**{titulo}**"


def data_acesso(iso: str) -> str:
    d = dt.date.fromisoformat(iso[:10])
    return f"{d.day} {MESES[d.month - 1]} {d.year}"


def paginas(p: str | None) -> str:
    if not p:
        return ""
    p = p.replace("–", "-").replace("--", "-")
    return f"p. {p}"


# ---------------------------------------------------------------- busca
def busca_crossref_doi(doi: str) -> dict | None:
    r = get_json("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    return r.get("message") if r and "message" in r else None


def busca_crossref_titulo(titulo: str) -> list[dict]:
    url = "https://api.crossref.org/works?rows=5&query.bibliographic=" + urllib.parse.quote(titulo)
    r = get_json(url)
    return r.get("message", {}).get("items", []) if r and "message" in r else []


def busca_datacite(doi: str) -> dict | None:
    r = get_json("https://api.datacite.org/dois/" + urllib.parse.quote(doi))
    return r.get("data", {}).get("attributes") if r and "data" in r else None


def busca_datacite_titulo(q: str) -> list[dict]:
    r = get_json("https://api.datacite.org/dois?page[size]=5&query=" + urllib.parse.quote(q))
    return [d["attributes"] | {"doi": d["attributes"]["doi"]} for d in (r or {}).get("data", [])]


def busca_openalex(titulo: str) -> list[dict]:
    # sem chave de API: a cota gratuita é compartilhada, mas basta para ~40 consultas
    q = re.sub(r"[,:()\"']", " ", titulo)
    r = get_json(
        "https://api.openalex.org/works?per_page=8&filter=title.search:" + urllib.parse.quote(q)
    )
    return (r or {}).get("results", [])


def crossref_autores(m: dict) -> list[tuple[str, str]]:
    # entradas sem sobrenome são grupos ("On behalf of ..."), não autores pessoais
    return [(a["family"], a.get("given", "")) for a in m.get("author", []) if a.get("family")]


def crossref_ano(m: dict) -> str:
    for campo in ("published-print", "issued", "published-online", "created"):
        partes = (m.get(campo) or {}).get("date-parts") or [[None]]
        if partes[0] and partes[0][0]:
            return str(partes[0][0])
    return ""


def datacite_autores(a: dict) -> list[tuple[str, str]]:
    out = []
    for c in a.get("creators", []):
        if c.get("familyName"):
            out.append((c["familyName"], c.get("givenName", "")))
        elif "," in c.get("name", ""):
            f, g = c["name"].split(",", 1)
            out.append((f.strip(), g.strip()))
        else:
            out.append((c.get("name", ""), ""))
    return out


def openalex_autores(w: dict) -> list[tuple[str, str]]:
    return [divide_nome(a["author"]["display_name"]) for a in w.get("authorships", [])]


def confere(chave: str, autores: list[tuple[str, str]], ano: str) -> tuple[bool, str]:
    token, ano_chave = chave_token(chave)
    autores = [a for a in autores if a[1] or len(a[0].split()) <= 3]  # descarta grupos e entidades
    if not autores:
        return False, "fonte sem autores"
    familia = sem_acento(autores[0][0]).lower()
    if token not in familia.replace(" ", "") and token not in familia:
        return False, f"primeiro autor da fonte: {autores[0][0]}"
    if ano_chave and ano and ano != ano_chave:
        if abs(int(ano) - int(ano_chave)) == 1:
            return True, f"ano da fonte {ano}, chave {ano_chave} (publicação on-line × impressa)"
        return False, f"ano da fonte {ano}, chave {ano_chave}"
    return True, ""


def buscar(entrada: dict, hoje: str) -> dict:
    chave = entrada["chave"]
    reg: dict = {"conferido_em": hoje}
    if "doi" in entrada:
        m = busca_crossref_doi(entrada["doi"])
        if m:
            reg |= {"fonte": "Crossref", "meta": reduz_crossref(m)}
            if "-" not in (m.get("page") or "") or not m.get("volume"):
                w = get_json("https://api.openalex.org/works/doi:" + entrada["doi"]) or {}
                if w.get("biblio"):
                    reg["meta"]["openalex_biblio"] = w["biblio"]
                    reg["fonte"] = "Crossref + OpenAlex (páginas)"
            ok, motivo = confere(chave, crossref_autores(m), crossref_ano(m))
        else:
            a = busca_datacite(entrada["doi"])
            if a:
                reg |= {"fonte": "DataCite", "meta": reduz_datacite(a, entrada["doi"])}
                ok, motivo = confere(chave, datacite_autores(a), str(a.get("publicationYear", "")))
            else:
                ok, motivo = False, "DOI não encontrado no Crossref nem no DataCite"
    elif "busca" in entrada:
        ok, motivo = False, "nada no Crossref nem no OpenAlex com esse título, primeiro autor e ano"
        for m in busca_crossref_titulo(entrada["busca"]):
            t_ok, t_mot = confere(chave, crossref_autores(m), crossref_ano(m))
            parecido = sem_acento(limpa((m.get("title") or [""])[0])).lower()[:40]
            if t_ok and parecido == sem_acento(entrada["busca"]).lower()[:40]:
                reg |= {"fonte": "Crossref (busca pelo título)", "meta": reduz_crossref(m)}
                ok, motivo = True, t_mot
                break
        if not ok:
            ok, motivo, w = escolhe_openalex(chave, entrada["busca"])
            if ok:
                reg |= {"fonte": "OpenAlex (busca pelo título)", "meta": reduz_openalex(w)}
    elif "busca_datacite" in entrada:
        ok, motivo = False, "nada no DataCite com esse título"
        for a in busca_datacite_titulo(entrada["busca_datacite"]):
            t_ok, t_mot = confere(chave, datacite_autores(a), str(a.get("publicationYear", "")))
            if t_ok and "physionet" in (a.get("publisher") or "").lower():
                reg |= {
                    "fonte": "DataCite (busca pelo título)",
                    "meta": reduz_datacite(a, a["doi"]),
                }
                ok, motivo = True, t_mot
                break
    elif "titulo" in entrada:
        ok, motivo, w = escolhe_openalex(chave, entrada["titulo"])
        if ok:
            reg |= {"fonte": "OpenAlex", "meta": reduz_openalex(w)}
    else:
        ok, motivo = True, ""
    if "conferir" in entrada:
        pag = get_pagina(entrada["conferir"])
        reg["pagina"] = pag
        if not any(k in entrada for k in ("doi", "titulo", "busca")):
            ok = 200 <= pag["status"] < 400
            motivo = "" if ok else f"página respondeu {pag['status']} (conferir à mão)"
    if entrada.get("conferido_na_web"):
        # dados conferidos à mão na web (sites que barram robôs, catálogos), com a fonte registrada
        ok, motivo = True, ""
        reg["fonte"] = entrada["conferido_na_web"]
    reg |= {"ok": ok, "motivo": motivo}
    return reg


def escolhe_openalex(chave: str, titulo: str) -> tuple[bool, str, dict | None]:
    alvo = sem_acento(titulo).lower().rstrip(".")[:45]
    candidatos = []
    for w in busca_openalex(titulo):
        t_ok, t_mot = confere(chave, openalex_autores(w), str(w.get("publication_year", "")))
        tit = sem_acento(limpa(w.get("display_name") or "")).lower()[:45]
        if t_ok and tit == alvo:
            so_arxiv = not venue_openalex(w)[0]
            candidatos.append((so_arxiv, t_mot, w))
    if not candidatos:
        return False, "nada no OpenAlex com esse título, primeiro autor e ano", None
    so_arxiv, motivo, w = sorted(candidatos, key=lambda c: c[0])[0]  # publicado antes do arXiv
    return True, motivo, w


def venue_openalex(w: dict) -> tuple[str, str]:
    """(nome da fonte publicada, link) ignorando o arXiv e repositórios."""
    for loc in w.get("locations", []):
        nome = (loc.get("source") or {}).get("display_name") or ""
        if nome and "arxiv" not in nome.lower() and "repository" not in nome.lower():
            return nome, loc.get("landing_page_url") or ""
    return "", ""


def reduz_openalex(w: dict) -> dict:
    venue, link = venue_openalex(w)
    return {
        "titulo": w.get("display_name"),
        "ano": str(w.get("publication_year", "")),
        "autores": openalex_autores(w),
        "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
        "tipo": w.get("type"),
        "venue": venue,
        "link": link,
        "biblio": w.get("biblio") or {},
        "id": w.get("id"),
    }


def reduz_crossref(m: dict) -> dict:
    campos = (
        "type",
        "title",
        "container-title",
        "volume",
        "issue",
        "page",
        "article-number",
        "publisher",
        "DOI",
        "author",
        "editor",
        "issued",
        "published-print",
        "subtitle",
    )
    return {k: m[k] for k in campos if k in m}


def reduz_datacite(a: dict, doi: str) -> dict:
    return {
        "doi": doi,
        "titulo": (a.get("titles") or [{}])[0].get("title", ""),
        "autores": datacite_autores(a),
        "editora": a.get("publisher"),
        "ano": a.get("publicationYear"),
        "versao": a.get("version"),
        "tipo": (a.get("types") or {}).get("resourceTypeGeneral"),
    }


# ---------------------------------------------------------------- formatação ABNT
ARTIGO_NUMERADO = ("MDPI", "The Open Journal", "Springer", "BioMed Central")


def localizacao(m: dict, extra: dict, editora: str) -> str:
    """'p. 1-10', 'e0256630' (e-localizador) ou 'art. 3976' (número do artigo)."""
    pag = (m.get("page") or "").replace("–", "-")
    art = m.get("article-number", "")
    if pag and "-" in pag:
        ini, fim = pag.split("-", 1)
        return f"p. {ini}" if ini == fim else f"p. {pag}"
    if (
        extra.get("first_page")
        and extra.get("last_page")
        and extra["first_page"] != extra["last_page"]
    ):
        return f"p. {extra['first_page']}-{extra['last_page']}"
    alvo = art or pag or extra.get("first_page") or ""
    if not alvo:
        return ""
    if alvo[0].lower() in "em" and alvo[1:2].isdigit():
        return alvo  # e-localizador (PLOS, BMJ, Radiology)
    if art or any(e in (editora or "") for e in ARTIGO_NUMERADO):
        return f"art. {alvo}"
    return f"p. {alvo}"


def abnt_crossref(m: dict, entrada: dict) -> str:
    autores = autores_abnt(crossref_autores(m))
    titulo = limpa((m.get("title") or [""])[0])
    if m.get("subtitle"):
        titulo += ": " + limpa(m["subtitle"][0])
    cont = [limpa(c) for c in m.get("container-title", [])]
    ano = crossref_ano(m)
    doi = f"DOI: https://doi.org/{m['DOI']}."
    tipo = m.get("type")
    extra = m.get("openalex_biblio") or {}
    ano = ano or "".join(re.findall(r"^((?:19|20)\d\d)\b", cont[-1] if cont else ""))
    volume = m.get("volume") or extra.get("volume")
    vol = f"v. {volume}" if volume else ""
    num = f"n. {m['issue']}" if m.get("issue") else ""
    editora = EDITORAS.get(m.get("publisher", ""), m.get("publisher", ""))
    pag = localizacao(m, extra, editora)
    autores, titulo = ponto(autores), ponto(titulo)
    if tipo == "journal-article":
        partes = ", ".join(x for x in (f"**{cont[-1]}**" if cont else "", vol, num, pag, ano) if x)
        return f"{autores} {titulo} {partes}. {doi}"
    if tipo in ("book", "monograph", "edited-book"):
        ed = entrada.get("edicao", "")
        local = entrada.get("local", "")
        imprenta = f"{local}: {editora}" if local else editora
        return " ".join(
            x
            for x in (
                autores,
                ponto(titulo_destacado(titulo.rstrip("."))),
                ed,
                f"{imprenta}, {ano}.",
                doi,
            )
            if x
        )
    if tipo == "posted-content":
        servidor = (m.get("institution") or [{}])[0].get("name") if m.get("institution") else ""
        servidor = servidor or (
            "medRxiv"
            if "medrxiv" in m.get("DOI", "").lower() or m["DOI"].startswith("10.1101")
            else editora
        )
        return f"{autores} {titulo} **{servidor}**, {ano}. Preprint. {doi}"
    if tipo in ("proceedings-article", "book-chapter"):
        evento = cont[-1] if cont else ""
        evento = re.sub(r"^Proceedings of the\s+", "", evento, flags=re.I)
        evento = re.sub(r"^(\d{4}\s+)", "", evento)
        evento = re.sub(r"^\d+(?:st|nd|rd|th)\s+", "", evento, flags=re.I)
        if tipo == "book-chapter" and len(cont) >= 1:
            eds = [(e.get("family", ""), e.get("given", "")) for e in m.get("editor", [])]
            resp = autores_abnt(eds) + " (ed.). " if eds else ""
            livro = (
                cont[-1] if len(cont) == 1 else cont[0] if "Lecture Notes" in cont[-1] else cont[-1]
            )
            serie = (
                " (Lecture Notes in Computer Science, v. " + m["volume"] + ")"
                if any("Lecture Notes" in c for c in cont) and m.get("volume")
                else ""
            )
            return " ".join(
                x
                for x in (
                    autores,
                    titulo,
                    f"*In*: {resp}{titulo_destacado(livro)}.",
                    f"{editora}, {ano}.{serie}",
                    ponto(pag) if pag else "",
                    doi,
                )
                if x
            )
        return " ".join(
            x
            for x in (
                autores,
                titulo,
                f"*In*: {evento.upper()}, {ano}.",
                "**Proceedings** [...].",
                f"{editora}, {ano}.",
                ponto(pag) if pag else "",
                doi,
            )
            if x
        )
    return f"{autores} {titulo} {', '.join(cont)}, {ano}. {doi}"


EVENTOS = [
    # (trecho do nome da fonte no OpenAlex, nome do evento em maiúsculas)
    (
        "neural information processing systems",
        "CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS",
    ),
    (
        "international conference on machine learning",
        "INTERNATIONAL CONFERENCE ON MACHINE LEARNING",
    ),
    ("learning representations", "INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS"),
    (
        "medical imaging with deep learning",
        "INTERNATIONAL CONFERENCE ON MEDICAL IMAGING WITH DEEP LEARNING",
    ),
]


def abnt_openalex(d: dict, acesso: str) -> str:
    autores = ponto(autores_abnt([tuple(a) for a in d["autores"]]))
    titulo = ponto(limpa(d["titulo"]))
    ano = d["ano"]
    b = d.get("biblio") or {}
    pag = (
        f"p. {b['first_page']}-{b['last_page']}"
        if b.get("first_page") and b.get("last_page")
        else ""
    )
    doi = d.get("doi", "")
    venue = d.get("venue", "")
    if doi and not doi.lower().startswith("10.48550"):
        link = f"DOI: https://doi.org/{doi}."
    elif d.get("link"):
        link = f"Disponível em: {d['link']}. Acesso em: {acesso}."
    else:
        link = ""
    if not venue:  # só no arXiv
        ident = doi.lower().split("arxiv.")[-1] if "arxiv" in doi.lower() else ""
        return (
            f"{autores} {titulo} **arXiv**, {ano}. Preprint arXiv:{ident}. "
            f"Disponível em: https://arxiv.org/abs/{ident}. Acesso em: {acesso}."
        )
    v = venue.lower()
    for trecho, evento in EVENTOS:
        if trecho in v:
            if "neural information" in trecho:
                vol = b.get("volume") or str(int(ano) - 1987)
                livro = f"**Advances in Neural Information Processing Systems** {vol}"
                return " ".join(
                    x
                    for x in (
                        f"{autores} {titulo} *In*: {evento}, {ano}.",
                        f"{livro}.",
                        f"Curran Associates, {ano}.",
                        f"{pag}." if pag else "",
                        link,
                    )
                    if x
                )
            return " ".join(
                x
                for x in (
                    f"{autores} {titulo} *In*: {evento}, {ano}.",
                    "**Proceedings** [...].",
                    f"{ano}.",
                    f"{pag}." if pag else "",
                    link,
                )
                if x
            )
    vol = f"v. {b['volume']}" if b.get("volume") else ""
    num = f"n. {b['issue']}" if b.get("issue") else ""
    partes = ", ".join(x for x in (f"**{venue}**", vol, num, pag, ano) if x)
    return f"{autores} {titulo} {partes}. {link}".strip()


def abnt_datacite(d: dict) -> str:
    autores = ponto(autores_abnt([tuple(a) for a in d["autores"]]))
    versao = f" Versão {d['versao']}." if d.get("versao") else ""
    titulo = titulo_destacado(limpa(d["titulo"]))
    doi = f"DOI: https://doi.org/{d['doi']}."
    return f"{autores} {titulo}.{versao} {d['editora']}, {d['ano']}. Conjunto de dados. {doi}"


def formata(entrada: dict, reg: dict) -> str:
    texto = _formata(entrada, reg)
    if entrada.get("ano_letra"):  # mesmo autor e mesmo ano: 2001a, 2001b (NBR 6023)
        ano = chave_token(entrada["chave"])[1]
        i = texto.rfind(f", {ano}.")
        texto = texto[:i] + f", {ano}{entrada['ano_letra']}." + texto[i + len(ano) + 3 :]
    return texto


def _formata(entrada: dict, reg: dict) -> str:
    acesso = data_acesso(reg.get("conferido_em", dt.date.today().isoformat()))
    if "manual" in entrada:
        return entrada["manual"].replace("{acesso}", acesso)
    meta = reg.get("meta")
    if not meta:
        return (
            f"[VERIFICAR: referência de {entrada['chave']} não conferida — {reg.get('motivo', '')}]"
        )
    if reg["fonte"].startswith("Crossref"):
        return abnt_crossref(meta, entrada)
    if reg["fonte"].startswith("DataCite"):
        return abnt_datacite(meta)
    return abnt_openalex(meta, acesso)


# ---------------------------------------------------------------- onde aparece
def textos_do_projeto() -> dict[str, str]:
    out = {}
    for p in (
        list(RAIZ.glob("*.md"))
        + list(RAIZ.glob("models/**/*.md"))
        + list(RAIZ.glob("docs/**/*.md"))
    ):
        if p.name != "REFERENCIAS.md":
            out[str(p.relative_to(RAIZ)).replace("\\", "/")] = p.read_text(encoding="utf-8")
    for p in sorted(RAIZ.glob("notebooks/*.ipynb")):
        nb = json.loads(p.read_text(encoding="utf-8"))
        out[f"notebooks/{p.stem}"] = "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"
        )
    for p in RAIZ.glob("src/**/*.py"):
        out[str(p.relative_to(RAIZ)).replace("\\", "/")] = p.read_text(encoding="utf-8")
    return out


CITACAO = re.compile(
    r"\b([A-ZÀ-Ý][\w'\-]+)"  # primeiro autor (último nome)
    r"(?: et al\.?| (?:&|e|and) [A-ZÀ-Ý][\w'\-]+"  # et al. ou "& Segundo"
    r"|(?:, [A-ZÀ-Ý][\w'\-]+)+,? (?:&|e) [A-ZÀ-Ý][\w'\-]+)?"  # "A, B & C"
    r",?\s\(?((?:19|20)\d\d)[a-z]?\b"
)


def citacoes(texto: str) -> Counter:
    return Counter((sem_acento(m.group(1)).lower(), m.group(2)) for m in CITACAO.finditer(texto))


def onde(token: tuple[str, str], indice: dict[str, Counter]) -> str:
    achados = [arq for arq, c in indice.items() if c.get(token)]
    nbs = sorted(a.split("/")[1].split("_")[0] for a in achados if a.startswith("notebooks/"))
    docs = sorted(a.replace(".md", "") for a in achados if not a.startswith(("notebooks/", "src/")))
    src = [a for a in achados if a.startswith("src/")]
    partes = (
        docs
        + ([f"notebooks {', '.join(nbs)}"] if nbs else [])
        + (["código em src/"] if src else [])
    )
    return "; ".join(partes) if partes else "não citada nos documentos (só no acervo)"


# ---------------------------------------------------------------- software
def versoes_python() -> dict[str, str]:
    lock = tomllib.loads((RAIZ / "uv.lock").read_text(encoding="utf-8"))
    return {p["name"].lower(): p.get("version", "") for p in lock.get("package", [])}


def versoes_web() -> dict[str, str]:
    lock = json.loads((RAIZ / "web" / "package-lock.json").read_text(encoding="utf-8"))
    return {
        k.removeprefix("node_modules/"): v.get("version", "")
        for k, v in lock.get("packages", {}).items()
        if k.startswith("node_modules/") and k.count("node_modules/") == 1
    }


SOFTWARE = [
    # (pacote, ecossistema, uso, endereço, chave da referência ou "")
    ("python", "py", "linguagem (3.12)", "https://www.python.org", ""),
    ("uv", "-", "ambiente e travamento das versões (uv.lock)", "https://docs.astral.sh/uv/", ""),
    ("numpy", "py", "cálculo numérico", "https://numpy.org", "Harris et al. 2020"),
    ("pandas", "py", "tabelas", "https://pandas.pydata.org", "McKinney 2010"),
    ("scipy", "py", "estatística", "https://scipy.org", "Virtanen et al. 2020"),
    (
        "scikit-learn",
        "py",
        "modelos tabulares, validação cruzada, calibração",
        "https://scikit-learn.org",
        "Pedregosa et al. 2011",
    ),
    (
        "statsmodels",
        "py",
        "estatística (testes, LOWESS)",
        "https://www.statsmodels.org",
        "Seabold & Perktold 2010",
    ),
    (
        "scikit-posthocs",
        "py",
        "testes post hoc (Nemenyi)",
        "https://github.com/maximtrp/scikit-posthocs",
        "Terpilowski 2019",
    ),
    (
        "imbalanced-learn",
        "py",
        "SMOTE na replicação do vazamento (2.6)",
        "https://imbalanced-learn.org",
        "Lemaître, Nogueira & Aridas 2017",
    ),
    ("xgboost", "py", "XGBoost", "https://xgboost.readthedocs.io", "Chen & Guestrin 2016"),
    ("lightgbm", "py", "LightGBM", "https://lightgbm.readthedocs.io", "Ke et al. 2017"),
    ("catboost", "py", "CatBoost", "https://catboost.ai", "Prokhorenkova et al. 2018"),
    ("optuna", "py", "busca de hiperparâmetros", "https://optuna.org", "Akiba et al. 2019"),
    ("shap", "py", "SHAP", "https://github.com/shap/shap", "Lundberg & Lee 2017"),
    ("lime", "py", "LIME", "https://github.com/marcotcr/lime", "Ribeiro, Singh & Guestrin 2016"),
    ("matplotlib", "py", "figuras", "https://matplotlib.org", "Hunter 2007"),
    ("seaborn", "py", "figuras estatísticas", "https://seaborn.pydata.org", "Waskom 2021"),
    ("torch", "py", "redes neurais (CUDA 12.8)", "https://pytorch.org", "Paszke et al. 2019"),
    (
        "torchvision",
        "py",
        "EfficientNet-B0, ResNet-50, DenseNet-121 e pesos ImageNet",
        "https://pytorch.org/vision",
        "Paszke et al. 2019",
    ),
    (
        "torchxrayvision",
        "py",
        "rede e segmentação pré-treinadas em radiografias (5C)",
        "https://github.com/mlmed/torchxrayvision",
        "Cohen et al. 2022",
    ),
    (
        "grad-cam",
        "py",
        "Grad-CAM",
        "https://github.com/jacobgil/pytorch-grad-cam",
        "Selvaraju et al. 2017",
    ),
    (
        "opencv-python-headless",
        "py",
        "CLAHE e processamento de imagem",
        "https://opencv.org",
        "Zuiderveld 1994",
    ),
    ("pydicom", "py", "leitura de DICOM (RSNA, VinDr)", "https://pydicom.github.io", ""),
    (
        "pylibjpeg",
        "py",
        "decodificação JPEG dos DICOM do VinDr",
        "https://github.com/pydicom/pylibjpeg",
        "",
    ),
    ("pillow", "py", "leitura de imagens", "https://python-pillow.org", ""),
    (
        "imagehash",
        "py",
        "duplicatas por hash perceptual",
        "https://github.com/JohannesBuchner/imagehash",
        "",
    ),
    ("jupyterlab", "py", "notebooks", "https://jupyter.org", "Kluyver et al. 2016"),
    ("streamlit", "py", "interface da versão beta (7.2)", "https://streamlit.io", ""),
    ("fastapi", "py", "API local da ferramenta", "https://fastapi.tiangolo.com", ""),
    ("uvicorn", "py", "servidor da API", "https://www.uvicorn.org", ""),
    ("pydantic", "py", "validação das entradas da API", "https://docs.pydantic.dev", ""),
    ("pytest", "py", "testes Python", "https://pytest.org", ""),
    ("ruff", "py", "estilo e erros do código", "https://docs.astral.sh/ruff/", ""),
    ("react", "web", "interface web", "https://react.dev", ""),
    ("vite", "web", "empacotamento da interface", "https://vite.dev", ""),
    ("tailwindcss", "web", "estilos", "https://tailwindcss.com", ""),
    (
        "@radix-ui/react-select",
        "web",
        "componentes acessíveis (Radix)",
        "https://www.radix-ui.com",
        "",
    ),
    ("typescript", "web", "linguagem da interface", "https://www.typescriptlang.org", ""),
    ("vitest", "web", "testes de componentes", "https://vitest.dev", ""),
    (
        "@playwright/test",
        "web",
        "testes de ponta a ponta e prints (Edge)",
        "https://playwright.dev",
        "",
    ),
    (
        "axe-core",
        "web",
        "testes automáticos de acessibilidade",
        "https://github.com/dequelabs/axe-core",
        "Deque Systems",
    ),
    (
        "@fontsource-variable/atkinson-hyperlegible-next",
        "web",
        "fonte para baixa visão, embutida",
        "https://fontsource.org",
        "Braille Institute",
    ),
    (
        "@fontsource-variable/ibm-plex-sans",
        "web",
        "fonte da interface, embutida",
        "https://www.ibm.com/plex/",
        "",
    ),
    ("lucide-react", "web", "ícones", "https://lucide.dev", ""),
]

PESOS = [
    (
        "ImageNet (torchvision)",
        "pesos iniciais da EfficientNet-B0, ResNet-50 e DenseNet-121 (Fase 5)",
        "https://pytorch.org/vision/stable/models.html",
        "Tan & Le 2019; He et al. 2016; Huang et al. 2017",
    ),
    (
        'TorchXRayVision DenseNet-121 "all"',
        "rede pré-treinada em radiografias de vários hospitais (5C); SHA-256 conferido ao carregar",
        "https://github.com/mlmed/torchxrayvision",
        "Cohen et al. 2022",
    ),
    (
        "TorchXRayVision PSPNet",
        "segmentação dos pulmões para o recorte (5C.2c)",
        "https://github.com/mlmed/torchxrayvision",
        "Zhao et al. 2017; Lian et al. 2021",
    ),
]


# ---------------------------------------------------------------- documento
CABECALHO = """# Referências do projeto

Lista única de tudo o que o projeto usou: artigos, livros, bases de dados, software, modelos
pré-treinados, normas e páginas. Gerada por `scripts/montar_referencias.py` a partir de
`configs/referencias.json` (etapa 8.4). Para incluir uma referência, edite o JSON e rode o
script; não edite este arquivo à mão.

## Como usar

- **No texto do TCC, entra só o que for citado** (NBR 6023). Esta lista é o acervo do projeto:
  copie dela as referências que o texto de fato citar.
- **Conferência:** cada referência traz a fonte em que os metadados foram conferidos e a data.
  Uma referência só conta como conferida se a fonte devolveu o mesmo primeiro autor e o mesmo
  ano da citação; o resto está em [Pendências](#pendências-verificar), nunca completado por
  suposição.
- **Onde aparece:** documentos, notebooks e código que citam a referência, achados por busca
  automática da forma "Autor ano". O teste `tests/test_referencias.py` confere que toda
  citação dessa forma tem referência aqui.
- **Acervo:** os PDFs ficam em `explore/`, fora do git por direitos autorais.

### Premissas da formatação (ABNT NBR 6023:2025)

- Destaque em **negrito** no título do periódico ou do livro.
- Prenomes abreviados; até 3 autores, todos; 4 ou mais, o primeiro seguido de *et al.*
- Data da publicação só com o ano; local do periódico omitido (não consta nos metadados do
  Crossref); local da editora só quando conferido.
- Trabalhos em evento: nome do evento em maiúsculas, sem número e cidade do evento (não
  constam nos metadados).
- DOI sempre que existe; sem DOI, link com data de acesso.
- Ordem alfabética dentro de cada grupo.

Pontos para decidir com o orientador: se a UFSJ pede o local dos periódicos, o número e a
cidade dos eventos ou os prenomes por extenso. O serviço de normalização da biblioteca confere
a versão final.
"""


def gera(semente: dict, cache: dict) -> str:
    indice = {arq: citacoes(t) for arq, t in textos_do_projeto().items()}
    linhas = [CABECALHO]
    pend = []
    resumo = Counter()

    def bloco(titulo: str, entradas: list[dict], com_onde: bool, extra=None):
        linhas.append(f"\n## {titulo}\n")
        for e in sorted(
            entradas,
            key=lambda x: sem_acento(formata(x, cache.get(x["chave"], {})).lstrip("[").upper()),
        ):
            reg = cache.get(e["chave"], {})
            ref = formata(e, reg)
            ok = reg.get("ok", False)
            resumo["ok" if ok else "pendente"] += 1
            fonte = reg.get("fonte") or (
                "página conferida" if "pagina" in reg else "referência montada à mão"
            )
            if "pagina" in reg and reg["pagina"].get("status"):
                fonte += f" (HTTP {reg['pagina']['status']})"
            selo = "conferida" if ok else "**pendente**"
            meta = [f"`{e['chave']}`", f"{selo}: {fonte}, {reg.get('conferido_em', '—')}"]
            if com_onde:
                meta.append("aparece em: " + onde(chave_token(e["chave"]), indice))
            if e.get("nota"):
                meta.append(e["nota"])
            if extra:
                meta += extra(e)
            if e.get("explore"):
                meta.append(
                    "PDF em `explore/`"
                    if e["explore"].endswith(".pdf")
                    else "links ou cópia em `explore/`"
                )
            linhas.append(f"{ref}  \n<sub>{' · '.join(meta)}</sub>\n")
            if not ok or reg.get("motivo"):
                pend.append((e["chave"], reg.get("motivo") or "não conferida"))

    bloco("1. Artigos, livros e capítulos", semente["bibliografia"], True)
    bloco(
        "2. Bases de dados",
        semente["dados"],
        False,
        lambda e: [f"acesso: {e['acesso']}"] if e.get("acesso") else [],
    )
    bloco("3. Normas, diretrizes e regulação", semente["normas"], False)
    bloco("4. Páginas, ferramentas e termos de uso", semente["web"], False)

    vpy, vweb = versoes_python(), versoes_web()
    linhas.append("\n## 5. Software e bibliotecas\n")
    linhas.append(
        "Versões exatas: `uv.lock` (Python) e `web/package-lock.json` (interface). A coluna "
        '"referência" aponta a publicação que os autores pedem que se cite, quando existe.\n'
    )
    linhas.append(
        "| software | versão | uso no projeto | endereço | referência |\n|---|---|---|---|---|"
    )
    for nome, eco, uso, url, ref in SOFTWARE:
        if eco == "py":
            ver = (
                vpy.get(nome, "")
                if nome != "python"
                else f"{sys.version_info.major}.{sys.version_info.minor}"
            )
        elif eco == "web":
            ver = vweb.get(nome, "")
        else:
            ver = "—"
        linhas.append(f"| {nome} | {ver or '—'} | {uso} | {url} | {ref or '—'} |")
    linhas.append("\n### Modelos pré-treinados\n")
    linhas.append("| modelo | uso | onde obter | referência |\n|---|---|---|---|")
    for nome, uso, url, ref in PESOS:
        linhas.append(f"| {nome} | {uso} | {url} | {ref} |")

    linhas.append("\n## 6. Acervo da pasta `explore/`\n")
    linhas.append(
        "Arquivos de leitura juntados pelo discente (fora do git). Cada um aponta a referência "
        "acima ou diz por que não tem uma.\n"
    )
    linhas.append("| arquivo | referência |\n|---|---|")
    mapa = {}
    for grupo in ("bibliografia", "dados", "normas", "web"):
        for e in semente[grupo]:
            if e.get("explore"):
                mapa[e["explore"]] = f"`{e['chave']}`"
    mapa |= semente.get("explore_fora", {})
    for arq in sorted(mapa):
        linhas.append(f"| `{arq}` | {mapa[arq]} |")

    linhas.append("\n## Pendências [VERIFICAR]\n")
    if pend:
        linhas.append("| referência | o que conferir |\n|---|---|")
        linhas += [f"| `{c}` | {m} |" for c, m in pend]
    else:
        linhas.append("Nenhuma.")
    linhas.append(
        f"\n---\n{resumo['ok']} referências conferidas, {resumo['pendente']} pendentes. "
        f"Busca feita em {max((r.get('conferido_em', '') for r in cache.values()), default='—')}.\n"
    )
    return "\n".join(linhas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buscar", action="store_true", help="consulta as fontes e atualiza o cache")
    ap.add_argument("--so", nargs="*", help="busca só estas chaves")
    args = ap.parse_args()
    semente = json.loads(SEMENTE.read_text(encoding="utf-8"))
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    if args.buscar:
        hoje = dt.date.today().isoformat()
        for grupo in ("bibliografia", "dados", "normas", "web"):
            for e in semente[grupo]:
                if args.so and e["chave"] not in args.so:
                    continue
                cache[e["chave"]] = buscar(e, hoje)
                r = cache[e["chave"]]
                print(
                    f"{'ok ' if r['ok'] else '-- '} {e['chave']:<42} "
                    f"{r.get('fonte', ''):<28} {r['motivo']}"
                )
                time.sleep(0.3)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    SAIDA.write_text(gera(semente, cache), encoding="utf-8")
    print(f"gerado {SAIDA.name}")


if __name__ == "__main__":
    main()
