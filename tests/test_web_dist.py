"""Etapa 7.11 (D7.37): a interface compilada versionada (web/dist) corresponde às fontes.

O `npm run build` grava em web/dist/origem.json o SHA-256 das fontes que entram no build
(web/scripts/carimbo.mjs). Este teste refaz a mesma conta: se alguém mudou a interface e não
recompilou, o dist/ versionado está velho e o teste falha com a instrução de como corrigir.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from tcc_diag.paths import PROJECT_ROOT

WEB = PROJECT_ROOT / "web"
FIXOS = ["index.html", "package-lock.json", "vite.config.ts", "tsconfig.app.json"]


def fontes() -> list[str]:
    """Mesma seleção de web/scripts/carimbo.mjs: fontes do build, sem testes."""
    out = list(FIXOS)
    for pasta in ("src", "public"):
        for p in (WEB / pasta).rglob("*"):
            rel = p.relative_to(WEB).as_posix()
            if p.is_file() and not rel.startswith("src/test/") and not p.name.endswith(
                    (".test.ts", ".test.tsx")):
                out.append(rel)
    return sorted(out)


def carimbo() -> str:
    h = hashlib.sha256()
    for f in fontes():
        h.update((f + "\n").encode("utf-8"))
        h.update((WEB / f).read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8"))
    return h.hexdigest()


@pytest.mark.skipif(not (WEB / "dist" / "origem.json").is_file(), reason="web/dist não compilado")
def test_versioned_build_matches_the_sources():
    origem = json.loads((WEB / "dist" / "origem.json").read_text(encoding="utf-8"))
    assert origem["arquivos"] == len(fontes())
    assert origem["sha256"] == carimbo(), (
        "web/dist está desatualizado em relação a web/src: rode `npm run build` em web/ e "
        "versione a pasta dist/ junto com a mudança")


def test_build_serves_the_app_offline():
    """O index compilado não pede nada de fora (fontes e ícones vão em dist/assets)."""
    index = (WEB / "dist" / "index.html")
    if not index.is_file():
        pytest.skip("web/dist não compilado")
    html = index.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    css = " ".join(p.read_text(encoding="utf-8") for p in (WEB / "dist" / "assets").glob("*.css"))
    assert "https://" not in css and "@import" not in css
