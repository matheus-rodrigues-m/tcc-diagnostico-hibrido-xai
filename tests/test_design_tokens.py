"""Identidade visual (etapa 7.7): tokens, contraste, daltonismo e coerência do guia.

Os números de referência dos testes de ΔE vêm do validador independente da skill dataviz
(`validate_palette.js`), rodado na 7.7 sobre as mesmas cores: as duas implementações precisam
concordar.
"""

from __future__ import annotations

import importlib.util
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "docs" / "identidade_visual"
_spec = importlib.util.spec_from_file_location("build_design_tokens",
                                               ROOT / "scripts" / "build_design_tokens.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

SPEC = B.load()
COLORS = B.resolve(SPEC)


def _hue(hex_: str) -> float:
    _, a, b = B._linear_to_oklab(*B.hex_to_linear(hex_))
    return math.degrees(math.atan2(b, a)) % 360


def _chroma(hex_: str) -> float:
    _, a, b = B._linear_to_oklab(*B.hex_to_linear(hex_))
    return math.hypot(a, b)


# ------------------------------------------------------------------ matemática de cor


def test_color_math_matches_references():
    assert B.contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert B.contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)
    assert B.oklch_to_hex(0.627955, 0.257683, 29.2339) == "#ff0000"  # vermelho sRGB em OKLCH
    assert B.oklch_to_hex(1.0, 0.0, 0.0) == "#ffffff"
    # fora da gama: o croma é reduzido, a cor continua válida
    assert re.fullmatch(r"#[0-9a-f]{6}", B.oklch_to_hex(0.7, 0.5, 150))


@pytest.mark.parametrize(("a", "b", "normal", "cvd"), [
    ("#eb6263", "#338ced", 30.7, 20.7),   # divergente, tema escuro
    ("#ec4647", "#2370cd", 34.0, 21.0),   # divergente, tema claro (D7.9)
    ("#cf4040", "#d48e00", 18.5, 13.1),   # faixas alto × indeterminado, escuro
    ("#a5292b", "#c4781d", 19.1, 16.6),   # faixas alto × indeterminado, claro
])
def test_delta_e_agrees_with_independent_validator(a, b, normal, cvd):
    assert B.delta_e(a, b) == pytest.approx(normal, abs=0.1)
    assert min(B.delta_e(a, b, k) for k in B._MACHADO) == pytest.approx(cvd, abs=0.1)


# ------------------------------------------------------------------ tokens


def test_generated_files_are_in_sync_and_all_checks_pass():
    assert B.build(write=False) == []


def test_every_pair_meets_its_minimum():
    rows, failures = B.check(SPEC, COLORS)
    assert failures == []
    assert len(rows) == len(SPEC["pares"]) * len(B.THEMES)
    hc_text = [r for r in rows if "alto-contraste" in r[0] and r[3] == "texto"]
    assert hc_text and min(r[4] for r in hc_text) >= 7.0  # WCAG 1.4.6 (AAA)


def test_all_themes_define_the_same_tokens():
    names = set(COLORS["escuro"])
    for theme in B.THEMES:
        assert set(COLORS[theme]) == names, theme
    for fg, bg, kind in SPEC["pares"]:
        assert fg in names and bg in names and kind in B.MINIMUM[False]


def test_dark_is_the_default_theme():
    css = (DIR / "tokens.css").read_text(encoding="utf-8")
    first = css.index("/* tema: escuro */")
    assert css[first:].lstrip().split("\n")[1].startswith(":root")
    assert "color-scheme: dark" in css and "color-scheme: light" in css


CLINICAL = ["zona-baixo", "zona-indeterminado", "zona-alto", "viz-aumenta", "viz-diminui",
            "alerta-icone", "alerta-borda", "atencao-icone", "atencao-borda"]


@pytest.mark.parametrize("theme", B.THEMES)
def test_no_clinical_color_is_green(theme):
    """Verde = estado do sistema (modelos prontos, integridade); nunca um resultado clínico
    (um "baixo risco" não exclui doença, D3.10; um raio-X negativo não exclui pneumonia)."""
    for name in CLINICAL:
        assert not 115 <= _hue(COLORS[theme][name]) <= 175, (theme, name, COLORS[theme][name])


@pytest.mark.parametrize("theme", B.THEMES)
def test_brand_does_not_collide_with_meaning(theme):
    """Acento da marca longe (≥ 25° de matiz) do azul dos gráficos, do verde de sistema e do
    vermelho de alerta (color-theory: checagem de colisão marca × semântica)."""
    brand = _hue(COLORS[theme]["marca-fundo"])
    for name in ("viz-diminui", "sucesso-icone", "alerta-icone", "atencao-icone"):
        other = _hue(COLORS[theme][name])
        gap = min(abs(brand - other), 360 - abs(brand - other))
        assert gap >= 25, (theme, name, round(gap))
    assert _chroma(COLORS[theme]["marca-fundo"]) > 0.05


def test_diverging_palette_of_d7_9_is_preserved():
    for theme, pair in (("claro", ("#2370cd", "#ec4647")), ("escuro", ("#338ced", "#eb6263"))):
        assert (COLORS[theme]["viz-diminui"], COLORS[theme]["viz-aumenta"]) == pair


# ------------------------------------------------------------------ guia, fontes e marca


def test_guide_only_uses_defined_tokens():
    css = (DIR / "tokens.css").read_text(encoding="utf-8")
    defined = set(re.findall(r"--([a-z0-9-]+):", css))
    html = (DIR / "guia_visual.html").read_text(encoding="utf-8")
    used = set(re.findall(r"var\(--([a-z0-9-]+)\)", html))
    assert used and used <= defined, used - defined
    # nenhuma cor literal fora da rampa do Grad-CAM e do fundo preto da imagem
    style = re.sub(r"/\*.*?\*/", "", html[html.index("<style>"):html.index("</style>")],
                   flags=re.S)
    literals = set(re.findall(r"#[0-9a-fA-F]{3,8}\b", style))
    assert literals <= {"#8a8f96", "#000"}, literals


def test_embedded_fonts_exist_with_licenses():
    fonts = DIR / "fontes"
    css = (fonts / "fontes.css").read_text(encoding="utf-8")
    files = re.findall(r"url\(\./([^)]+)\)", css)
    assert len(files) == 4
    for f in files:
        assert (fonts / f).stat().st_size > 10_000
    for lic in ("OFL-IBM-Plex-Sans.txt", "OFL-IBM-Plex-Mono.txt",
                "OFL-Atkinson-Hyperlegible-Next.txt"):
        assert "SIL Open Font License" in (fonts / lic).read_text(encoding="utf-8")
    tokens_css = (DIR / "tokens.css").read_text(encoding="utf-8")
    for family in ("IBM Plex Sans Variable", "IBM Plex Mono",
                   "Atkinson Hyperlegible Next Variable"):
        assert family in css and family in tokens_css
    assert "http" not in css  # nada vem da internet


def test_brand_svgs_are_valid_and_share_the_geometry():
    paths = set()
    for svg in (DIR / "marca").glob("*.svg"):
        root = ET.parse(svg).getroot()
        assert root.get("viewBox") == "0 0 32 32" and root.get("aria-label") == "Segunda Leitura"
        ns = "{http://www.w3.org/2000/svg}"
        paths.add(root.find(f"{ns}path").get("d"))
        assert len(root.findall(f"{ns}circle")) == 2
    assert len(paths) == 1


# ------------------------------------------------------------------ interface web (7.8)


def test_web_interface_uses_only_tokens():
    """Nenhuma cor literal no código da interface: tudo vem dos tokens (tokens.css gerado). As
    exceções são a rampa do mapa de evidência (manual §4.6), o fundo preto da radiografia e o
    branco atrás das figuras do matplotlib."""
    src = ROOT / "web" / "src"
    if not src.is_dir():
        pytest.skip("interface web ausente")
    allowed = {"#8a8f96"}
    found = {}
    for f in [*src.rglob("*.tsx"), *src.rglob("*.ts"), *src.rglob("*.css")]:
        if f.name == "tokens.css" or "test" in f.parts:
            continue
        text = re.sub(r"/\*.*?\*/", "", f.read_text(encoding="utf-8"), flags=re.S)
        text = re.sub(r"//[^\n]*", "", text)
        hexes = set(re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", text)) - allowed
        classes = re.findall(r"(?:bg|text|border|fill|stroke)-\[(?!var\()[^\]]+\]", text)
        arbitrary = {a for a in classes
                     if not re.search(r"\[\d+(\.\d+)?(px|rem|em)\]$", a)}  # medida, não cor
        arbitrary -= {"bg-[black]", "bg-[white]"}
        if hexes or arbitrary:
            found[f.name] = hexes | arbitrary
    assert not found, found
    css = (src / "styles" / "app.css").read_text(encoding="utf-8")
    assert "--color-*: initial" in css  # a paleta padrão do Tailwind fica desligada
