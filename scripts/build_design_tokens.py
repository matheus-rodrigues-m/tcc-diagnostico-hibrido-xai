"""Gera os tokens da identidade visual (etapa 7.7) a partir de `docs/identidade_visual/tokens.json`.

Fonte única (Sculley et al. 2015, p. 5): as cores são definidas uma vez, em OKLCH (escala
perceptualmente uniforme), e daqui saem
- `tokens.css` (aqui e em `web/src/styles/`): variáveis CSS dos quatro temas (escuro, claro e
  os dois de alto contraste), usadas pela interface (7.8) e pelo guia visual;
- `TOKENS_GERADOS.md`: tabela com o hex e o contraste medido de cada par, citada pelo manual.

Checagens (falham a geração e os testes, `tests/test_design_tokens.py`):
- contraste WCAG 2.2 de cada par declarado: texto ≥ 4,5:1 (1.4.3) e componentes ≥ 3:1 (1.4.11);
  nos temas de alto contraste, texto ≥ 7:1 (1.4.6) e componentes (bordas, foco) ≥ 4,5:1; marcas
  gráficas (faixas, barras) ≥ 3:1 em todos os temas, sempre acompanhadas de rótulo de texto;
- visualização: pares que precisam ser distinguidos (aumenta × diminui; faixas da escala) com
  ΔE OKLab ×100 ≥ 15 na visão comum e ≥ 8 sob protanopia e deuteranopia simuladas
  (Machado, Oliveira & Fernandes 2009, severidade 1), os mesmos limites do validador usado na D7.9.

Uso: python scripts/build_design_tokens.py [--check]   (--check: só confere, sem gravar)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "docs" / "identidade_visual"
SOURCE = DIR / "tokens.json"
CSS_OUT = DIR / "tokens.css"
WEB_CSS_OUT = ROOT / "web" / "src" / "styles" / "tokens.css"  # cópia usada pela interface (7.8)
MD_OUT = DIR / "TOKENS_GERADOS.md"

THEMES = ["escuro", "claro", "escuro-alto-contraste", "claro-alto-contraste"]
SELECTORS = {
    "escuro": ':root,\n[data-tema="escuro"]',
    "claro": '[data-tema="claro"]',
    "escuro-alto-contraste":
        '[data-contraste="alto"],\n[data-tema="escuro"][data-contraste="alto"]',
    "claro-alto-contraste": '[data-tema="claro"][data-contraste="alto"]',
}
SCHEME = {"escuro": "dark", "claro": "light", "escuro-alto-contraste": "dark",
          "claro-alto-contraste": "light"}
MINIMUM = {  # por tipo de par; chave = tema de alto contraste?
    False: {"texto": 4.5, "componente": 3.0, "grafico": 3.0},
    True: {"texto": 7.0, "componente": 4.5, "grafico": 3.0},
}
NORMAL_FLOOR, CVD_FLOOR = 15.0, 8.0

# ------------------------------------------------------------------ matemática de cor


def _oklab_to_linear(L: float, a: float, b: float) -> tuple[float, float, float]:
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    lc, mc, sc = l_ ** 3, m_ ** 3, s_ ** 3
    return (4.0767416621 * lc - 3.3077115913 * mc + 0.2309699292 * sc,
            -1.2684380046 * lc + 2.6097574011 * mc - 0.3413193965 * sc,
            -0.0041960863 * lc - 0.7034186147 * mc + 1.7076147010 * sc)


def _linear_to_oklab(r: float, g: float, b: float) -> tuple[float, float, float]:
    lc = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    mc = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    sc = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = (math.copysign(abs(v) ** (1 / 3), v) for v in (lc, mc, sc))
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def _encode(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _decode(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def oklch_to_hex(L: float, C: float, H: float) -> str:
    """OKLCH → hex sRGB; fora da gama, reduz o croma (mantém luminosidade e matiz)."""
    def rgb(c: float) -> tuple[float, float, float]:
        h = math.radians(H)
        return _oklab_to_linear(L, c * math.cos(h), c * math.sin(h))

    def inside(v: tuple[float, float, float]) -> bool:
        return all(-1e-6 <= x <= 1 + 1e-6 for x in v)

    c = C
    if not inside(rgb(C)):
        lo, hi = 0.0, C
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if inside(rgb(mid)) else (lo, mid)
        c = lo
    return "#" + "".join(f"{round(_encode(min(1.0, max(0.0, x))) * 255):02x}" for x in rgb(c))


def hex_to_linear(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(_decode(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4))


def luminance(h: str) -> float:
    r, g, b = hex_to_linear(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# Machado, Oliveira & Fernandes (2009), severidade 1,0, em RGB linear
_MACHADO = {
    "protanopia": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216),
                   (-0.003882, -0.048116, 1.051998)),
    "deuteranopia": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413),
                     (-0.011820, 0.042940, 0.968881)),
}


def _lab(h: str, cvd: str | None = None) -> tuple[float, float, float]:
    rgb = hex_to_linear(h)
    if cvd:
        rgb = tuple(min(1, max(0, sum(m * v for m, v in zip(row, rgb, strict=True))))
                    for row in _MACHADO[cvd])
    return _linear_to_oklab(*rgb)


def delta_e(a: str, b: str, cvd: str | None = None) -> float:
    """Distância euclidiana em OKLab × 100 (a mesma escala do validador da D7.9)."""
    return 100 * math.dist(_lab(a, cvd), _lab(b, cvd))


# ------------------------------------------------------------------ resolução dos tokens


def load(path: Path = SOURCE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def primitives(spec: dict) -> dict[str, str]:
    out = {}
    for family, steps in spec["primitivos"].items():
        if family.startswith("_"):
            continue
        for step, value in steps.items():
            if step.startswith("_"):
                continue
            out[f"{family}.{step}"] = (value if isinstance(value, str)
                                       else oklch_to_hex(*value))
    return out


def resolve(spec: dict) -> dict[str, dict[str, str]]:
    """Tema → {token semântico: hex}. Um valor é referência a primitivo ("ardosia.900"),
    hex literal ou referência a outro token do mesmo tema ("@texto")."""
    prim = primitives(spec)
    out = {}
    for theme in THEMES:
        raw = dict(spec["temas"][theme])
        base = raw.pop("_herda", None)
        if base:
            raw = {**spec["temas"][base], **raw}
            raw.pop("_herda", None)
        res: dict[str, str] = {}

        def get(name: str, raw=raw, res=res) -> str:
            if name not in res:
                v = raw[name]
                res[name] = (get(v[1:]) if v.startswith("@")
                             else v.lower() if v.startswith("#") else prim[v])
            return res[name]

        for name in raw:
            if not name.startswith("_"):
                get(name)
        out[theme] = res
    return out


def check(spec: dict, colors: dict[str, dict[str, str]] | None = None) -> tuple[list, list]:
    """Mede todos os pares declarados; devolve (linhas da tabela, falhas)."""
    colors = colors or resolve(spec)
    rows, failures = [], []
    for theme in THEMES:
        hc = "alto-contraste" in theme
        for fg, bg, kind in spec["pares"]:
            need = MINIMUM[hc][kind]
            r = contrast(colors[theme][fg], colors[theme][bg])
            rows.append((theme, fg, bg, kind, r, need))
            if r < need:
                failures.append(f"{theme}: {fg} sobre {bg} = {r:.2f}:1 (mínimo {need}:1)")
        for a, b in spec["distinguir"]:
            ca, cb = colors[theme][a], colors[theme][b]
            normal = delta_e(ca, cb)
            cvd = min(delta_e(ca, cb, k) for k in _MACHADO)
            if normal < NORMAL_FLOOR or cvd < CVD_FLOOR:
                failures.append(f"{theme}: {a} × {b} indistinguíveis "
                                f"(ΔE {normal:.1f} comum, {cvd:.1f} daltonismo)")
    return rows, failures


# ------------------------------------------------------------------ saídas


def _css_block(selector: str, items: dict[str, str], scheme: str | None = None) -> str:
    lines = [f"{selector} {{"]
    if scheme:
        lines.append(f"  color-scheme: {scheme};")
    lines += [f"  --{k}: {v};" for k, v in items.items()]
    return "\n".join(lines) + "\n}\n"


def render_css(spec: dict, colors: dict[str, dict[str, str]]) -> str:
    head = ("/* GERADO por scripts/build_design_tokens.py a partir de tokens.json; "
            "não editar à mão.\n"
            "   Manual: docs/identidade_visual/MANUAL_IDENTIDADE_VISUAL.md */\n\n")
    constants = {}
    for group, items in spec["constantes"].items():
        if not group.startswith("_"):
            constants.update({f"{group}-{k}": v for k, v in items.items()})
    parts = [head, _css_block(":root", constants)]
    for theme in THEMES:
        parts.append(f"\n/* tema: {theme} */\n")
        parts.append(_css_block(SELECTORS[theme],
                                {f"cor-{k}": v for k, v in colors[theme].items()},
                                SCHEME[theme]))
    return "".join(parts)


def render_md(spec: dict, colors: dict[str, dict[str, str]], rows: list) -> str:
    out = ["# Tokens gerados (não editar à mão)", "",
           "Gerado por `scripts/build_design_tokens.py` a partir de `tokens.json`. "
           "Contraste pela fórmula da WCAG 2.2; mínimo entre parênteses.", "",
           "## Cores por tema", "",
           "| Token | " + " | ".join(THEMES) + " |", "|---|" + "---|" * len(THEMES)]
    for name in colors["escuro"]:
        out.append(f"| `--cor-{name}` | " + " | ".join(f"`{colors[t][name]}`" for t in THEMES)
                   + " |")
    out += ["", "## Contrastes medidos", "",
            "| Par | Tipo | " + " | ".join(THEMES) + " |", "|---|---|" + "---|" * len(THEMES)]
    by_pair: dict[tuple, dict] = {}
    for theme, fg, bg, kind, r, need in rows:
        by_pair.setdefault((fg, bg, kind), {})[theme] = f"{r:.2f} ({need:g})"
    for (fg, bg, kind), vals in by_pair.items():
        out.append(f"| `{fg}` / `{bg}` | {kind} | " + " | ".join(vals[t] for t in THEMES) + " |")
    out += ["", "## Pares que precisam ser distinguidos (ΔE OKLab × 100)", "",
            f"Mínimos: {NORMAL_FLOOR:g} na visão comum e {CVD_FLOOR:g} sob protanopia e "
            "deuteranopia simuladas (Machado et al. 2009).", "",
            "| Par | Tema | Comum | Protanopia | Deuteranopia |", "|---|---|---|---|---|"]
    for a, b in spec["distinguir"]:
        for theme in THEMES:
            ca, cb = colors[theme][a], colors[theme][b]
            out.append(f"| `{a}` × `{b}` | {theme} | {delta_e(ca, cb):.1f} | "
                       f"{delta_e(ca, cb, 'protanopia'):.1f} | "
                       f"{delta_e(ca, cb, 'deuteranopia'):.1f} |")
    return "\n".join(out) + "\n"


def build(write: bool = True) -> list[str]:
    spec = load()
    colors = resolve(spec)
    rows, failures = check(spec, colors)
    css, md = render_css(spec, colors), render_md(spec, colors, rows)
    outputs = ((CSS_OUT, css), (WEB_CSS_OUT, css), (MD_OUT, md))
    if write and not failures:
        for path, text in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    elif not write:
        for path, text in outputs:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                failures.append(f"{path.name} desatualizado: rode scripts/build_design_tokens.py")
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    problems = build(write=not ap.parse_args().check)
    for p in problems:
        print("FALHA:", p)
    print("ok" if not problems else f"{len(problems)} falha(s)")
    sys.exit(1 if problems else 0)
