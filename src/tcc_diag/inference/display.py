"""Funções de exibição da interface (etapa 7.2): sobreposição do Grad-CAM e gráfico das
contribuições. Ficam em `src/` para serem testadas sem a tela.

Cores (método de visualização do projeto; paleta conferida com o validador de daltonismo):
- **Grad-CAM:** rampa sequencial de um só tom (azul claro → escuro) com transparência
  proporcional à evidência; nunca arco-íris (o *jet* comum distorce a leitura de magnitude);
- **contribuições:** par divergente azul (diminui o risco) ↔ vermelho (aumenta), a partir do
  zero. A direção também está no texto ("aumenta"/"diminui") e no lado da barra, nunca só na cor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tcc_diag.inference.schemas import Contribution
from tcc_diag.vision import gradcam as G

DIVERGING = {"aumenta": "#ec4647", "diminui": "#2370cd"}
SEQ_LIGHT, SEQ_DARK = "#519ced", "#0e3d7e"  # degraus 350 → 700 da rampa azul
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def gradcam_layer(mass: list | np.ndarray | None, size: int = 256,
                  alpha_max: float = 0.65, gamma: float = 1.5) -> np.ndarray:
    """Camada RGBA (size × size, uint8) do mapa 7 × 7: cor na rampa de um tom e transparência
    crescente com a evidência (m^γ). Mapa ausente → camada toda transparente. A interface web
    sobrepõe esta camada à radiografia com opacidade ajustável (7.6)."""
    out = np.zeros((size, size, 4), np.uint8)
    if mass is None:
        return out
    m = G.upsample(np.asarray(mass, np.float32)[None], size=size)[0].astype(np.float64)
    m = np.clip(m / m.max(), 0, 1) if m.max() > 0 else np.zeros_like(m)
    color = _rgb(SEQ_LIGHT) + (_rgb(SEQ_DARK) - _rgb(SEQ_LIGHT)) * m[..., None]
    # transparência cresce mais devagar que a evidência (m^γ): regiões fracas não cobrem a
    # radiografia; os tons claros da rampa sobre o pulmão claro viravam névoa (7.2)
    out[..., :3] = np.clip(np.round(color), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(255 * alpha_max * m**gamma), 0, 255).astype(np.uint8)
    return out


def gradcam_overlay(image: np.ndarray, mass: list | np.ndarray | None,
                    alpha_max: float = 0.65, gamma: float = 1.5) -> np.ndarray:
    """Radiografia (uint8 2D) com o mapa 7 × 7 sobreposto (RGB uint8). Mapa ausente → a própria
    radiografia em RGB ("nenhuma evidência localizada")."""
    gray = np.asarray(image, dtype=np.float64)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if mass is None:
        return rgb.astype(np.uint8)
    if gray.shape[1] != gray.shape[0]:
        raise ValueError("a sobreposição espera a imagem quadrada de 256 px")
    layer = gradcam_layer(mass, gray.shape[0], alpha_max, gamma).astype(np.float64)
    a = layer[..., 3:] / 255
    return np.clip((1 - a) * rgb + a * layer[..., :3], 0, 255).astype(np.uint8)


def contributions_frame(contribs: list[Contribution]) -> pd.DataFrame:
    return pd.DataFrame([{"variável": c.label, "valor": c.value, "efeito": c.direction,
                          "contribuição (log-odds)": round(c.logodds, 3),
                          "rótulo": f"{c.label}: {c.value}"} for c in contribs])


def contributions_chart(contribs: list[Contribution]):
    """Barras horizontais divergentes, da maior para a menor |contribuição|, com dica ao passar o
    mouse. Escala de log-odds da probabilidade mostrada."""
    import altair as alt

    df = contributions_frame(contribs)
    order = df["rótulo"].tolist()
    x = alt.X("contribuição (log-odds):Q", title="contribuição para o risco (log-odds)",
              axis=alt.Axis(grid=True, gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                            labelColor=INK2, titleColor=INK2))
    y = alt.Y("rótulo:N", sort=order, title=None,
              axis=alt.Axis(labelColor=INK, labelLimit=320, domain=False, ticks=False))
    color = alt.Color("efeito:N", scale=alt.Scale(domain=list(DIVERGING),
                                                 range=list(DIVERGING.values())),
                      legend=alt.Legend(title=None, orient="top", labelColor=INK2))
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=14).encode(
        x=x, y=y, color=color,
        tooltip=["variável", "valor", "efeito",
                 alt.Tooltip("contribuição (log-odds):Q", format="+.2f")])
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=AXIS).encode(x="z:Q")
    return (bars + zero).properties(height=28 * len(df) + 30).configure_view(strokeWidth=0)
