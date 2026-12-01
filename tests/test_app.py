"""Etapa 7.2: app Streamlit (páginas, formulário cardíaco ponta a ponta) e funções de exibição.

Os testes de ponta a ponta mais amplos (entradas inválidas na tela, raio-X, latência) são da 7.3.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcc_diag.inference import display as DP
from tcc_diag.inference.heart_service import HeartRiskService
from tcc_diag.paths import PROJECT_ROOT

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")
PAGES = ("pages/inicio.py", "pages/raio_x.py", "pages/risco_cardiaco.py", "pages/sobre.py")


def _app(page: str | None = None):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180).run()
    if page:
        at.switch_page(page).run()
    return at


# ------------------------------------------------------------------ exibição


def test_overlay_without_map_is_the_radiograph():
    img = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    out = DP.gradcam_overlay(img, None)
    assert out.shape == (256, 256, 3) and np.array_equal(out[..., 0], img)
    assert np.array_equal(out[..., 0], out[..., 2])  # cinza: nenhuma cor


def test_overlay_colors_only_where_there_is_evidence():
    img = np.full((256, 256), 200, np.uint8)
    mass = np.zeros((7, 7))
    mass[5, 1] = 1.0  # evidência embaixo, à esquerda
    out = DP.gradcam_overlay(img, mass).astype(int)
    blue_minus_red = out[..., 2] - out[..., 0]
    peak = np.unravel_index(np.argmax(blue_minus_red), blue_minus_red.shape)
    # centro da célula (5, 1) da grade 7 × 7 em 256 px: ((5 + 0,5) × 256/7, (1 + 0,5) × 256/7)
    assert abs(peak[0] - 201) <= 6 and abs(peak[1] - 55) <= 6
    assert blue_minus_red[peak] > 30
    assert blue_minus_red[20, 220] == 0  # nenhuma cor longe da evidência
    with pytest.raises(ValueError):
        DP.gradcam_overlay(np.zeros((256, 300), np.uint8), mass)


def test_contributions_chart_is_sorted_diverging_and_has_tooltips():
    r = HeartRiskService.load().predict(dict(
        age=63, sex=1, cp=1, trestbps=145, chol=233, fbs=1, restecg=2, thalach=150, exang=0,
        oldpeak=2.3, slope=3, ca=0, thal=6))
    spec = DP.contributions_chart(r.contributions).to_dict()
    layer = spec["layer"][0]
    enc = layer["encoding"]
    assert enc["y"]["sort"] == [f"{c.label}: {c.value}" for c in r.contributions]
    assert enc["color"]["scale"]["domain"] == ["aumenta", "diminui"]
    assert enc["color"]["scale"]["range"] == [DP.DIVERGING["aumenta"], DP.DIVERGING["diminui"]]
    assert {t["field"] for t in enc["tooltip"]} >= {"variável", "valor", "efeito"}
    assert layer["mark"]["cornerRadiusEnd"] == 4
    df = DP.contributions_frame(r.contributions)
    assert len(df) == 13 and set(df["efeito"]) <= {"aumenta", "diminui"}


# ------------------------------------------------------------------ app


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = _app(page)
    assert not at.exception, at.exception
    assert at.title and not at.error
    assert any("não diagnóstico" in c.value for c in at.caption)  # aviso em todas as páginas


def test_heart_form_end_to_end():
    at = _app("pages/risco_cardiaco.py")
    nums = {"Idade (anos)": 63, "PA sistólica em repouso (mmHg)": 145.0,
            "Colesterol sérico (mg/dL)": 233.0, "FC máxima atingida (bpm)": 150.0,
            "Depressão do ST (mm)": 2.3}
    for n in at.number_input:
        n.set_value(nums[n.label])
    sel = {"Sexo": 1, "Tipo de dor torácica": 1, "Glicemia de jejum > 120 mg/dL": 1,
           "ECG em repouso": 2, "Angina no esforço": 0, "Inclinação do ST no pico": 3,
           "Vasos principais na fluoroscopia (0–3)": 0, "Cintilografia com tálio": 6}
    for s in at.selectbox:
        s.set_value(sel[s.label])
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert at.metric[0].value == "38%"  # paciente 0 do Cleveland (predição de referência 0,382)
    assert any(s.value.startswith("Indeterminado") for s in at.subheader)
    top = [m.value for m in at.markdown if m.value.startswith(("▲", "▼"))]
    assert len(top) == 3 and "angina típica" in top[1]  # categorias pelo nome (D3.19)


def test_heart_form_blank_fields_show_required_message():
    at = _app("pages/risco_cardiaco.py")
    at.button[0].click().run()
    assert not at.exception
    msg = at.error[0].value
    assert msg.startswith("Revise os dados") and "idade: campo obrigatório" in msg
    assert "vasos" not in msg  # exames de imagem são opcionais


def test_xray_form_requires_file_and_age():
    at = _app("pages/raio_x.py")
    at.button[0].click().run()
    assert not at.exception and at.error[0].value == "Envie uma radiografia."
