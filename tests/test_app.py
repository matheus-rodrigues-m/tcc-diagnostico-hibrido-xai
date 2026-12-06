"""Etapa 7.2: app Streamlit (páginas, formulário cardíaco ponta a ponta) e funções de exibição.

Os testes de ponta a ponta mais amplos (entradas inválidas na tela, raio-X, latência) são da 7.3.
"""

from __future__ import annotations

from pathlib import Path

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


# ------------------------------------------------------------------ 7.3: ponta a ponta na tela


def _weights():
    from test_inference_xray import _weights_present

    if not _weights_present():
        pytest.skip("pesos fora do git")


def _upload(at, name: str, data: bytes, mime: str, age=3):
    at.file_uploader[0].set_value((name, data, mime))
    at.number_input[0].set_value(age)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def test_xray_upload_end_to_end():
    _weights()
    import pandas as pd

    from tcc_diag.paths import KERMANY_RAW_DIR
    from tcc_diag.vision import artifact as AR

    g = pd.read_csv(AR.module_dir("pediatrico") / AR.GOLDEN)
    pos = g[g["alerta"] == 1].iloc[0]
    if not (KERMANY_RAW_DIR / pos["key"]).is_file():
        pytest.skip("Kermany bruto ausente")
    at = _upload(_app("pages/raio_x.py"), "rx.jpeg", (KERMANY_RAW_DIR / pos["key"]).read_bytes(),
                 "image/jpeg")
    assert not at.error
    assert at.subheader[0].value == "Padrão compatível com pneumonia"
    assert at.metric[0].value == f"{pos['proba']:.0%}"
    assert len(at.get("image")) == 2  # radiografia e mapa
    alerts = [w.value for w in at.warning]
    assert alerts[0].startswith("Módulo pediátrico validado só na população do Kermany")
    assert any("calibrada para a população de validação" in i.value for i in at.info)


@pytest.mark.parametrize("data,expected", [
    (b"%PDF-1.4 xxxxxxxxxxxxxxxxxxxx", "Arquivo não reconhecido como imagem"),
    (b"", "O arquivo está vazio"),
])
def test_xray_invalid_file_shows_friendly_error(data, expected):
    _weights()
    at = _upload(_app("pages/raio_x.py"), "x.png", data, "image/png")
    assert at.error[0].value.startswith(expected)
    assert not at.metric  # nenhum resultado parcial


@pytest.mark.parametrize("nome,motivo", [
    ("R17_tomografia_sintetica.dcm", "modalidade CT"),
    ("R23_veiculo_sintetico.png", "não parece uma radiografia de tórax")])
def test_xray_not_a_chest_radiograph_is_refused_on_screen(nome, motivo):
    """7.12 (D7.38): antes, o DICOM fora do escopo só gerava alerta; agora a análise é recusada."""
    _weights()
    f = Path(__file__).resolve().parents[1] / "casos_teste" / "raio_x" / nome
    at = _upload(_app("pages/raio_x.py"), nome, f.read_bytes(), "application/octet-stream", age=5)
    assert motivo in at.error[0].value
    assert not at.metric  # nenhum resultado parcial


def test_xray_requires_age():
    _weights()
    at = _app("pages/raio_x.py")
    at.file_uploader[0].set_value(("x.png", b"123", "image/png"))
    at.button[0].click().run()
    assert at.error[0].value.startswith("Informe a idade")


@pytest.mark.parametrize("page,loader", [("pages/raio_x.py", "XRayService"),
                                          ("pages/risco_cardiaco.py", "HeartRiskService")])
def test_missing_model_stops_page_with_explanation(page, loader, monkeypatch):
    import streamlit as st

    from tcc_diag.inference import heart_service, xray_service
    from tcc_diag.inference.errors import ModelUnavailableError

    def fail(*a, **k):
        raise ModelUnavailableError("pesos ausentes (teste)")

    mod = xray_service if loader == "XRayService" else heart_service
    method = "load" if loader == "XRayService" else "from_index"
    monkeypatch.setattr(getattr(mod, loader), method, classmethod(fail))
    st.cache_resource.clear()
    try:
        at = _app(page)
        assert not at.exception
        assert at.error[0].value.startswith("Modelo indisponível")
        assert "README" in at.info[0].value
        assert not at.button  # o formulário nem aparece
    finally:
        st.cache_resource.clear()


def test_heart_widgets_enforce_hard_ranges():
    from tcc_diag.inference.schemas import HARD_RANGES

    at = _app("pages/risco_cardiaco.py")
    labels = {"Idade (anos)": "age", "PA sistólica em repouso (mmHg)": "trestbps",
              "Colesterol sérico (mg/dL)": "chol", "FC máxima atingida (bpm)": "thalach",
              "Depressão do ST (mm)": "oldpeak"}
    for n in at.number_input:
        lo, hi = HARD_RANGES[labels[n.label]]
        assert (n.min, n.max) == (lo, hi), n.label


def test_heart_reduced_model_on_screen():
    at = _app("pages/risco_cardiaco.py")
    nums = {"Idade (anos)": 57, "PA sistólica em repouso (mmHg)": 130.0,
            "Colesterol sérico (mg/dL)": 236.0, "FC máxima atingida (bpm)": 174.0,
            "Depressão do ST (mm)": 0.0}
    for n in at.number_input:
        n.set_value(nums[n.label])
    sel = {"Sexo": 0, "Tipo de dor torácica": 2, "Glicemia de jejum > 120 mg/dL": 0,
           "ECG em repouso": 2, "Angina no esforço": 0, "Inclinação do ST no pico": 2}
    for s in at.selectbox:
        if s.label in sel:
            s.set_value(sel[s.label])
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any(w.value.startswith("Fluoroscopia (vasos) e/ou cintilografia não informadas")
               for w in at.warning)
    assert "Modelo reduzido" in at.caption[-1].value or any(
        "Modelo reduzido" in c.value for c in at.caption)
