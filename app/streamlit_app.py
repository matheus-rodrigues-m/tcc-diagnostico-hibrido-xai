"""Ferramenta de apoio ao diagnóstico (TCC, UFSJ) — ponto de entrada do Streamlit (etapa 7.2).

Uso:
    streamlit run app/streamlit_app.py

A interface só exibe: validação, modelos, explicações e avisos vêm da camada de serviço
(`tcc_diag.inference`, etapa 7.1), testada sem a tela.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Apoio ao diagnóstico — TCC UFSJ", page_icon="🩺",
                   layout="wide")

PAGES = [
    st.Page("pages/inicio.py", title="Início", icon="🏠", default=True),
    st.Page("pages/raio_x.py", title="Raio-X de tórax", icon="🫁"),
    st.Page("pages/risco_cardiaco.py", title="Risco cardíaco", icon="❤️"),
    st.Page("pages/sobre.py", title="Sobre os modelos", icon="📄"),
]

st.navigation(PAGES).run()
