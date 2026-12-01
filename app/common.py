"""Recursos comuns às páginas: serviços carregados uma vez (`st.cache_resource`) e avisos."""

from __future__ import annotations

import streamlit as st

from tcc_diag.inference import texts as TX
from tcc_diag.inference.errors import ModelUnavailableError


@st.cache_resource(show_spinner="Carregando o modelo cardíaco…")
def _heart():
    from tcc_diag.inference.heart_service import HeartRiskService

    return HeartRiskService.from_index()


@st.cache_resource(show_spinner="Carregando os modelos de raio-X…")
def _xray():
    from tcc_diag.inference.xray_service import XRayService

    return XRayService.load("auto")  # GPU se houver; senão CPU


def service(kind: str):
    """Serviço pronto ou página interrompida com a explicação do problema."""
    try:
        return _heart() if kind == "heart" else _xray()
    except ModelUnavailableError as e:
        st.error(f"Modelo indisponível: {e}")
        st.info("Os pesos ficam fora do repositório. Veja o README para obtê-los ou "
                "regenerá-los.")
        st.stop()


def disclaimer() -> None:
    st.caption(f"⚕️ {TX.DISCLAIMER}")


def show_alerts(warnings: list[str]) -> None:
    for w in warnings:
        st.warning(w, icon="⚠️")
