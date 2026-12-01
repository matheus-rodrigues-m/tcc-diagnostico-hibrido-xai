"""Raio-X de tórax: arquivo + idade → módulo, resultado, Grad-CAM e avisos (etapas 7.1–7.2).

Hierarquia da informação (Abgrall et al. 2024, p. 4): resultado e probabilidade primeiro; alertas
(condições com erro demonstrado) em destaque; notas de qualidade da imagem e de calibração
visíveis, mas discretas (D7.8); números internos só no painel de detalhes.
"""

import streamlit as st
from common import disclaimer, service, show_alerts

from tcc_diag.inference import texts as TX
from tcc_diag.inference.display import gradcam_overlay
from tcc_diag.inference.errors import InferenceError

MODULE_NAME = {"pediatrico": "Módulo pediátrico", "adulto": "Módulo adulto"}

st.title("Raio-X de tórax")
disclaimer()
svc = service("xray")

with st.form("raio_x"):
    up = st.file_uploader("Radiografia de tórax (JPEG, PNG ou DICOM)",
                          type=["jpg", "jpeg", "png", "dcm", "dicom"])
    c1, c2 = st.columns(2)
    anos = c1.number_input("Idade (anos completos)", min_value=0, max_value=120, value=None,
                           step=1, help="Obrigatória: decide o módulo (menos de 18 anos → "
                                        "pediátrico; 18 ou mais → adulto).")
    meses = c2.number_input("Meses além dos anos (lactentes)", min_value=0, max_value=11,
                            value=0, step=1)
    sent = st.form_submit_button("Analisar", type="primary")

if sent:
    if up is None:
        st.error("Envie uma radiografia.")
        st.stop()
    if anos is None:
        st.error("Informe a idade: ela decide qual módulo analisa a imagem.")
        st.stop()
    try:
        with st.spinner("Analisando…"):
            r = svc.predict(up.getvalue(), anos + meses / 12)
    except InferenceError as e:
        st.error(str(e))
        st.stop()

    left, right = st.columns([3, 2], gap="large")
    with right:
        st.caption(f"{MODULE_NAME[r.module]} (escolhido pela idade)")
        st.subheader(r.output_text.capitalize())
        st.metric("Probabilidade calibrada", f"{r.probability:.0%}".replace(".", ","))
        st.markdown("**Concordância:** " + ("as 3 redes concordam" if r.agreement
                                            else "as 3 redes **discordam**"))
        show_alerts(r.warnings)
        for n in r.notes:
            st.info(n, icon="ℹ️")
    with left:
        a, b = st.columns(2)
        a.image(r.image_256, caption="Radiografia (como o modelo a recebe)",
                width="stretch")
        b.image(gradcam_overlay(r.image_256, r.gradcam.mass),
                caption="Mapa de evidência (Grad-CAM): mais azul e opaco = mais evidência",
                width="stretch")
        st.caption(f"**Como ler o mapa:** {r.gradcam.legend}")
        if r.gradcam.mass is None:
            st.caption(TX.GRADCAM_NULL)
    with st.expander("Detalhes técnicos"):
        st.write({"margem do conjunto": round(r.margin, 3),
                  "margem de cada rede": [round(m, 3) for m in r.seed_margins],
                  "mapas nulos": r.gradcam.null_seeds, "imagem": r.image_info})
        st.caption("Margem = diferença entre os logits de positivo e normal; limiar 0 "
                   "(probabilidade 0,5). A probabilidade usa a temperatura ajustada na "
                   "validação do módulo.")
