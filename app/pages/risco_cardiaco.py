"""Risco cardíaco: formulário → probabilidade, faixa, 3 maiores contribuições e avisos.

Regras de interface já decididas: categorias pelo nome, nunca pelo código (D3.19); explicação =
3 maiores contribuições sem eleger "o" fator principal (D3.8); só SHAP na tela do paciente
(D3.14); sem simulação "e se" (D3.17).
"""

import streamlit as st
from common import disclaimer, service, show_alerts

from tcc_diag.inference.display import contributions_chart, contributions_frame
from tcc_diag.inference.errors import InferenceError
from tcc_diag.inference.schemas import HARD_RANGES
from tcc_diag.tabular.explain import CODES

NOT_INFORMED = "não informado"

st.title("Risco de doença coronariana")
disclaimer()
st.caption("Para pacientes já encaminhados para investigação (população do Cleveland, "
           "1981–1984). Ver limitações em *Sobre os modelos*.")
svc = service("heart")


def choice(col, label, field, optional=False, help=None):
    """Seleção pelo nome da categoria (D3.19); opcionais começam em 'não informado'."""
    names = CODES.get(field, {v: f"{v} vaso(s)" for v in (0, 1, 2, 3)})  # `ca` é contagem

    def fmt(v):
        return NOT_INFORMED if v is None else names[v]

    opts = ([None] if optional else []) + list(names)
    return col.selectbox(label, opts, index=0 if optional else None, format_func=fmt,
                         placeholder="selecione", help=help)


def number(col, label, field, step=1.0, help=None):
    lo, hi = HARD_RANGES[field]
    return col.number_input(label, min_value=float(lo), max_value=float(hi), value=None,
                            step=step, help=help)


with st.form("cardiaco"):
    st.markdown("**Paciente**")
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Idade (anos)", min_value=HARD_RANGES["age"][0],
                          max_value=HARD_RANGES["age"][1], value=None, step=1)
    sex = choice(c2, "Sexo", "sex")
    cp = choice(c3, "Tipo de dor torácica", "cp")
    st.markdown("**Repouso**")
    c1, c2, c3, c4 = st.columns(4)
    trestbps = number(c1, "PA sistólica em repouso (mmHg)", "trestbps")
    chol = number(c2, "Colesterol sérico (mg/dL)", "chol")
    fbs = choice(c3, "Glicemia de jejum > 120 mg/dL", "fbs")
    restecg = choice(c4, "ECG em repouso", "restecg")
    st.markdown("**Teste ergométrico**")
    c1, c2, c3, c4 = st.columns(4)
    thalach = number(c1, "FC máxima atingida (bpm)", "thalach")
    exang = choice(c2, "Angina no esforço", "exang")
    oldpeak = number(c3, "Depressão do ST (mm)", "oldpeak", step=0.1)
    slope = choice(c4, "Inclinação do ST no pico", "slope")
    st.markdown("**Exames de imagem** (opcionais; sem eles, o modelo reduzido é usado)")
    c1, c2 = st.columns(2)
    ca = choice(c1, "Vasos principais na fluoroscopia (0–3)", "ca", optional=True)
    thal = choice(c2, "Cintilografia com tálio", "thal", optional=True)
    sent = st.form_submit_button("Estimar o risco", type="primary")

if sent:
    data = dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak, slope=slope,
                ca=ca, thal=thal)
    try:
        r = svc.predict(data)
    except InferenceError as e:
        st.error(f"Revise os dados: {e}")
        st.stop()

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.metric("Probabilidade de doença coronariana", f"{r.probability:.0%}")
        st.subheader(r.zone_text)
        st.caption(f"Faixas: baixo risco abaixo de {r.t_low:.0%}; alto risco a partir de "
                   f"{r.t_high:.0%}. Modelo {r.model}.")
        show_alerts(r.warnings)
    with right:
        st.markdown("**O que mais pesou neste paciente**")
        for c in r.top3:
            arrow = "▲" if c.direction == "aumenta" else "▼"
            st.markdown(f"{arrow} **{c.label}**: {c.value} — *{c.direction} o risco*")
        st.caption(r.explanation_caption)
    with st.expander("Ver todas as contribuições"):
        st.altair_chart(contributions_chart(r.contributions), width="stretch",
                        theme=None)
        st.dataframe(contributions_frame(r.contributions).drop(columns="rótulo"),
                     hide_index=True, width="stretch")
        for note in r.notes.values():
            st.caption(note)
