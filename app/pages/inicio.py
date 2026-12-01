"""Início: uso pretendido, módulos, limites e privacidade (Abgrall et al. 2024, Tab. 1)."""

import streamlit as st
from common import disclaimer

st.title("Ferramenta de apoio ao diagnóstico")
st.markdown("Protótipo acadêmico do TCC de Engenharia Mecatrônica (UFSJ) com dois módulos "
            "independentes. **Não há fusão entre eles:** não existe conjunto de dados público com "
            "radiografia e dados clínicos do mesmo paciente.")
disclaimer()

c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.subheader("🫁 Raio-X de tórax")
    st.markdown(
        "- **Menores de 18 anos → módulo pediátrico:** padrão compatível com pneumonia. "
        "Validado só em crianças de 1 a 5 anos de um hospital chinês; **reprovado num teste "
        "externo** (Vietnã).\n"
        "- **18 anos ou mais → módulo adulto:** opacidade pulmonar, que também aparece em outras "
        "doenças.\n"
        "- Saída: probabilidade calibrada, concordância das 3 redes, mapa de evidência (Grad-CAM) "
        "e avisos sobre a imagem.")
    st.page_link("pages/raio_x.py", label="Analisar uma radiografia", icon="➡️")
with c2, st.container(border=True):
    st.subheader("❤️ Risco cardíaco")
    st.markdown(
        "- Probabilidade de doença coronariana (estenose > 50%) em pacientes **já encaminhados "
        "para investigação**, com 13 dados clínicos e de exames.\n"
        "- Três faixas: baixo risco, indeterminado e alto risco.\n"
        "- Explicação: as 3 variáveis que mais pesaram, com valor e sentido.\n"
        "- Sem fluoroscopia ou cintilografia, usa um modelo reduzido e avisa.")
    st.page_link("pages/risco_cardiaco.py", label="Estimar o risco", icon="➡️")

st.subheader("Antes de usar")
st.markdown(
    "- **Supervisão humana:** os resultados sinalizam exames para revisão; a decisão é do "
    "profissional.\n"
    "- **População:** cada módulo só foi validado na população dos próprios dados (detalhes em "
    "*Sobre os modelos*). Em outro serviço, meça o desempenho numa amostra local antes de "
    "confiar nos limiares.\n"
    "- **Privacidade:** a imagem e os dados são processados em memória e não são gravados.\n"
    "- **Avisos:** aparecem só quando a condição ocorre; leia-os junto com o resultado.")
st.page_link("pages/sobre.py", label="Fichas dos modelos, desempenho e limitações", icon="📄")
