"""Sobre os modelos: fichas (model cards), validação cruzada das explicações e auditorias.

- As fichas são os arquivos `model_card.md` versionados, gerados dos manifestos (6.2, D6.5).
- O LIME aparece aqui, como validação cruzada do SHAP, e não na tela do paciente (D3.14, D3.15).
- A oclusão e as intervenções do Grad-CAM ficam aqui (D5.43).
Os números são lidos dos resumos versionados em `reports/metrics`, sem cópia.
"""

import json

import streamlit as st
from common import disclaimer

from tcc_diag.paths import FIGURES_DIR, HEART_MODELS_DIR, METRICS_DIR, XRAY_MODELS_DIR

st.title("Sobre os modelos")
disclaimer()

CARDS = {
    "Raio-X pediátrico": XRAY_MODELS_DIR / "pediatrico" / "model_card.md",
    "Raio-X adulto": XRAY_MODELS_DIR / "adulto" / "model_card.md",
    "Cardíaco (completo)": HEART_MODELS_DIR / "model_card.md",
    "Cardíaco (reduzido)": HEART_MODELS_DIR / "model_card_reduzido.md",
}

tabs = st.tabs([*CARDS, "Explicações"])
for tab, path in zip(tabs, CARDS.values(), strict=False):
    with tab:
        st.markdown(path.read_text(encoding="utf-8"))

with tabs[-1]:
    st.subheader("Cardíaco: o SHAP conferido pelo LIME")
    lime = json.loads((METRICS_DIR / "06_lime_resumo.json").read_text(encoding="utf-8"))
    agree = lime["concordancia_shap"]["1"]
    st.markdown(
        "A explicação da tela é o SHAP exato da regressão logística. O LIME, um método "
        "independente, foi aplicado aos 303 pacientes como validação cruzada:\n"
        f"- ordem global das variáveis: Spearman {lime['global']['spearman']:.2f} entre os "
        "dois métodos;\n"
        f"- sinal das 3 maiores contribuições: igual em {agree['10x_sign_agree_top3']:.0%} "
        "dos pacientes;\n"
        f"- variável principal: igual em só {agree['10x_same_top1']:.0%}. O LIME padrão "
        f"aponta 'vasos' como principal em {lime['top1']['lime']['ca']:.0%} dos pacientes, "
        "porque a vizinhança que ele amostra é quase global.\n\n"
        "Por isso a tela mostra as 3 maiores contribuições, sem eleger um fator principal.")
    st.image(str(FIGURES_DIR / "06_lime_shap_concordancia.png"), width="stretch")

    st.subheader("Raio-X: o que o Grad-CAM mostra e o que não mostra")
    st.markdown(
        "- O mapa **muda quando os pesos da rede são trocados por aleatórios** (teste de "
        "sanidade aprovado): ele depende do que a rede aprendeu.\n"
        "- **Mas pode parecer plausível mesmo quando a decisão veio do enquadramento:** com "
        "faixas cinza fora dos pulmões, a especificidade da rede de referência caiu de 0,99 "
        "para 0,25, e o mapa continuou apontando para os pulmões.\n"
        "- **Segundo método (oclusão por borramento):** concorda só moderadamente com o "
        "Grad-CAM (Spearman ≈ 0,3). Os dois põem a evidência nos pulmões, e nenhum revela o "
        "atalho do enquadramento, porque medem efeitos locais e o atalho é global.\n"
        "- **Redes diferentes dão mapas diferentes** para a mesma imagem (concordância "
        "0,45–0,48): o mapa explica o modelo, não a doença.")
    for fig, cap in (("12_sanidade_cascata.png", "Teste de sanidade: randomização em cascata"),
                     ("12_intervencoes.png", "Intervenções no enquadramento"),
                     ("12_gradcam_oclusao.png", "Grad-CAM × oclusão")):
        if (FIGURES_DIR / fig).is_file():
            st.image(str(FIGURES_DIR / fig), caption=cap, width="stretch")
