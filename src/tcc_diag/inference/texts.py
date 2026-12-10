"""Textos fixos mostrados ao usuário (etapa 7.1): fonte única para os serviços, a interface e os
*model cards*.

Cada texto cita a decisão que o originou. Mantê-los num só lugar evita que a legenda do Grad-CAM,
por exemplo, diga uma coisa na tela e outra no card (o que aconteceu na 6.2: o card usava um texto
diferente do decidido na 5.5, D5.43).

Abgrall et al. (2024, p. 4) alertam que excesso de informação gera confiança indevida: os avisos
são curtos e só aparecem quando a condição ocorre.
"""

from __future__ import annotations

DISCLAIMER = ("Apoio à decisão, não diagnóstico. Ferramenta acadêmica (TCC, UFSJ), sem registro "
              "na ANVISA; a decisão clínica é do profissional que interpreta o exame.")

# ------------------------------------------------------------------ raio-X

GRADCAM_LEGEND = ("Onde a rede encontrou evidência; não confirma o diagnóstico nem o motivo, e "
                  "pode parecer plausível mesmo quando a rede erra.")  # D5.43, T31
GRADCAM_NULL = ("Nenhuma evidência localizada: nenhuma região aumentou a chance da classe "
                "positiva.")  # D5.43

XRAY_OUTPUT = {  # D5.68: no adulto, opacidade não é sinônimo de pneumonia
    "pediatrico": ("padrão compatível com pneumonia", "sem padrão de pneumonia detectado"),
    "adulto": ("opacidade compatível com pneumonia ou outra anormalidade",
               "sem opacidade detectada"),
}

# D7.29: fora do domínio de aplicabilidade o resultado é inconclusivo nos dois sentidos; a leitura
# da rede continua disponível como informação secundária, marcada como não validada.
XRAY_INCONCLUSIVE = "inconclusivo: radiografia diferente das usadas no treino"
# D7.30: regra pré-registrada da 7.8b para o detector reprovado (primeira rodada). Desde a D7.32 o
# detector dos blocos 3 e 4 foi aprovado e decide; esta saída só volta se o detector instalado for
# um reprovado (uso "descritivo").
XRAY_INCONCLUSIVE_NEGATIVE = "inconclusivo: um negativo deste módulo não descarta pneumonia"
# 7.12 (D7.38): recusas antes de qualquer leitura (o arquivo é legível, mas não é radiografia de
# tórax). Antes, o DICOM de outra modalidade ou região só recebia um alerta (7.3).
XRAY_REFUSAL = {
    "nao_radiografia": (
        "Não é possível analisar: a imagem não parece uma radiografia de tórax. A ferramenta só "
        "analisa radiografias de tórax; fotos, paisagens, objetos e outros exames são recusados."),
    "dicom_fora_do_escopo": (
        "Não é possível analisar: o cabeçalho DICOM indica {o_que}. A ferramenta só analisa "
        "radiografias de tórax."),
}

# 7.8c.2 (D7.34): perfil do hospital com veredito "não serve" → o modelo não roda
XRAY_SITE_BLOCKED = "módulo não usado neste hospital: reprovado na validação local"


def format_probability(p: float) -> str:
    """Probabilidade como aparece na tela (D7.21): inteiro em %, mas nunca "0%" nem "100%",
    porque o modelo não tem certeza: "< 1%" e "> 99%". Arredonda meio para cima, igual à
    interface web (`web/src/lib/format.ts`)."""
    if p < 0.01:
        return "< 1%"
    if p > 0.99:
        return "> 99%"
    return f"{int(p * 100 + 0.5)}%"


# D7.39: com o limiar do hospital, o desacordo continua julgado no limiar do módulo
XRAY_DISAGREEMENT_AT_SITE = (
    " Com o limiar do hospital, a discordância continua sendo julgada no limiar do módulo, onde "
    "esse erro foi medido.")

XRAY_WARNINGS = {
    "populacao_pediatrico": (  # D5.73, D5.83, D7.32
        "Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de "
        "1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% "
        "das pneumonias; por isso, radiografias diferentes das do treino saem como "
        "inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia."),
    "saida_adulto": (  # D5.68
        "O módulo adulto detecta opacidade pulmonar: um resultado positivo também ocorre em "
        "outras doenças (61% das radiografias com outras anormalidades ficam acima do limiar)."),
    "idade_fora_pediatrico": (  # D5.67
        "Idade de {idade} fora da faixa validada do módulo pediátrico (1 a 5 anos)."),
    "idade_dicom": "A idade informada ({idade}) difere da do cabeçalho DICOM ({dicom}).",
    "desacordo": (  # D5.27, T28
        "As 3 redes do conjunto discordam sobre o resultado. Na validação, o erro foi de 47% "
        "nesses casos, contra 9% quando concordam."),
    "proporcao": (  # D5.38, T29; faixa do próprio módulo (D7.2)
        "Proporção da imagem (largura/altura {valor}) fora da faixa das radiografias normais "
        "do treino ({lo}–{hi}). O modelo é sensível ao enquadramento: interprete com cautela."),
    "bordas": (  # D5.38, T30; D7.2
        "Faixas lisas nas bordas ({lados}) maiores que as das radiografias normais do treino. "
        "Bordas e molduras já mudaram as respostas destas redes: interprete com cautela."),
    # D7.8: no pediátrico, a direção conhecida do atalho entra no texto da nota de qualidade
    "direcao_a_favor": " Neste exame, o enquadramento empurra para o resultado obtido.",
    "direcao_contra": (" Neste exame, o enquadramento empurraria para o resultado oposto ao "
                       "obtido."),
    "fora_do_dominio": (  # 7.8b, D7.29 (Kuhn §20.5): só com detector aprovado (2ª rodada, D7.32)
        "Esta radiografia é diferente das usadas no treino do módulo: fica mais distante delas "
        "que {comparacao} de validação, que vêm do mesmo hospital do treino. Fora desse "
        "domínio o desempenho do módulo não é conhecido, por isso o resultado é inconclusivo."),
    "calibracao": (  # D5.26
        "A probabilidade está calibrada para a população de validação do módulo; em outro "
        "hospital pode não estar."),
    # 7.8c.2 (D7.34): perfil do hospital (validação local, 7.8c.1)
    "hospital_nao_usar": (
        "A validação local em {hospital} reprovou este módulo (AUC {auc}; no limiar local, "
        "sensibilidade {sens} e especificidade {esp}). O modelo não foi usado e nenhuma leitura "
        "é mostrada."),
    "sem_validacao_local": (
        "{hospital} não tem validação local do módulo {modulo}: foram usados o limiar e a "
        "probabilidade do treino do módulo."),
    "monitoramento": (
        "Nos últimos {janela} exames deste módulo em {hospital}, {positivos} saíram positivos; "
        "a validação local previa de {lo} a {hi}. Pode ser outro aparelho, outra população ou "
        "um defeito: refaça a validação local."),
    "limiar_local": (
        "Limiar e probabilidade ajustados para {hospital} pela validação local de {data} (AUC "
        "{auc}; sensibilidade {sens} e especificidade {esp} por validação cruzada; meta de "
        "sensibilidade {meta})."),
}

BORDER_NAMES = {"top": "em cima", "bottom": "embaixo", "left": "à esquerda",
                "right": "à direita"}

# ------------------------------------------------------------------ cardíaco

HEART_ZONES = {  # etapa 2.4, D2.19–D2.23 (três faixas da zona equívoca; Kuhn p. 254)
    "baixo risco": "Baixo risco",
    "indeterminado": "Indeterminado: a decisão volta ao julgamento clínico",
    "alto risco": "Alto risco",
}

HEART_WARNINGS = {
    "reduzido": (  # regra da 2.5b; D3.12
        "Fluoroscopia (vasos) e/ou cintilografia não informadas: usado o modelo reduzido, sem "
        "esses exames (AUC 0,877 × 0,913 do completo). Se os exames existirem, informe-os."),
    "baixo_risco": (  # D3.10
        "Baixo risco não exclui doença leve (1 vaso): os doentes classificados como baixo "
        "risco na validação tinham doença de 1 vaso e cintilografia normal."),
    "fora_do_treino": (  # transportabilidade (§2.13)
        "{nome} = {valor} fora da faixa vista no treino ({lo} a {hi}): a estimativa é uma "
        "extrapolação."),
    "contribuicoes": (  # D3.17; Carriero et al. 2025, p. 3
        "As contribuições descrevem como o modelo chegou ao valor nesta população encaminhada "
        "para investigação; não são causas e não dizem o que aconteceria se um valor mudasse."),
}

# Nível e título curto de cada alerta na interface web (7.8; manual de identidade visual §4.2):
# "alerta" (vermelho) = limite de validade ou erro demonstrado; "atencao" (âmbar) = desacordo,
# extrapolação, modelo reduzido, qualidade da imagem. O texto completo continua o de cima.
WARNING_META = {
    # 7.11: o título valia só para negativos e aparecia também sobre positivos e inconclusivos
    "populacao_pediatrico": ("alerta", "Validado só em um hospital"),
    "saida_adulto": ("alerta", "Opacidade não é só pneumonia"),
    "idade_fora_pediatrico": ("alerta", "Idade fora da faixa validada"),
    "fora_do_dominio": ("alerta", "Radiografia diferente das do treino"),
    "idade_dicom": ("atencao", "Idade diferente da do DICOM"),
    "desacordo": ("atencao", "As 3 redes discordam"),
    "proporcao": ("atencao", "Enquadramento incomum"),
    "bordas": ("atencao", "Bordas incomuns na imagem"),
    "reduzido": ("atencao", "Modelo reduzido"),
    "baixo_risco": ("alerta", "Baixo risco não exclui doença"),
    "fora_do_treino": ("atencao", "Valor fora da faixa do treino"),
    "hospital_nao_usar": ("alerta", "Módulo reprovado neste hospital"),
    "sem_validacao_local": ("atencao", "Sem validação local"),
    "monitoramento": ("alerta", "Taxa de positivos fora do esperado"),
}

HEART_NOTES = {  # vista detalhada (não aparecem por padrão)
    "idade": (  # D3.18, achado 2 da 3.5
        "Idade: sozinha ela aumenta o risco, mas no modelo ajustado o efeito fica perto de zero "
        "ou negativo, porque a FC máxima e o número de vasos já carregam essa informação. É "
        "uma descrição do modelo, não um efeito protetor da idade."),
    "dor_toracica": (  # achado 1 da 3.5 (viés de encaminhamento, T15)
        "Dor torácica: 'assintomática' aumenta o risco nesta população porque os pacientes sem "
        "dor foram encaminhados por outros achados (viés de encaminhamento)."),
}

# ------------------------------------------------------------------ formulário cardíaco (7.6)
# Rótulo, unidade e ajuda de cada campo; definições do `heart-disease.names` (UCI) e, para a dor
# torácica, a classificação clássica de Diamond & Forrester (1979), citada por Detrano et al.
# (1989, p. 304). Fonte única para a interface web (API `/api/cardiaco/campos`).
HEART_FIELDS = {
    "age": ("Idade", "anos", "Idade em anos completos."),
    "sex": ("Sexo", "", "Sexo biológico registrado."),
    "cp": ("Tipo de dor torácica", "",
           "Angina típica: desconforto retroesternal, desencadeado por esforço ou emoção e "
           "aliviado por repouso ou nitrato (3 critérios). Atípica: 2 critérios. Dor não "
           "anginosa: 1 ou nenhum. Assintomática: sem dor torácica."),
    "trestbps": ("Pressão arterial sistólica em repouso", "mmHg",
                 "Pressão sistólica em repouso, medida na admissão."),
    "chol": ("Colesterol total", "mg/dL", "Colesterol sérico total."),
    "fbs": ("Glicemia de jejum acima de 120 mg/dL", "", "Glicemia de jejum > 120 mg/dL."),
    "restecg": ("ECG em repouso", "",
                "Normal; alteração de ST-T (inversão de onda T ou desnível do ST > 0,05 mV); ou "
                "hipertrofia ventricular esquerda provável ou definida (critérios de Estes)."),
    "thalach": ("Frequência cardíaca máxima", "bpm",
                "Maior frequência cardíaca atingida no teste ergométrico."),
    "exang": ("Angina no esforço", "", "Angina provocada pelo exercício no teste ergométrico."),
    "oldpeak": ("Depressão do segmento ST", "mm",
                "Depressão do ST induzida pelo exercício, em relação ao repouso (teste "
                "ergométrico)."),
    "slope": ("Inclinação do ST no pico do esforço", "",
              "Inclinação do segmento ST no pico do exercício: ascendente, plana ou descendente."),
    "ca": ("Vasos principais na fluoroscopia", "vasos",
           "Número de vasos principais (0 a 3) contrastados na fluoroscopia. Opcional: sem ele, "
           "usa-se o modelo reduzido."),
    "thal": ("Cintilografia com tálio", "",
             "Resultado da cintilografia de perfusão: normal, defeito fixo ou defeito "
             "reversível. Opcional: sem ela, usa-se o modelo reduzido."),
}
HEART_GROUPS = [  # ordem e agrupamento do formulário (7.5, §10)
    ("Paciente", ["age", "sex", "cp"]),
    ("Em repouso", ["trestbps", "chol", "fbs", "restecg"]),
    ("Teste ergométrico", ["thalach", "exang", "oldpeak", "slope"]),
    ("Exames de imagem (opcionais)", ["ca", "thal"]),
]
