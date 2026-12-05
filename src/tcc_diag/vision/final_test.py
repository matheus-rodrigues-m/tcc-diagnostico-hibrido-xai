"""Fase 5C.1c: pré-registro do teste final da Fase 5C (leitura na 5C.3).

**Decisões que este documento torna operacionais:**
- D5C.5 (combinação escolhida pelo discente): (1) teste principal de hospital novo = receita
  vencedora treinada **só no Kermany**, lida uma vez no teste do VinDr; (2) modelo final
  (Kermany + VinDr) no mesmo teste, como adaptação local; (3) crianças do RSNA só descritivas
  (o RSNA está no pré-treino da TorchXRayVision); (4) BRAX como confirmação, se o acesso sair;
- gate da 5C.2e ("Aprovado, pode seguir com a 5C.1c e a recomendação"): a margem tem escala
  diferente em cada hospital (D5C.10), então a **métrica principal é a AUC**, que não depende do
  limiar; os pontos de operação são secundários e ficam todos fixados aqui.

**Régua de classificação:** a mesma da 5.9d e da 5.9e (aprovado = AUC ≥ 0,90, sensibilidade ≥
0,85 e especificidade ≥ 0,70 no limiar principal; parcial = AUC ≥ 0,80; reprovado = AUC < 0,80),
para que os resultados da 5C se comparem com os da EfficientNet sem régua nova.

**Regra de substituição na ferramenta** (executada na 5C.4): a da 5.9e (D5.80: aprovado no VinDr
e AUC ≥ 0,95 na metade B do Kermany), mais duas condições que a 5.9e e a 5C.2e mostraram ser
necessárias: a receita nova precisa generalizar melhor que a atual (H1), e o limiar único precisa
servir também no Kermany (especificidade, D5C.10).
"""

from __future__ import annotations

from tcc_diag.paths import METRICS_DIR

CRITERIA_FILE = METRICS_DIR / "5c1c_criterios_teste_final.json"
N_BOOT = 2000
BOOT_SEED = 0
AUC_APPROVED, AUC_PARTIAL = 0.90, 0.80
SENS_MIN, SPEC_MIN = 0.85, 0.70
KERMANY_B_MIN_AUC = 0.95
VALIDATION_PREDICTION_KV = 0.758654  # Lj K→V na validação do VinDr (5C.2d), para comparar
MIN_POSITIVES_CONFIRMATORY = 30      # BRAX: abaixo disso, só descritivo


def verdict(auc: float, sens: float, spec: float) -> str:
    """Régua da 5.9d/5.9e no limiar principal."""
    if auc >= AUC_APPROVED and sens >= SENS_MIN and spec >= SPEC_MIN:
        return "aprovado"
    return "parcial" if auc >= AUC_PARTIAL else "reprovado"


def substitution(*, h1: bool, kermany_b_auc: float, vindr_verdict: str,
                 kermany_b_sens: float, kermany_b_spec: float) -> dict:
    """Decisão sobre trocar o módulo pediátrico da ferramenta pelo modelo final (5C.4).

    S1 a receita nova generaliza melhor (H1 confirmada); S2 AUC ≥ 0,95 na metade B; S3 aprovado
    no teste do VinDr; S4 no mesmo limiar, sensibilidade ≥ 0,85 e especificidade ≥ 0,70 na
    metade B. Todas → substitui. S1–S3 sem S4 → o limiar único não serve aos dois hospitais: não
    substitui, e o limiar por população vai ao discente (exigiria novo pré-registro). Senão, nada
    muda."""
    s = {"S1_generaliza_melhor": bool(h1),
         "S2_kermany_b_auc": bool(kermany_b_auc >= KERMANY_B_MIN_AUC),
         "S3_aprovado_no_vindr": vindr_verdict == "aprovado",
         "S4_limiar_serve_no_kermany": bool(kermany_b_sens >= SENS_MIN
                                            and kermany_b_spec >= SPEC_MIN)}
    if all(s.values()):
        decision = "substitui"
    elif s["S1_generaliza_melhor"] and s["S2_kermany_b_auc"] and s["S3_aprovado_no_vindr"]:
        decision = "não substitui; limiar por população vai ao discente"
    else:
        decision = "não substitui"
    return s | {"decisao": decision}


def criteria(*, kermany_threshold: float, artifacts: dict[str, str],
             comparators: dict[str, str]) -> dict:
    """Documento a congelar. `kermany_threshold`: limiar de 90% de sensibilidade do
    `lj_kermany` na validação do Kermany; `artifacts` e `comparators`: SHA-256."""
    regua = (f"aprovado = AUC ≥ {AUC_APPROVED:.2f}, sensibilidade ≥ {SENS_MIN:.2f} e "
             f"especificidade ≥ {SPEC_MIN:.2f} no limiar principal; parcial = AUC ≥ "
             f"{AUC_PARTIAL:.2f}; reprovado = AUC < {AUC_PARTIAL:.2f} (régua da 5.9d e da 5.9e)")
    return {
        "etapa": "5C.1c",
        "base": "D5C.5 (decidida em 2026-12-05) e gate da 5C.2e ('Aprovado, pode seguir com a "
                "5C.1c e a recomendação'): AUC como métrica principal; pontos de operação "
                "secundários fixados antes de qualquer leitura (D5C.10)",
        "modelos": {
            "lj_kermany": f"sonda Lj treinada só no Kermany (sentido K→V), SHA-256 "
                          f"{artifacts['lj_kermany']}",
            "lj_kermany_vindr": f"modelo final Lj (Kermany + VinDr), limiar −3,1094 congelado na "
                                f"5C.2e, SHA-256 {artifacts['lj_kermany_vindr']}",
            "recorte": "PSPNet com as regras congeladas da 5C.2c (caixa justa, margem de 10%); "
                       "imagem reprovada no controle de plausibilidade entra inteira",
        },
        "comparadores": {
            "coorte_54c": "módulo pediátrico atual da ferramenta (EfficientNet-B0, 3 sementes; "
                          "margem = média das sementes), predições gravadas na 5.9d (VinDr, "
                          "janela por percentis) e na 5.9b (metade B); nada é recalculado",
            "kermany_vindr": "EfficientNet adaptada da 5.9e (média das 3 sementes), predições "
                             "gravadas no teste do VinDr",
            "sha256_dos_arquivos": comparators,
            "conferencia": "antes de comparar, as AUCs publicadas precisam sair dos arquivos "
                           "(coorte_54c 0,698 no VinDr e 0,988 na metade B; kermany_vindr 0,846 "
                           "sem duplicatas e 0,855 com todas)",
        },
        "leitura_1_principal_hospital_novo": {
            "modelo": "lj_kermany",
            "dados": "teste do VinDr-PCXR, população da tarefa da 5.9d: 1.073 imagens (170 "
                     "pneumonias = Pneumonia ∪ Broncopneumonia ∪ Pleuropneumonia; 903 'No "
                     "finding' com idade < 18 ou ausente); todas as imagens (o modelo não viu o "
                     "VinDr, então as duplicatas com o treino do VinDr não importam)",
            "metrica_principal": f"AUC com IC 95% por bootstrap estratificado de imagens "
                                 f"({N_BOOT}, semente {BOOT_SEED}; sem ID de paciente)",
            "hipotese_H1": "AUC(lj_kermany) > AUC(coorte_54c) nas mesmas 1.073 imagens; "
                           "confirmada se a diferença for positiva com DeLong pareado p < 0,05 "
                           "(uma comparação principal, sem correção); IC da diferença por "
                           "bootstrap pareado relatado junto",
            "previsao_pela_validacao": f"{VALIDATION_PREDICTION_KV} (Lj K→V na validação do "
                                       "VinDr); relatar se cai no IC do teste",
            "limiar_principal": {"valor": kermany_threshold,
                                 "regra": "maior margem com sensibilidade ≥ 0,90 na validação "
                                          "do Kermany (o único hospital que esse modelo "
                                          "conhece)"},
            "pontos_secundarios": ["margem 0 (p = 0,5)",
                                   "oráculo: limiar com sensibilidade 0,90 no próprio teste, "
                                   "só como diagnóstico (nunca como resultado)"],
            "classificacao": regua,
        },
        "leitura_2_adaptacao_local": {
            "modelo": "lj_kermany_vindr",
            "dados": "o mesmo teste do VinDr; principal = sem as 101 imagens com par pHash ≤ 4 "
                     "no treino oficial do VinDr (972 imagens, 168 pneumonias; regra D5.78); "
                     "todas as 1.073 como secundária",
            "metrica_principal": "AUC com IC 95% (bootstrap de imagens, igual à leitura 1)",
            "comparacoes": "pareadas com kermany_vindr (5.9e) e com coorte_54c, DeLong com "
                           "correção de Holm (2 comparações); descritivas, não decidem",
            "limiar_principal": "−3,1094 (5C.2e); secundários: margem 0 e o limiar do Kermany",
            "classificacao": regua,
        },
        "leitura_3_kermany_metade_b": {
            "modelos": "lj_kermany_vindr (principal) e lj_kermany",
            "dados": "metade B do teste oficial do Kermany (312 imagens; já lida na 5.9b e na "
                     "5.9e por outros modelos)",
            "metricas": f"AUC com IC 95% por bootstrap de pacientes ({N_BOOT}, semente "
                        f"{BOOT_SEED}); comparação pareada com coorte_54c (DeLong); "
                        "sensibilidade e especificidade no limiar −3,1094 e no limiar do Kermany",
        },
        "leitura_4_criancas_rsna": {
            "papel": "só descritivo: o RSNA está no pré-treino da TorchXRayVision (pode incluir "
                     "estas mesmas imagens e o rótulo de pneumonia); nunca entra em decisão",
            "dados": "pacientes com idade < 18 no inventário do RSNA (1.276): positivo = 'Lung "
                     "Opacity' (385), negativo = 'Normal' (462); 'No Lung Opacity / Not Normal' "
                     "(429) relatado à parte",
            "metricas": "AUC dos dois modelos Lj, com IC; AP e PA separados",
        },
        "leitura_5_brax": {
            "condicao": "só se o acesso sair antes da 5C.4 (5C.1b)",
            "dados": "radiografias frontais (AP ou PA) de faixas etárias inteiramente abaixo de "
                     "18 anos (a faixa que cruza os 18 fica de fora); positivo = Pneumonia 1; "
                     "negativo = No Finding 1 com Pneumonia ≠ 1; Pneumonia −1 excluída",
            "protocolo": "leituras 1 e 2 repetidas, mesmos modelos e limiares; IC por bootstrap "
                         f"de pacientes; confirmatória se tiver ≥ {MIN_POSITIVES_CONFIRMATORY} "
                         "pneumonias, senão só descritiva",
        },
        "descritivo": [
            "plausibilidade da segmentação em cada conjunto e por classe (sem rótulo na "
            "segmentação); AUC só nas plausíveis",
            "faixas de idade do VinDr (< 1 ano, 1–5, 6–17, sem idade), como na 5.9d",
            "outros grupos do VinDr (bronquiolite, bronquite, outras doenças) acima do limiar",
            "Grad-CAM dos dois modelos Lj nas 162 pneumonias do VinDr com caixa, mapeado de "
            "volta para a imagem inteira: pointing game, energia na caixa, pico no terço "
            "inferior (abdome), contra 0,000 (5.9d) e 0,420 (5.9e)",
            "calibração (Brier e ECE)",
        ],
        "substituicao_na_ferramenta": {
            "candidato": "lj_kermany_vindr no limiar −3,1094",
            "S1": "H1 confirmada (a receita nova generaliza melhor que a atual)",
            "S2": f"AUC ≥ {KERMANY_B_MIN_AUC} na metade B (regra D5.80)",
            "S3": "aprovado no teste do VinDr (análise principal, régua acima; regra D5.80)",
            "S4": f"no mesmo limiar, sensibilidade ≥ {SENS_MIN} e especificidade ≥ {SPEC_MIN} "
                  "na metade B (um limiar único precisa servir aos dois hospitais; D5C.10)",
            "decisao": "S1–S4 → substitui (na 5C.4: artefato, model card, detector de domínio "
                       "refeito para a nova rede, Grad-CAM e latência dentro das metas da 7.3); "
                       "S1–S3 sem S4 → não substitui, e o limiar por população vai ao discente "
                       "(exigiria novo pré-registro); qualquer outro caso → nada muda",
        },
        "ordem": "segmentação dos conjuntos de teste (sem rótulos) → traços → margens dos dois "
                 "modelos gravadas com SHA-256 → só então os rótulos entram; uma leitura, sem "
                 "repetição; predições por imagem do VinDr e do RSNA fora do git",
        "ressalvas": [
            "o teste do VinDr já foi lido na 5.9d e na 5.9e por outros modelos; nenhuma escolha "
            "da 5C olhou esse teste",
            "a metade B do Kermany também já foi lida por outros modelos",
            "o RSNA está no pré-treino da TorchXRayVision",
            "rótulo do VinDr de um radiologista por imagem",
        ],
    }
