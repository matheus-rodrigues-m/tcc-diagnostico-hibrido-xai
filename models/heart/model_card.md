# Model card — Risco de doença coronariana (regressão logística recalibrada)

> **Apoio à decisão, não diagnóstico.** Estimativa de probabilidade para profissionais de saúde,
> desenvolvida num TCC de Engenharia Mecatrônica (UFSJ). Não aprovada por agência reguladora.

## 1. Objetivo e escopo
- **Propósito:** estimar a probabilidade de doença coronariana angiográfica (estenose > 50% em
  ≥ 1 vaso; `num > 0`) em pacientes **já encaminhados para investigação**.
- **População-alvo:** adultos (29–77 anos) avaliados na Cleveland Clinic (1981–1984), prevalência
  de 45,9%. **Viés de espectro:** é uma população de alto risco pré-teste (Detrano et al. 1989).

## 2. Estrutura do modelo
- Regressão logística L2 (C = 0,183; Yeo-Johnson nas numéricas: sim),
  13 variáveis (22 colunas após o one-hot) e imputação por mediana/moda do treino.
- Recalibração logística com intercepto por sexo: logit p' = -0,441
  + 1,145·logit(p) + 0,584·sexo (masculino = 1).
- **Saída:** probabilidade calibrada e três faixas: **baixo risco** (p < 0,18),
  **indeterminado**, **alto risco** (p ≥ 0,54).
- **Explicabilidade:** o modelo é linear, então o SHAP é exato (Fase 3). Variáveis com maiores
  coeficientes: `ca`, `cp`, `thal`, `sex`, `exang`, `slope`, `thalach` (§3 do notebook 04c).

## 3. Dados
- UCI Heart Disease, `processed.cleveland.data` (303 pacientes; SHA-256 `a74b7efa387bc9d1…`).
- Código aberto e reprodutível: `scripts/train_heart_final.py` regenera o artefato; teste de paridade
  até 10⁻¹².
- **Readaptação local:** recomenda-se recalibrar no mínimo o intercepto com dados locais antes
  do uso em outra população (§5).

## 4. Avaliação (CV aninhada 10 × 3 / 5; etapas 2.1–2.4)
| métrica | valor |
|---|---|
| AUC | 0,913 (IC95% corrigido 0,874–0,951) |
| Brier (recalibrado) | 0,117 |
| Calibração: inclinação / CITL / CITL mulheres / CITL homens | 0,94 / 0,01 / 0,04 / -0,00 |
| Limiar 0,5: sensibilidade / especificidade / VPP / VPN | 0,805 / 0,880 / 0,857 / 0,849 |
| Limiar 0,5: MCC | 0,695 |
| Três faixas: % indeterminado / VPN baixo risco / VPP alto risco | 23% / 0,928 / 0,879 |

- **Comparação com modelos mais complexos:** RF, SVM, XGBoost, LightGBM e CatBoost **não** superaram
  esta regressão logística (P(superar por > 0,01 de AUC) ≤ 6%; etapa 2.3).
- **Validação prospectiva/clínica:** **não realizada.** Os resultados são de validação interna
  retrospectiva.

## 5. Limitações
- **Exames ausentes (`ca`, `thal`).** A imputação pela moda (`ca` = 0, `thal` normal) usa valores
  de paciente saudável e **subestima o risco**. No próprio Cleveland, sem `ca`, `thal` e `slope`, a
  AUC cai de 0,913 para 0,855, o risco médio previsto vai de 0,46 para
  0,27 e os doentes classificados como "baixo risco" sobem de
  5% para 23%.
  **A interface não deve imputar esses exames em silêncio.**
- **Outras populações.** O modelo foi aplicado sem ajuste aos outros centros do UCI, onde
  `ca`/`thal` quase sempre faltam.
  - Hungria (prevalência 0,36): AUC 0,893, risco médio previsto
    0,28.
  - VA (prevalência 0,75) e Suíça (0,94): AUC ~0,70–0,73.
  - **Não usar fora de populações semelhantes sem recalibração local.**
- **Subgrupo feminino pequeno** (97 mulheres, 25 doentes): estimativas por sexo imprecisas.
- **Dados de 1981–1984:** critérios diagnósticos e tratamentos mudaram desde então.

## 6. Integração clínica
- **Supervisão humana obrigatória:** a faixa "indeterminado" devolve explicitamente a decisão ao
  julgamento clínico.
- **Uso pretendido:** apoio à estratificação antes de exames invasivos, nunca para descartar
  investigação em paciente sintomático.

## 7. Equidade
- A calibração foi avaliada **por sexo**. A superestimação do risco feminino causada pela
  regularização (CITL −0,53) foi corrigida pela recalibração com intercepto por sexo (+0,04).
- Raça/etnia e nível socioeconômico não estão disponíveis: equidade não auditável nessas dimensões.

## 8. Aspectos regulatórios
- Protótipo acadêmico, sem registro na ANVISA. Uso em pacientes reais exigiria validação clínica
  e enquadramento como software como dispositivo médico (SaMD).

## 9. Manutenção e auditoria
- Artefato `heart_lr.joblib` (SHA-256 `0bc6722f6be05d15…`), versões das bibliotecas no
  `manifest.json`. Qualquer retreino deve repetir a CV aninhada, a recalibração e os limiares.
- Data de criação: 2026-11-28.
- **Correção (2026-12-01, etapa 6.2, D6.5):** o SHA-256 acima era o do artefato da 2.5
  (`b703b7ed…`). O artefato foi regravado na 2.5b com as mesmas predições (paridade 1e-12), e o
  manifesto foi atualizado, mas este card não. Agora um teste confere o hash do card contra o
  manifesto.

## 10. Retorno e notificação
- Sem canal de retorno clínico (protótipo acadêmico). Problemas e resultados inesperados: issues
  do repositório do projeto.
- Antes de qualquer uso local: medir a calibração numa amostra do próprio serviço e recalibrar no
  mínimo o intercepto (§3).
