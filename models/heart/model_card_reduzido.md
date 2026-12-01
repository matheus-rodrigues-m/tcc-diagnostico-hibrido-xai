# Model card — Risco de doença coronariana, modelo REDUZIDO (sem `ca` e `thal`)

> **Apoio à decisão, não diagnóstico.** Variante do modelo completo (`model_card.md`) para pacientes
> **sem fluoroscopia (`ca`) e/ou sem cintilografia com tálio (`thal`)**. Mesmo protocolo, mesmas
> ressalvas de população (Cleveland, 1981–1984; prevalência de 45,9%).

## 1. Objetivo e escopo
- Estimar a probabilidade de doença coronariana angiográfica a partir de 11 variáveis: idade, sexo,
  tipo de dor torácica, pressão, colesterol, glicemia, ECG de repouso e o **teste ergométrico**
  (FC máxima, angina no esforço, depressão e inclinação do ST).

## 2. Estrutura
- Regressão logística L2 (C = 0,549; Yeo-Johnson: não).
- Recalibração Platt + sexo: logit p' = -0,429 + 0,971·logit(p)
  + 0,539·sexo.
- Três faixas: **baixo risco** (p < 0,18), **indeterminado**, **alto risco** (p ≥ 0,63).

## 3. Dados
- Os mesmos do modelo completo (`processed.cleveland.data`, 303 pacientes); `ca` e `thal` não são usados.
- Artefato `heart_lr_reduced.joblib` (SHA-256 `61638baa89dbe90e…`), regenerável por
  `scripts/train_heart_final.py --modelo reduzido`.

## 4. Avaliação (CV aninhada 10 × 3 / 5; etapa 2.5b)
| métrica | reduzido | completo (referência) |
|---|---|---|
| AUC | 0,877 (IC 0,832–0,923) | 0,913 (IC 0,874–0,951) |
| Brier (recalibrado) | 0,143 | 0,117 |
| CITL geral / mulheres / homens | 0,00 / 0,05 / -0,02 | 0,01 / 0,04 / -0,00 |
| Limiar 0,5: sens / esp / MCC | 0,762 / 0,841 / 0,613 | 0,805 / 0,880 / 0,695 |
| Três faixas: % indeterminado / VPN baixo risco / doentes em baixo risco | 35% / 0,923 / 6% | 23% / 0,928 / 6% |

## 5. Limitações
- **Desempenho menor que o do completo.** Quando `ca` e `thal` existirem, usar o completo.
- **Melhor que imputar.** O completo com `ca`/`thal` imputados subestima o risco (CITL +1,18; 20% dos
  doentes em "baixo risco"); o reduzido fica calibrado.
- **Outras populações.** Hungria: AUC 0,887, risco médio 0,42 contra
  prevalência 0,36. Recomenda-se recalibração local.

## 6–10. Integração clínica, equidade, regulação, manutenção e retorno
- Iguais às do modelo completo (`model_card.md`, §6–10). A interface escolhe o modelo pela regra:
  `ca` **e** `thal` presentes → completo; caso contrário → reduzido, com aviso.
- Data de criação: 2026-11-28.
