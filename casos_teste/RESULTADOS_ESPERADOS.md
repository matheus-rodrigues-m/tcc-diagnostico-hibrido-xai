# Resultados esperados dos casos de teste

Gerado por `scripts/build_test_cases.py` com os serviços da ferramenta (CPU). A probabilidade na tela pode variar **±1 ponto percentual** se o app usar a GPU (diferença numérica medida na 7.1). Os textos dos alertas devem ser idênticos.

## Risco cardíaco

### C01 — Homem de 63 anos, exames normais
- Ficha: `cardiaco/ficha_C01.md`
- Diagnóstico real: sem doença (num = 0)
- **Modelo:** completo · **Probabilidade:** 38% · **Faixa:** Indeterminado: a decisão volta ao julgamento clínico
- **Top-3:**
  - ▼ vasos na fluoroscopia: 0 vasos — diminui o risco
  - ▼ tipo de dor torácica: angina típica — diminui o risco
  - ▲ sexo: masculino — aumenta o risco
- **Alertas:** nenhum

### C02 — Homem de 51 anos, 3 vasos e defeito reversível
- Ficha: `cardiaco/ficha_C02.md`
- Diagnóstico real: com doença (num = 3)
- **Modelo:** completo · **Probabilidade:** > 99% · **Faixa:** Alto risco
- **Top-3:**
  - ▲ vasos na fluoroscopia: 3 vasos — aumenta o risco
  - ▲ cintilografia: defeito reversível — aumenta o risco
  - ▲ tipo de dor torácica: assintomática — aumenta o risco
- **Alertas:** nenhum

### C03 — Mulher de 39 anos, dor não anginosa
- Ficha: `cardiaco/ficha_C03.md`
- Diagnóstico real: sem doença (num = 0)
- **Modelo:** completo · **Probabilidade:** < 1% · **Faixa:** Baixo risco
- **Top-3:**
  - ▼ sexo: feminino — diminui o risco
  - ▼ PA em repouso: 94 mmHg — diminui o risco
  - ▼ tipo de dor torácica: dor não anginosa — diminui o risco
- **Alertas:** 
  - Baixo risco não exclui doença leve (1 vaso): os doentes classificados como baixo risco na validação tinham doença de 1 vaso e cintilografia normal.

### C04 — Mulher de 62 anos
- Ficha: `cardiaco/ficha_C04.md`
- Diagnóstico real: com doença (num = 3)
- **Modelo:** completo · **Probabilidade:** 75% · **Faixa:** Alto risco
- **Top-3:**
  - ▲ vasos na fluoroscopia: 2 vasos — aumenta o risco
  - ▼ sexo: feminino — diminui o risco
  - ▲ tipo de dor torácica: assintomática — aumenta o risco
- **Alertas:** nenhum

### C05 — Mulher de 53 anos sem cintilografia (dado real ausente)
- Ficha: `cardiaco/ficha_C05.md`
- Diagnóstico real: sem doença (num = 0)
- **Modelo:** reduzido · **Probabilidade:** 6% · **Faixa:** Baixo risco
- **Top-3:**
  - ▼ sexo: feminino — diminui o risco
  - ▼ tipo de dor torácica: dor não anginosa — diminui o risco
  - ▲ FC máxima no esforço: 115 bpm — aumenta o risco
- **Alertas:** 
  - Fluoroscopia (vasos) e/ou cintilografia não informadas: usado o modelo reduzido, sem esses exames (AUC 0,877 × 0,913 do completo). Se os exames existirem, informe-os.
  - Baixo risco não exclui doença leve (1 vaso): os doentes classificados como baixo risco na validação tinham doença de 1 vaso e cintilografia normal.

### C06 — O paciente C01 sem fluoroscopia e sem cintilografia
- Ficha: `cardiaco/ficha_C06.md`
- Diagnóstico real: sem doença (num = 0)
- **Modelo:** reduzido · **Probabilidade:** 53% · **Faixa:** Indeterminado: a decisão volta ao julgamento clínico
- **Top-3:**
  - ▼ tipo de dor torácica: angina típica — diminui o risco
  - ▲ depressão do ST: 2,3 mm — aumenta o risco
  - ▲ sexo: masculino — aumenta o risco
- **Alertas:** 
  - Fluoroscopia (vasos) e/ou cintilografia não informadas: usado o modelo reduzido, sem esses exames (AUC 0,877 × 0,913 do completo). Se os exames existirem, informe-os.

### C07 — O paciente C01 com 85 anos e colesterol 600
- Ficha: `cardiaco/ficha_C07.md`
- Diagnóstico real: caso sintético
- **Modelo:** completo · **Probabilidade:** 48% · **Faixa:** Indeterminado: a decisão volta ao julgamento clínico
- **Top-3:**
  - ▼ vasos na fluoroscopia: 0 vasos — diminui o risco
  - ▲ colesterol: 600 mg/dL — aumenta o risco
  - ▼ tipo de dor torácica: angina típica — diminui o risco
- **Alertas:** 
  - idade = 85 anos fora da faixa vista no treino (29 anos a 77 anos): a estimativa é uma extrapolação.
  - colesterol = 600 mg/dL fora da faixa vista no treino (126 mg/dL a 564 mg/dL): a estimativa é uma extrapolação.

### C08 — Formulário enviado em branco
- Ficha: `cardiaco/ficha_C08.md`
- Diagnóstico real: —
- **Esperado: mensagem de erro** — "idade: campo obrigatório; sexo: campo obrigatório; tipo de dor torácica: campo obrigatório; PA em repouso: campo obrigatório; colesterol: campo obrigatório; glicemia de jejum > 120: campo obrigatório; ECG em repouso: campo obrigatório; FC máxima no esforço: campo obrigatório; angina no esforço: campo obrigatório; depressão do ST: campo obrigatório; inclinação do ST: campo obrigatório"

## Raio-X de tórax

Na página **Raio-X**, envie o arquivo, digite a idade (anos e meses), escolha no campo **Hospital** a opção indicada em cada teste e clique em **Analisar radiografia**. Cada radiografia tem dois testes: **Teste 1** com "Nenhum (limiar do treino)" e **Teste 2** com "Hospital de demonstração Kermany (Guangzhou, China)". No Teste 2, o limiar e a probabilidade passam a ser os da validação local desse hospital (recalibrados nos dados dele), por isso os números mudam; o detector de domínio e a concordância das redes não mudam. Esse perfil é só do módulo pediátrico: nos adultos o resultado fica igual e aparece um alerta a mais. Nos casos de erro ou de recusa, a opção do campo Hospital não importa. Os arquivos marcados *(local)* vêm do RSNA e não vão para o git; numa cópia sem eles, esses casos não estão disponíveis.

### R01 — acerto claro: sem padrão de pneumonia
- Arquivo: `raio_x/R01_crianca_normal.jpeg` · Idade: **3 anos** · Diagnóstico real: normal
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** < 1% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** nenhuma evidência localizada
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** < 1% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R02 — acerto claro: padrão de pneumonia, mapa sobre a lesão
- Arquivo: `raio_x/R02_pneumonia_bacteriana.jpeg` · Idade: **4 anos** · Diagnóstico real: pneumonia bacteriana
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** padrão compatível com pneumonia · **Probabilidade:** > 99% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** padrão compatível com pneumonia · **Probabilidade:** > 99% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R03 — acerto em pneumonia viral
- Arquivo: `raio_x/R03_pneumonia_viral.jpeg` · Idade: **2 anos** · Diagnóstico real: pneumonia viral
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** padrão compatível com pneumonia · **Probabilidade:** > 99% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** padrão compatível com pneumonia · **Probabilidade:** 91% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R04 — ERRO do modelo (falso positivo) pelo atalho geométrico: imagem muito larga; a nota diz que o enquadramento empurra para o resultado obtido
- Arquivo: `raio_x/R04_falso_positivo_imagem_larga.jpeg` · Idade: **3 anos** · Diagnóstico real: normal
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** padrão compatível com pneumonia, > 99% · **Domínio do treino:** fora · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Esta radiografia é diferente das usadas no treino do módulo: fica mais distante delas que 99,2% das radiografias de validação, que vêm do mesmo hospital do treino. Fora desse domínio o desempenho do módulo não é conhecido, por isso o resultado é inconclusivo.
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
  - **Notas (discretas):**
    - Proporção da imagem (largura/altura 2,11) fora da faixa das radiografias normais do treino (0,93–1,65). O modelo é sensível ao enquadramento: interprete com cautela. Neste exame, o enquadramento empurra para o resultado obtido.
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** padrão compatível com pneumonia, 93%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R05 — imagem larga, mas acerto: a nota diz que o enquadramento empurraria para o resultado oposto
- Arquivo: `raio_x/R05_normal_larga_acerto.jpeg` · Idade: **3 anos** · Diagnóstico real: normal
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** 1% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
  - **Notas (discretas):**
    - Proporção da imagem (largura/altura 1,66) fora da faixa das radiografias normais do treino (0,93–1,65). O modelo é sensível ao enquadramento: interprete com cautela. Neste exame, o enquadramento empurraria para o resultado oposto ao obtido.
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** < 1% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R06 — ERRO do modelo (falso negativo) com as 3 redes discordando: alerta de desacordo
- Arquivo: `raio_x/R06_falso_negativo_desacordo.jpeg` · Idade: **3 anos** · Diagnóstico real: pneumonia bacteriana
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** 35% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** discordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
    - As 3 redes do conjunto discordam sobre o resultado. Na validação, o erro foi de 47% nesses casos, contra 9% quando concordam.
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** 11% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - o alerta "As 3 redes do conjunto discordam sobre o resultado" ganha no fim: "Com o limiar do hospital, a discordância continua sendo julgada no limiar do módulo, onde esse erro foi medido."
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R07 — redes discordam; o conjunto erra (falso positivo)
- Arquivo: `raio_x/R07_normal_desacordo.jpeg` · Idade: **3 anos** · Diagnóstico real: normal
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** padrão compatível com pneumonia · **Probabilidade:** 73% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** discordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
    - As 3 redes do conjunto discordam sobre o resultado. Na validação, o erro foi de 47% nesses casos, contra 9% quando concordam.
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** 27% · **Limiar na tela:** 69% (**o resultado muda**)
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - o alerta "As 3 redes do conjunto discordam sobre o resultado" ganha no fim: "Com o limiar do hospital, a discordância continua sendo julgada no limiar do módulo, onde esse erro foi medido."
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R08 — acerto em imagem larga: nota a favor do resultado
- Arquivo: `raio_x/R08_pneumonia_larga.jpeg` · Idade: **3 anos** · Diagnóstico real: pneumonia bacteriana
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** padrão compatível com pneumonia · **Probabilidade:** > 99% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
  - **Notas (discretas):**
    - Proporção da imagem (largura/altura 1,89) fora da faixa das radiografias normais do treino (0,93–1,65). O modelo é sensível ao enquadramento: interprete com cautela. Neste exame, o enquadramento empurra para o resultado obtido.
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** padrão compatível com pneumonia · **Probabilidade:** > 99% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R09 — mesma imagem do R01 com 6 meses: aviso de idade fora da faixa validada
- Arquivo: `raio_x/R01_crianca_normal.jpeg` (o mesmo do R01: este caso não tem arquivo próprio) · Idade: **0 anos e 6 meses** · Diagnóstico real: normal
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** < 1% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** nenhuma evidência localizada
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
    - Idade de 6 meses fora da faixa validada do módulo pediátrico (1 a 5 anos).
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** < 1% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R10 — mesma imagem do R01 com 12 anos: aviso de idade fora da faixa validada
- Arquivo: `raio_x/R01_crianca_normal.jpeg` (o mesmo do R01: este caso não tem arquivo próprio) · Idade: **12 anos** · Diagnóstico real: normal
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** < 1% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** nenhuma evidência localizada
  - **Alertas (em destaque):**
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
    - Idade de 12 anos fora da faixa validada do módulo pediátrico (1 a 5 anos).
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem padrão de pneumonia detectado · **Probabilidade:** < 1% · **Limiar na tela:** 69%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R11 — imagem de criança com idade de adulto: vai para o módulo adulto, que avisa que nunca viu imagem não quadrada
- Arquivo: `raio_x/R01_crianca_normal.jpeg` (o mesmo do R01: este caso não tem arquivo próprio) · Idade: **45 anos** · Diagnóstico real: normal (criança)
- Hospital de origem da imagem: Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; metade B do teste oficial
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** adulto · **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** sem opacidade detectada, 7% · **Domínio do treino:** fora · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Esta radiografia é diferente das usadas no treino do módulo: fica mais distante delas que 99,8% das radiografias de validação, que vêm do mesmo hospital do treino. Fora desse domínio o desempenho do módulo não é conhecido, por isso o resultado é inconclusivo.
    - O módulo adulto detecta opacidade pulmonar: um resultado positivo também ocorre em outras doenças (61% das radiografias com outras anormalidades ficam acima do limiar).
    - Proporção da imagem (largura/altura 1,46) fora da faixa das radiografias normais do treino (1,00–1,00). O modelo é sensível ao enquadramento: interprete com cautela.
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** sem opacidade detectada, 7%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - alerta a mais: Hospital de demonstração Kermany (Guangzhou, China) não tem validação local do módulo adulto: foram usados o limiar e a probabilidade do treino do módulo.

### R12 — acerto no adulto (incidência AP)
- Arquivo: `raio_x/R12_adulto_opacidade_AP_rsna.dcm` *(local)* · Idade: **49 anos** · Diagnóstico real: opacidade pulmonar
- Hospital de origem da imagem: NIH Clinical Center (Bethesda, EUA), via RSNA Pneumonia Detection Challenge
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** adulto · **Resultado:** opacidade compatível com pneumonia ou outra anormalidade · **Probabilidade:** > 99% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - O módulo adulto detecta opacidade pulmonar: um resultado positivo também ocorre em outras doenças (61% das radiografias com outras anormalidades ficam acima do limiar).
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** opacidade compatível com pneumonia ou outra anormalidade · **Probabilidade:** > 99% · **Limiar na tela:** 50%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - alerta a mais: Hospital de demonstração Kermany (Guangzhou, China) não tem validação local do módulo adulto: foram usados o limiar e a probabilidade do treino do módulo.

### R13 — acerto no adulto (incidência PA)
- Arquivo: `raio_x/R13_adulto_normal_PA_rsna.dcm` *(local)* · Idade: **41 anos** · Diagnóstico real: normal
- Hospital de origem da imagem: NIH Clinical Center (Bethesda, EUA), via RSNA Pneumonia Detection Challenge
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** adulto · **Resultado:** sem opacidade detectada · **Probabilidade:** < 1% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** nenhuma evidência localizada
  - **Alertas (em destaque):**
    - O módulo adulto detecta opacidade pulmonar: um resultado positivo também ocorre em outras doenças (61% das radiografias com outras anormalidades ficam acima do limiar).
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem opacidade detectada · **Probabilidade:** < 1% · **Limiar na tela:** 50%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - alerta a mais: Hospital de demonstração Kermany (Guangzhou, China) não tem validação local do módulo adulto: foram usados o limiar e a probabilidade do treino do módulo.

### R14 — positivo sem ser pneumonia: por isso a saída diz 'ou outra anormalidade'
- Arquivo: `raio_x/R14_adulto_outra_doenca_rsna.dcm` *(local)* · Idade: **79 anos** · Diagnóstico real: outra anormalidade (não é pneumonia)
- Hospital de origem da imagem: NIH Clinical Center (Bethesda, EUA), via RSNA Pneumonia Detection Challenge
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** adulto · **Resultado:** opacidade compatível com pneumonia ou outra anormalidade · **Probabilidade:** 97% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - O módulo adulto detecta opacidade pulmonar: um resultado positivo também ocorre em outras doenças (61% das radiografias com outras anormalidades ficam acima do limiar).
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** opacidade compatível com pneumonia ou outra anormalidade · **Probabilidade:** 97% · **Limiar na tela:** 50%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - alerta a mais: Hospital de demonstração Kermany (Guangzhou, China) não tem validação local do módulo adulto: foram usados o limiar e a probabilidade do treino do módulo.

### R15 — ERRO do modelo (falso negativo) no adulto
- Arquivo: `raio_x/R15_adulto_falso_negativo_rsna.dcm` *(local)* · Idade: **27 anos** · Diagnóstico real: opacidade pulmonar
- Hospital de origem da imagem: NIH Clinical Center (Bethesda, EUA), via RSNA Pneumonia Detection Challenge
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** adulto · **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** sem opacidade detectada, 18% · **Domínio do treino:** fora · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Esta radiografia é diferente das usadas no treino do módulo: fica mais distante delas que 96,4% das radiografias de validação, que vêm do mesmo hospital do treino. Fora desse domínio o desempenho do módulo não é conhecido, por isso o resultado é inconclusivo.
    - O módulo adulto detecta opacidade pulmonar: um resultado positivo também ocorre em outras doenças (61% das radiografias com outras anormalidades ficam acima do limiar).
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** sem opacidade detectada, 18%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - alerta a mais: Hospital de demonstração Kermany (Guangzhou, China) não tem validação local do módulo adulto: foram usados o limiar e a probabilidade do treino do módulo.

### R16 — mesma DICOM do R13 com idade digitada diferente da do cabeçalho: alerta
- Arquivo: `raio_x/R13_adulto_normal_PA_rsna.dcm` *(local)* (o mesmo do R13: este caso não tem arquivo próprio) · Idade: **60 anos** · Diagnóstico real: normal
- Hospital de origem da imagem: NIH Clinical Center (Bethesda, EUA), via RSNA Pneumonia Detection Challenge
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** adulto · **Resultado:** sem opacidade detectada · **Probabilidade:** < 1% · **Limiar na tela:** 50% · **Domínio do treino:** dentro · **Redes:** concordam · **Mapa:** nenhuma evidência localizada
  - **Alertas (em destaque):**
    - O módulo adulto detecta opacidade pulmonar: um resultado positivo também ocorre em outras doenças (61% das radiografias com outras anormalidades ficam acima do limiar).
    - A idade informada (60 anos) difere da do cabeçalho DICOM (41 anos).
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** sem opacidade detectada · **Probabilidade:** < 1% · **Limiar na tela:** 50%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - alerta a mais: Hospital de demonstração Kermany (Guangzhou, China) não tem validação local do módulo adulto: foram usados o limiar e a probabilidade do treino do módulo.

### R17 — DICOM marcada como tomografia (CT): análise recusada pelo cabeçalho (7.12)
- Arquivo: `raio_x/R17_tomografia_sintetica.dcm` · Idade: **4 anos** · Diagnóstico real: —
- Hospital de origem da imagem: arquivo sintético com os pixels do R02, que vem do Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "Não é possível analisar: o cabeçalho DICOM indica modalidade CT. A ferramenta só analisa radiografias de tórax."

### R18 — a radiografia do R02 salva em PNG de 16 bits: lida pela janela de percentis
- Arquivo: `raio_x/R18_png_16bits.png` · Idade: **4 anos** · Diagnóstico real: pneumonia bacteriana
- Hospital de origem da imagem: arquivo sintético com os pixels do R02, que vem do Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany
- **Teste 1 — campo Hospital: "Nenhum (limiar do treino)"**
  - **Módulo:** pediátrico · **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** padrão compatível com pneumonia, > 99% · **Domínio do treino:** fora · **Redes:** concordam · **Mapa:** com evidência
  - **Alertas (em destaque):**
    - Esta radiografia é diferente das usadas no treino do módulo: fica mais distante delas que 98,9% das radiografias de validação, que vêm do mesmo hospital do treino. Fora desse domínio o desempenho do módulo não é conhecido, por isso o resultado é inconclusivo.
    - Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
  - **Notas (discretas):**
    - A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
- **Teste 2 — campo Hospital: "Hospital de demonstração Kermany (Guangzhou, China)"**
  - **Resultado:** inconclusivo: radiografia diferente das usadas no treino · **Leitura da rede (não validada, dentro do detalhe):** padrão compatível com pneumonia, > 99%
  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:
    - nota a mais: Limiar e probabilidade ajustados para Hospital de demonstração Kermany (Guangzhou, China) pela validação local de 10/12/2026 (AUC 0,988; sensibilidade 0,95 e especificidade 0,97 por validação cruzada; meta de sensibilidade 0,95).
    - nota que some: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.

### R19 — arquivo que não é imagem: mensagem de erro
- Arquivo: `raio_x/R19_nao_e_imagem.png` · Idade: **3 anos** · Diagnóstico real: —
- Hospital de origem da imagem: nenhum: arquivo sintético para testar a leitura
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "Arquivo não reconhecido como imagem. Envie uma radiografia em JPEG, PNG ou DICOM."

### R20 — arquivo vazio: mensagem de erro
- Arquivo: `raio_x/R20_vazio.png` · Idade: **3 anos** · Diagnóstico real: —
- Hospital de origem da imagem: nenhum: arquivo sintético para testar a leitura
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "O arquivo está vazio."

### R21 — imagem de 400 × 40 px: mensagem de erro
- Arquivo: `raio_x/R21_pequena_demais.png` · Idade: **3 anos** · Diagnóstico real: —
- Hospital de origem da imagem: nenhum: arquivo sintético para testar a leitura
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "Imagem pequena demais (400×40 px): o mínimo é 64 px em cada lado."

### R22 — não é radiografia: análise recusada pelo portão
- Arquivo: `raio_x/R22_paisagem_sintetica.png` · Idade: **4 anos** · Diagnóstico real: — (paisagem)
- Hospital de origem da imagem: nenhum: desenho sintético, não é radiografia
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "Não é possível analisar: a imagem não parece uma radiografia de tórax. A ferramenta só analisa radiografias de tórax; fotos, paisagens, objetos e outros exames são recusados."

### R23 — não é radiografia: análise recusada pelo portão
- Arquivo: `raio_x/R23_veiculo_sintetico.png` · Idade: **4 anos** · Diagnóstico real: — (veículo)
- Hospital de origem da imagem: nenhum: desenho sintético, não é radiografia
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "Não é possível analisar: a imagem não parece uma radiografia de tórax. A ferramenta só analisa radiografias de tórax; fotos, paisagens, objetos e outros exames são recusados."

### R24 — não é radiografia: análise recusada pelo portão
- Arquivo: `raio_x/R24_planta_sintetica.png` · Idade: **4 anos** · Diagnóstico real: — (planta)
- Hospital de origem da imagem: nenhum: desenho sintético, não é radiografia
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "Não é possível analisar: a imagem não parece uma radiografia de tórax. A ferramenta só analisa radiografias de tórax; fotos, paisagens, objetos e outros exames são recusados."

### R25 — não é radiografia, mesmo em cinza como uma radiografia: análise recusada pelo portão
- Arquivo: `raio_x/R25_paisagem_cinza.png` · Idade: **4 anos** · Diagnóstico real: — (paisagem em tons de cinza)
- Hospital de origem da imagem: nenhum: desenho sintético, não é radiografia
- **Campo Hospital:** qualquer opção (a mensagem é a mesma)
- **Esperado: mensagem de erro** — "Não é possível analisar: a imagem não parece uma radiografia de tórax. A ferramenta só analisa radiografias de tórax; fotos, paisagens, objetos e outros exames são recusados."
