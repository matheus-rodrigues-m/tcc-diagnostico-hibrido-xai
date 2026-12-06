# Árvore de acessibilidade das telas principais (etapa 7.11)

O que o navegador (Edge) entrega ao leitor de tela, capturado com o Playwright (`ariaSnapshot`) na ferramenta real, versão 1.0.0, tema escuro. Serve como evidência do que um leitor de tela anuncia; não substitui o teste com NVDA (`ROTEIRO_NVDA.md`, T48). Só o conteúdo principal (`main`); as opções longas das listas foram mantidas.

Correções feitas a partir desta leitura: o mapa de evidência era lido com a legenda inteira, incluindo os controles (agora só "Mapa de evidência"), e o anúncio dizia "0 alertas" (agora "nenhum alerta").

## Raio-X, resultado positivo (R02)

Foco depois de carregar: h3 "Padrão compatível com pneumonia"

```yaml
- main:
  - heading "Radiografia de tórax" [level=1]
  - paragraph: Em crianças, sinaliza padrão compatível com pneumonia; em adultos, opacidade pulmonar. O módulo é escolhido pela idade.
  - status: "Análise concluída: Padrão compatível com pneumonia, probabilidade > 99%. 1 alerta."
  - form "Exame":
    - heading "Exame" [level=2]
    - img "Pré-visualização da radiografia"
    - paragraph: R02_pneumonia_bacteriana.jpeg
    - paragraph: Imagem, 1336 × 1040 px
    - button "Trocar arquivo"
    - group "Idade do paciente":
      - text: Idade do paciente Anos
      - textbox "Anos": "4"
      - text: anos Meses (opcional)
      - textbox "Meses (opcional)"
      - text: meses
      - paragraph
      - paragraph: Módulo pediátrico (menor de 18 anos), validado de 1 a 5 anos.
    - text: Hospital
    - combobox "Hospital":
      - option "Nenhum (limiar do treino)" [selected]
      - option "Hospital de demonstração Kermany (Guangzhou, China)"
      - option "Hospital de demonstração VinDr (Hanói, Vietnã)"
    - paragraph: Sem hospital, valem o limiar e a probabilidade do treino do módulo.
    - button "Analisar radiografia"
    - paragraph
    - group: Experimentar com um exemplo público (Kermany)
  - region "Resultado":
    - heading "Resultado" [level=2]
    - article "Padrão compatível com pneumonia":
      - paragraph: Módulo pediátrico, escolhido pela idade (4 anos)
      - heading "Padrão compatível com pneumonia" [level=3]
      - paragraph: "> 99%"
      - paragraph: probabilidade
      - img "Probabilidade > 99% numa escala de 0 a 100%; limiar de decisão em 50%, acima dele.": limiar 50%
      - paragraph: As 3 redes concordam (treinadas com sementes diferentes)
      - list "Alertas do resultado":
        - listitem:
          - text: "Alerta:"
          - paragraph: Validado só em um hospital
          - paragraph: Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
      - figure "Mapa de evidência":
        - img "Radiografia enviada, reduzida para 256 × 256 pixels"
        - paragraph: Mapa de evidência
        - text: Opacidade
        - slider "Opacidade"
        - button "Ver só a radiografia"
        - paragraph: Onde a rede encontrou evidência; não confirma o diagnóstico nem o motivo, e pode parecer plausível mesmo quando a rede erra.
      - list "Notas":
        - listitem: A probabilidade está calibrada para a população de validação do módulo; em outro hospital pode não estar.
      - group: Detalhes técnicos
      - button "Nova análise"
      - button "Imprimir resumo"
```

## Raio-X, inconclusivo (R04)

Foco depois de carregar: h3 "Inconclusivo: radiografia diferente das usadas no treino"

```yaml
- main:
  - heading "Radiografia de tórax" [level=1]
  - paragraph: Em crianças, sinaliza padrão compatível com pneumonia; em adultos, opacidade pulmonar. O módulo é escolhido pela idade.
  - status: "Análise concluída: Inconclusivo: radiografia diferente das usadas no treino. 2 alertas."
  - form "Exame":
    - heading "Exame" [level=2]
    - img "Pré-visualização da radiografia"
    - paragraph: R04_falso_positivo_imagem_larga.jpeg
    - paragraph: Imagem, 1300 × 617 px
    - button "Trocar arquivo"
    - group "Idade do paciente":
      - text: Idade do paciente Anos
      - textbox "Anos": "3"
      - text: anos Meses (opcional)
      - textbox "Meses (opcional)"
      - text: meses
      - paragraph
      - paragraph: Módulo pediátrico (menor de 18 anos), validado de 1 a 5 anos.
    - text: Hospital
    - combobox "Hospital":
      - option "Nenhum (limiar do treino)" [selected]
      - option "Hospital de demonstração Kermany (Guangzhou, China)"
      - option "Hospital de demonstração VinDr (Hanói, Vietnã)"
    - paragraph: Sem hospital, valem o limiar e a probabilidade do treino do módulo.
    - button "Analisar radiografia"
    - paragraph
    - group: Experimentar com um exemplo público (Kermany)
  - region "Resultado":
    - heading "Resultado" [level=2]
    - 'article "Inconclusivo: radiografia diferente das usadas no treino"':
      - paragraph: Módulo pediátrico, escolhido pela idade (3 anos)
      - 'heading "Inconclusivo: radiografia diferente das usadas no treino" [level=3]'
      - list "Alertas do resultado":
        - listitem:
          - text: "Alerta:"
          - paragraph: Radiografia diferente das do treino
          - paragraph: "Esta radiografia é diferente das usadas no treino do módulo: fica mais distante delas que 99,2% das radiografias de validação, que vêm do mesmo hospital do treino. Fora desse domínio o desempenho do módulo não é conhecido, por isso o resultado é inconclusivo."
        - listitem:
          - text: "Alerta:"
          - paragraph: Validado só em um hospital
          - paragraph: Módulo pediátrico validado só na população do Kermany (Guangzhou, China; crianças de 1 a 5 anos). Num teste externo (VinDr-PCXR, Vietnã) foi reprovado e deixou passar 91% das pneumonias; por isso, radiografias diferentes das do treino saem como inconclusivas. Mesmo assim, um resultado negativo não exclui pneumonia.
      - group: Ver a leitura da rede (não validada)
      - group: Detalhes técnicos
      - button "Nova análise"
      - button "Imprimir resumo"
```

## Risco cardíaco, resultado (C01)

Foco depois de carregar: h3 "Risco indeterminado"

```yaml
- main:
  - heading "Risco cardíaco" [level=1]
  - paragraph: Estima a probabilidade de doença coronariana (estenose acima de 50% em pelo menos um vaso) em adultos encaminhados para investigação.
  - status: "Resultado: Risco indeterminado, probabilidade 38%. nenhum alerta."
  - form "Ficha do paciente":
    - group "Paciente":
      - text: Paciente Idade
      - 'button "O que é: Idade"'
      - textbox "Idade": "63"
      - text: anos
      - paragraph: "Faixa vista no treino: 29–77 anos"
      - text: Sexo
      - 'button "O que é: Sexo"'
      - radiogroup "Sexo":
        - radio "Feminino"
        - radio "Masculino" [checked]
      - text: Tipo de dor torácica
      - 'button "O que é: Tipo de dor torácica"'
      - combobox "Tipo de dor torácica": Angina típica
    - group "Em repouso":
      - text: Em repouso Pressão arterial sistólica em repouso
      - 'button "O que é: Pressão arterial sistólica em repouso"'
      - textbox "Pressão arterial sistólica em repouso": "145"
      - text: mmHg
      - paragraph: "Faixa vista no treino: 94–200 mmHg"
      - text: Colesterol total
      - 'button "O que é: Colesterol total"'
      - textbox "Colesterol total": "233"
      - text: mg/dL
      - paragraph: "Faixa vista no treino: 126–564 mg/dL"
      - text: Glicemia de jejum acima de 120 mg/dL
      - 'button "O que é: Glicemia de jejum acima de 120 mg/dL"'
      - radiogroup "Glicemia de jejum acima de 120 mg/dL":
        - radio "Não"
        - radio "Sim" [checked]
      - text: ECG em repouso
      - 'button "O que é: ECG em repouso"'
      - combobox "ECG em repouso": Hipertrofia VE
    - group "Teste ergométrico":
      - text: Teste ergométrico Frequência cardíaca máxima
      - 'button "O que é: Frequência cardíaca máxima"'
      - textbox "Frequência cardíaca máxima": "150"
      - text: bpm
      - paragraph: "Faixa vista no treino: 71–202 bpm"
      - text: Angina no esforço
      - 'button "O que é: Angina no esforço"'
      - radiogroup "Angina no esforço":
        - radio "Não" [checked]
        - radio "Sim"
      - text: Depressão do segmento ST
      - 'button "O que é: Depressão do segmento ST"'
      - textbox "Depressão do segmento ST": 2,3
      - text: mm
      - paragraph: "Faixa vista no treino: 0,0–6,2 mm"
      - text: Inclinação do ST no pico do esforço
      - 'button "O que é: Inclinação do ST no pico do esforço"'
      - combobox "Inclinação do ST no pico do esforço": Descendente
    - group "Exames de imagem (opcionais)":
      - text: Exames de imagem (opcionais) Vasos principais na fluoroscopia (opcional)
      - 'button "O que é: Vasos principais na fluoroscopia"'
      - combobox "Vasos principais na fluoroscopia (opcional)": 0 vasos
      - text: Cintilografia com tálio (opcional)
      - 'button "O que é: Cintilografia com tálio"'
      - combobox "Cintilografia com tálio (opcional)": Defeito fixo
    - button "Calcular risco"
    - button "Limpar ficha"
    - group: Preencher com um exemplo público (Cleveland)
  - region "Resultado":
    - heading "Resultado" [level=2]
    - article "Risco indeterminado":
      - paragraph: Modelo completo, com os 13 dados
      - heading "Risco indeterminado" [level=3]
      - paragraph: 38%
      - paragraph: probabilidade de doença
      - 'img "Probabilidade 38%: faixa indeterminado. Faixas: baixo abaixo de 18%, indeterminado de 18% a 54%, alto a partir de 54%."'
      - paragraph: "Indeterminado: a decisão volta ao julgamento clínico."
      - heading "O que mais pesou nesta estimativa" [level=4]
      - list "Três maiores contribuições":
        - listitem: "Vasos na fluoroscopia: 0 vasos diminui o risco"
        - listitem: "Tipo de dor torácica: angina típica diminui o risco"
        - listitem: "Sexo: masculino aumenta o risco"
      - paragraph: As contribuições descrevem como o modelo chegou ao valor nesta população encaminhada para investigação; não são causas e não dizem o que aconteceria se um valor mudasse.
      - group: Ver as 13 contribuições
      - button "Imprimir resumo"
```

## Risco cardíaco, ficha enviada em branco

Foco depois de carregar: input ""

```yaml
- main:
  - heading "Risco cardíaco" [level=1]
  - paragraph: Estima a probabilidade de doença coronariana (estenose acima de 50% em pelo menos um vaso) em adultos encaminhados para investigação.
  - status: Revise 11 campos antes de calcular.
  - form "Ficha do paciente":
    - group "Paciente":
      - text: Paciente Idade
      - 'button "O que é: Idade"'
      - textbox "Idade"
      - text: anos
      - paragraph: Informe o valor.
      - text: Sexo
      - 'button "O que é: Sexo"'
      - radiogroup "Sexo":
        - radio "Feminino"
        - radio "Masculino"
      - paragraph: Escolha uma opção.
      - text: Tipo de dor torácica
      - 'button "O que é: Tipo de dor torácica"'
      - combobox "Tipo de dor torácica": Escolha…
      - paragraph: Escolha uma opção.
    - group "Em repouso":
      - text: Em repouso Pressão arterial sistólica em repouso
      - 'button "O que é: Pressão arterial sistólica em repouso"'
      - textbox "Pressão arterial sistólica em repouso"
      - text: mmHg
      - paragraph: Informe o valor.
      - text: Colesterol total
      - 'button "O que é: Colesterol total"'
      - textbox "Colesterol total"
      - text: mg/dL
      - paragraph: Informe o valor.
      - text: Glicemia de jejum acima de 120 mg/dL
      - 'button "O que é: Glicemia de jejum acima de 120 mg/dL"'
      - radiogroup "Glicemia de jejum acima de 120 mg/dL":
        - radio "Não"
        - radio "Sim"
      - paragraph: Escolha uma opção.
      - text: ECG em repouso
      - 'button "O que é: ECG em repouso"'
      - combobox "ECG em repouso": Escolha…
      - paragraph: Escolha uma opção.
    - group "Teste ergométrico":
      - text: Teste ergométrico Frequência cardíaca máxima
      - 'button "O que é: Frequência cardíaca máxima"'
      - textbox "Frequência cardíaca máxima"
      - text: bpm
      - paragraph: Informe o valor.
      - text: Angina no esforço
      - 'button "O que é: Angina no esforço"'
      - radiogroup "Angina no esforço":
        - radio "Não"
        - radio "Sim"
      - paragraph: Escolha uma opção.
      - text: Depressão do segmento ST
      - 'button "O que é: Depressão do segmento ST"'
      - textbox "Depressão do segmento ST"
      - text: mm
      - paragraph: Informe o valor.
      - text: Inclinação do ST no pico do esforço
      - 'button "O que é: Inclinação do ST no pico do esforço"'
      - combobox "Inclinação do ST no pico do esforço": Escolha…
      - paragraph: Escolha uma opção.
    - group "Exames de imagem (opcionais)":
      - text: Exames de imagem (opcionais) Vasos principais na fluoroscopia (opcional)
      - 'button "O que é: Vasos principais na fluoroscopia"'
      - combobox "Vasos principais na fluoroscopia (opcional)": Não informado
      - text: Cintilografia com tálio (opcional)
      - 'button "O que é: Cintilografia com tálio"'
      - combobox "Cintilografia com tálio (opcional)": Não informado
      - text: "Nota:"
      - paragraph: Sem a fluoroscopia e a cintilografia, a estimativa usa o modelo reduzido, menos preciso. Se os exames existirem, informe-os.
    - button "Calcular risco"
    - button "Limpar ficha"
    - group: Preencher com um exemplo público (Cleveland)
  - region "Resultado":
    - heading "Resultado" [level=2]
    - paragraph: O resultado aparece aqui
    - paragraph: Preencha a ficha e calcule. Você verá a probabilidade, a faixa de risco e o que mais pesou na estimativa.
```

## Início

Foco depois de carregar: body "Pular para o conteúdoSegunda LeituraInícioRaio-XRisco cardía"

```yaml
- main:
  - region "Uma segunda leitura para a radiografia de tórax e o risco cardíaco":
    - heading "Uma segunda leitura para a radiografia de tórax e o risco cardíaco" [level=1]
    - paragraph: "Modelos treinados e validados num trabalho acadêmico, com os limites mostrados junto de cada resultado. Apoio à decisão: nunca substitui o exame nem o julgamento clínico."
    - list:
      - listitem:
        - heading "Radiografia de tórax" [level=2]
        - paragraph: Envie a radiografia e informe a idade. Em crianças, sinaliza padrão compatível com pneumonia; em adultos, opacidade pulmonar.
        - link "Analisar radiografia":
          - /url: /raio-x
        - 'link "Ver com um exemplo: radiografia de tórax"':
          - /url: /raio-x?exemplo=R02
          - text: Ver com um exemplo
      - listitem:
        - heading "Risco cardíaco" [level=2]
        - paragraph: Preencha a ficha de um adulto encaminhado para investigação de dor torácica. Estima a probabilidade de doença coronariana.
        - link "Calcular risco":
          - /url: /risco-cardiaco
        - 'link "Ver com um exemplo: risco cardíaco"':
          - /url: /risco-cardiaco?exemplo=C01
          - text: Ver com um exemplo
  - region "Como usar":
    - heading "Como usar" [level=2]
    - list:
      - listitem:
        - paragraph: Envie o exame ou preencha a ficha
        - paragraph: A imagem e os dados ficam só neste computador; nada é gravado.
      - listitem:
        - paragraph: Leia o resultado junto com os limites
        - paragraph: A probabilidade vem numa escala, com os alertas de validade ao lado.
      - listitem:
        - paragraph: Decida com o quadro clínico
        - paragraph: "A ferramenta é uma segunda leitura: a primeira, e a decisão, são suas."
  - region "Antes de usar":
    - heading "Antes de usar" [level=2]
    - link "Ver o desempenho e as fichas dos modelos":
      - /url: /modelos
    - list:
      - listitem: O módulo pediátrico foi validado só em crianças de 1 a 5 anos de um hospital chinês; num teste externo deixou passar 91% das pneumonias. Por isso, radiografias diferentes das do treino saem como inconclusivas; mesmo assim, um resultado negativo não exclui pneumonia.
      - listitem: "O módulo adulto detecta opacidade pulmonar, que também aparece em outras doenças: não é diagnóstico de pneumonia."
      - listitem: O risco cardíaco vem de 303 pacientes encaminhados para cateterismo (Cleveland, 1981–1984). Baixo risco não exclui doença de um vaso.
```
