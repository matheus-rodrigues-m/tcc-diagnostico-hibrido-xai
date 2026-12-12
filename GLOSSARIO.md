# Glossário do projeto

**TCC:** Ferramenta Híbrida de Auxílio ao Diagnóstico Médico (UFSJ, Engenharia Mecatrônica).

Termos técnicos, siglas, conjuntos de dados, modelos e referências que aparecem no projeto,
explicados para quem não é da área. Quando ajuda, há uma nota **no projeto** com o uso concreto.

> **Manutenção:** o glossário é atualizado a cada etapa com os termos novos. Última atualização:
> **etapa 5.9**.

**Seções:**
1. [Contexto clínico](#1-contexto-clínico)
2. [Conjuntos de dados e arquivos](#2-conjuntos-de-dados-e-arquivos)
3. [Variáveis do Cleveland](#3-variáveis-do-cleveland)
4. [Fundamentos de aprendizado de máquina](#4-fundamentos-de-aprendizado-de-máquina)
5. [Preparação dos dados tabulares](#5-preparação-dos-dados-tabulares)
6. [Modelos tabulares](#6-modelos-tabulares)
7. [Métricas de desempenho](#7-métricas-de-desempenho)
8. [Estatística](#8-estatística)
9. [Explicabilidade (XAI)](#9-explicabilidade-xai)
10. [Redes neurais e visão computacional](#10-redes-neurais-e-visão-computacional)
11. [Imagens: formatos e processamento](#11-imagens-formatos-e-processamento)
12. [Computação e engenharia de software](#12-computação-e-engenharia-de-software)
13. [Referências citadas pelo sobrenome](#13-referências-citadas-pelo-sobrenome)
14. [Jargão interno do projeto](#14-jargão-interno-do-projeto)

---

## 1. Contexto clínico

- **Angina** — dor ou aperto no peito causado por pouco sangue chegando ao músculo do coração.
  - **Angina típica:** surge no esforço e passa com repouso.
  - **Atípica:** só parte dessas características.
  - **Não anginosa:** dor de outra origem.
- **Angiografia coronária (cateterismo)** — exame invasivo que injeta contraste nas artérias do
  coração e mostra, em raio-X, onde há estreitamentos.
  - É o padrão de referência para doença coronariana.
  - **No projeto:** o diagnóstico do Cleveland vem desse exame.
- **Assintomático** — sem sintomas. No Cleveland, a dor torácica "assintomática" é, de forma
  contraintuitiva, a categoria com mais doença: 73%, contra 30% na angina típica. É o "paradoxo da
  dor assintomática" da etapa 3.5, explicado pelo viés de encaminhamento.
- **Viés de encaminhamento (seleção)** — quem chega a um exame já foi filtrado por outros médicos.
  Um paciente sem dor só foi encaminhado ao cateterismo porque tinha outros achados fortes. Isso
  cria associações que não valem para a população geral.
- **Auxílio ao diagnóstico (apoio à decisão)** — ferramenta que oferece uma segunda opinião ao
  profissional, sem substituí-lo nem dar o diagnóstico final.
- **Cintilografia de perfusão com tálio** — exame de medicina nuclear que mostra regiões do
  músculo cardíaco com pouco sangue, em repouso e no esforço. Origina a variável `thal`.
- **Consolidação** — região do pulmão em que o ar foi substituído por líquido ou secreção. Na
  radiografia, aparece como uma mancha branca. É o sinal típico da pneumonia.
- **Decúbito** — paciente deitado. Exames feitos no leito costumam ser AP e em decúbito.
- **Doença arterial coronariana (DAC)** — estreitamento das artérias que irrigam o coração.
  - **No projeto:** "doença" = pelo menos um vaso com mais de 50% de estreitamento.
- **Doença multiarterial (MVD)** — estreitamento em mais de um vaso coronário.
- **Eletrocardiograma (ECG)** — registro da atividade elétrica do coração.
  - **Segmento ST:** trecho do ECG que se altera quando falta sangue ao músculo cardíaco.
- **Fluoroscopia** — raio-X em tempo real. No Cleveland, conta quantos vasos principais aparecem
  com contraste (variável `ca`).
- **Hipertrofia ventricular esquerda (HVE)** — espessamento do músculo do ventrículo esquerdo,
  visível no ECG.
- **Incidência (projeção)** — direção em que o raio-X atravessa o paciente.
  - **PA (póstero-anterior):** o feixe entra pelas costas. É o exame padrão, feito em pé no
    aparelho fixo.
  - **AP (ântero-posterior):** o feixe entra pela frente. É usada em pacientes acamados ou
    graves, com aparelho portátil no leito. O coração parece maior, e há mais fios e eletrodos
    e o texto "AP PORTABLE".
  - **No projeto:** no RSNA, ser AP está associado a ter opacidade. Isso é um confundidor (T25).
- **Lateralidade** — qual lado do corpo é qual. O coração fica à esquerda do paciente.
  - **No projeto:** por isso a imagem nunca é espelhada (o espelho criaria um *situs inversus*
    artificial, uma condição rara com os órgãos invertidos).
- **Opacidade pulmonar** — área do pulmão mais branca que o normal na radiografia. Pode ser
  pneumonia, entre outras causas.
  - **No projeto:** é a classe positiva do RSNA.
- **Pneumonia** — infecção do pulmão, bacteriana ou viral.
  - **No projeto:** o Kermany separa "bacteriana" e "viral", mas a tarefa usa só "normal ×
    pneumonia".
- **Prevalência** — proporção de pessoas com a doença na amostra (46% no Cleveland).
- **Radiografia de tórax (raio-X)** — imagem do tórax por raios X. O osso aparece branco, o ar
  preto e os tecidos em cinza.
- **Triagem populacional** — exame aplicado a pessoas sem suspeita, para achar casos. A ferramenta
  cardíaca **não** serve para isso: foi construída com pacientes já encaminhados ao cateterismo.
- **Viés de espectro** — o desempenho de um teste muda conforme a gravidade e a mistura de casos
  da população. Modelos feitos com pacientes encaminhados ao hospital tendem a parecer melhores do
  que seriam na população geral (Detrano 1989).

## 2. Conjuntos de dados e arquivos

- **Base de dados (*dataset*)** — coleção organizada de exemplos (pacientes ou imagens) usada para
  treinar e avaliar modelos.
- **Cleveland (UCI Heart Disease)** — 303 pacientes da Cleveland Clinic (EUA), com 13 variáveis
  clínicas e o resultado da angiografia.
  - Publicado por Detrano et al. (1989) e hospedado no repositório UCI.
  - **No projeto:** a base do módulo cardíaco.
- **Hungarian, Switzerland, VA** — os outros três centros da mesma coleção: Budapeste, Zurique e
  Basileia, e Long Beach (EUA). Guardados para uma validação externa opcional.
- **heart.csv (Kaggle)** — versão popular de 1.025 linhas que, verificamos, é o Cleveland com
  linhas **duplicadas**.
  - Trabalhos que o usam misturam cópias do mesmo paciente no treino e no teste, e os resultados
    saem inflados (etapa 2.6).
- **Kaggle** — site de competições e bases de dados de aprendizado de máquina. Os dados de imagem
  foram baixados de lá com o **token da API** (uma senha pessoal de acesso automático).
- **Kermany (Chest X-Ray Pneumonia, Guangzhou)** — 5.856 radiografias de tórax de crianças de 1 a
  5 anos, de um hospital de Guangzhou (China), rotuladas como normal ou pneumonia.
  - Publicado por Kermany et al. (2018).
  - **No projeto:** a base principal do módulo de imagem. O teste oficial tem 624 imagens.
- **RSNA Pneumonia Detection Challenge** — competição de 2018 da *Radiological Society of North
  America* com 26.684 radiografias de **adultos** e caixas marcando as opacidades.
  - As imagens vêm do NIH ChestX-ray14.
  - **No projeto:** validação externa (outro hospital, outra população), ajuste fino e checagem do
    Grad-CAM contra as caixas.
- **NIH ChestX-ray14** — base de ~112 mil radiografias do *National Institutes of Health* (EUA),
  de onde vêm as imagens do RSNA.
- **Classes do RSNA** — "Lung Opacity" (opacidade), "Normal" e "No Lung Opacity / Not Normal"
  (alterado, mas sem opacidade).
  - **No projeto:** a tarefa principal compara opacidade × normal.
- **Caixa delimitadora (*bounding box*)** — retângulo desenhado pelo radiologista em volta da
  opacidade.
- **Metadados** — informações sobre o exame, e não a imagem em si: idade, sexo, incidência,
  tamanho do arquivo.
- **Divisão (*split*)** — separação dos dados em treino, validação e teste (ver seção 4).
- **Manifesto (`manifest.json`, `data_manifest.json`)** — lista dos arquivos com os seus hashes,
  para provar que os dados e os modelos não mudaram.
- **NIH ChestX-ray14** — conjunto de 112 mil radiografias de tórax de ~30 mil pacientes do NIH
  (EUA), com rótulos extraídos dos laudos por processamento de texto. O RSNA é um subconjunto dele.
  - **No projeto (5.9a):** o **mapeamento** RSNA → NIH (publicado pela RSNA) dá o ID real do paciente
    pelo nome do arquivo (`00012773_000.png` → paciente 00012773).
- **PadChest** — cerca de 160 mil radiografias de um hospital de Alicante (Espanha), com rótulos
  de laudos.
  - **No projeto (D5C.2):** descartado como teste final, porque entrou no pré-treino da
    TorchXRayVision.
- **BRAX** — base brasileira de radiografias de tórax do Hospital Israelita Albert Einstein (São
  Paulo; Reis et al. 2022): 40.967 imagens, 14 rótulos (entre eles "Pneumonia") extraídos dos
  laudos em português, idade em faixas de 5 anos, acesso credenciado no PhysioNet.
  - **No projeto (5C.1):** candidata a terceira base pediátrica, se houver crianças suficientes.
    Não foi usada: o discente decidiu em 2026-12-11 que não havia tempo para o
    credenciamento (D5C.14). Fica como primeiro trabalho futuro.
- **PERCH (*Pneumonia Etiology Research for Child Health*)** — estudo de pneumonia infantil em 7 países
  (África e Ásia) com radiografias lidas pelo **padrão da OMS**. Os dados não são públicos: o acesso é
  por pedido à Johns Hopkins (NOTAS §2.55).
- **Leitura padronizada da OMS** — protocolo da Organização Mundial da Saúde para classificar
  radiografias de crianças em estudos de pneumonia (por exemplo, "consolidação" como desfecho
  principal), feito para que leitores de países diferentes concordem.
- **Crianças do RSNA** — as 1.276 radiografias de menores de 18 anos do RSNA (NIH Clinical Center,
  EUA), com rótulos de radiologistas; a maioria tem de 10 a 17 anos.
  - **No projeto (D5C.5, decidida em 2026-12-05):** só descritivas, porque a receita vencedora
    usa a TorchXRayVision, que viu o RSNA no pré-treino.
- **Contaminação pelo pré-treino** — testar um modelo pré-treinado em imagens que ele já viu no
  pré-treino, mesmo que o projeto nunca as tenha usado. Infla o resultado desse modelo.
  - **No projeto (D5C.3):** também vale para a validação: o peso `resnet50-res512-all` da
    TorchXRayVision ficou de fora porque inclui o VinDr-CXR, do mesmo grupo e país do VinDr-PCXR.
- **Anotações adjudicadas** — rótulos em que vários especialistas leram a mesma imagem e as
  discordâncias foram resolvidas por adjudicação. Mais confiáveis que uma leitura única.
  - **No projeto:** as 3.000 imagens do teste final da competição do RSNA (o **teste novo** da 5.9).
- **VinDr-CXR / VinDr-PCXR** — conjuntos vietnamitas de radiografias rotuladas por radiologistas,
  no PhysioNet: o CXR é de adultos (tem o rótulo "Pneumonia"; acesso credenciado) e o PCXR de
  crianças menores de 10 anos (acesso restrito). Avaliados na 5.9; a versão do Kaggle (VinBigData,
  206 GB) não tem rótulo de pneumonia.
  - **No projeto:** termo do VinDr-PCXR assinado em 2026-11-30; os rótulos estão em
    `data/raw/vindr-pcxr/` e o teste (1.397 imagens) será o teste pediátrico externo da 5.9d.
- **PhysioNet** — repositório de dados biomédicos do MIT (https://physionet.org). Os conjuntos têm
  três níveis de acesso: aberto; **restrito** (basta assinar o termo de uso); **credenciado**
  (curso de ética em pesquisa CITI + aprovação + termo de uso).
- **Termo de uso de dados (*data use agreement*, DUA)** — contrato que define o que se pode fazer
  com os dados: em geral, proíbe redistribuí-los e tentar identificar os pacientes. O do PhysioNet
  (versão 1.5.0) também exige publicar em repositório aberto o código usado em publicações.
- **Broncopneumonia** — pneumonia em focos espalhados ao redor dos brônquios, comum em crianças.
  No VinDr-PCXR é um rótulo separado de "Pneumonia"; no projeto, as duas contam como positivo.
- **Bronquiolite** — inflamação dos bronquíolos, quase sempre viral, em bebês. Não é pneumonia, mas
  pode parecer com a pneumonia viral na radiografia: é analisada à parte no teste externo.
- **Rótulo de leitura única** — rótulo dado por um só radiologista. É mais ruidoso que um rótulo
  adjudicado: parte dos "erros" do modelo pode ser erro do rótulo.

## 3. Variáveis do Cleveland

| Variável | Significado |
|---|---|
| `age` | idade (anos) |
| `sex` | sexo (1 = masculino) |
| `cp` | tipo de dor torácica: angina típica, atípica, dor não anginosa ou assintomático |
| `trestbps` | pressão arterial de repouso (mm Hg) |
| `chol` | colesterol no sangue (mg/dl) |
| `fbs` | glicemia de jejum > 120 mg/dl (sim/não) |
| `restecg` | ECG de repouso: normal, alteração ST-T ou hipertrofia ventricular esquerda |
| `thalach` | frequência cardíaca máxima no teste de esforço (bpm) |
| `exang` | angina provocada pelo esforço (sim/não) |
| `oldpeak` | quanto o segmento ST desce no esforço em relação ao repouso (mm) |
| `slope` | inclinação do segmento ST no pico do esforço: ascendente, plana ou descendente |
| `ca` | número de vasos principais (0–3) vistos na fluoroscopia |
| `thal` | cintilografia com tálio: normal, defeito fixo (cicatriz) ou defeito reversível (isquemia) |
| `num` | resultado da angiografia (0 = sem doença; 1–4 = doença). O alvo binário é `num > 0` |

- **Modelo reduzido** — versão do modelo cardíaco **sem** `ca` e `thal`, que exigem exames caros
  (fluoroscopia e cintilografia). Serve quando esses exames não existem (etapa 2.5b).

## 4. Fundamentos de aprendizado de máquina

### Ideias básicas
- **Aprendizado de máquina (*machine learning*, ML)** — programas que aprendem padrões a partir de
  exemplos, em vez de seguir regras escritas à mão.
- **Aprendizado supervisionado** — o modelo aprende com exemplos já rotulados (por exemplo,
  "esta imagem é pneumonia").
- **Classificação binária** — prever uma entre duas classes (doente × não doente).
- **Modelo** — a "fórmula" ajustada aos dados que, dada uma entrada, produz uma previsão.
- **Variável, preditor, atributo, característica (*feature*)** — cada informação de entrada
  (idade, colesterol, pixel).
- **Rótulo, alvo, desfecho** — a resposta certa que se quer prever.
- **Classe positiva / negativa** — a classe de interesse (doença, pneumonia) e a outra.
- **Probabilidade prevista (p)** — a chance, de 0 a 1, que o modelo atribui à classe positiva.
- **Parâmetro** — número que o modelo aprende sozinho durante o treino (por exemplo, os pesos de
  uma rede).
- **Hiperparâmetro** — escolha feita **antes** do treino, que o treino não aprende: taxa de
  aprendizado, profundidade de árvore, força da regularização.

### Partes dos dados
- **Treino** — parte dos dados usada para ajustar os parâmetros.
- **Validação** — parte separada, usada para **escolher** hiperparâmetros, época, configuração e
  limiar. Não é a avaliação final.
- **Teste** — parte guardada até o fim e usada **uma única vez** para medir o desempenho. Usá-la
  para escolher algo torna o resultado otimista.
- **Holdout** — separar uma parte fixa dos dados para avaliação, em vez de usar validação cruzada.
- **Validação cruzada (CV)** — divide os dados em *k* partes (**folds**), treina em *k*−1 e testa
  na restante, *k* vezes. Assim, todo exemplo é testado uma vez.
  - **Estratificada:** cada fold mantém a proporção das classes.
  - **Repetida:** refeita com outros sorteios (no projeto, 10 folds × 3 repetições).
  - **Agrupada:** todos os exemplos de um mesmo grupo (paciente) ficam juntos no mesmo fold.
- **Validação cruzada aninhada** — duas CVs, uma dentro da outra. A **interna** escolhe os
  hiperparâmetros; a **externa** mede o desempenho do procedimento inteiro. Evita o otimismo de
  escolher e avaliar nos mesmos dados.
- **OOF (*out-of-fold*, fora-da-amostra)** — previsão feita para um exemplo por um modelo que não o
  viu no treino.
- **Divisão por paciente** — todas as imagens de um paciente ficam na mesma parte. Sem isso, o
  modelo "reconhece" o paciente em vez da doença.

### Generalização, viés e variância
- **Generalização** — acertar em dados novos, e não só nos de treino.
- **Viés (do modelo)** — erro sistemático por o modelo ser simples demais para captar o padrão.
  Também se diz que o modelo **subajusta** (*underfitting*).
  - **No projeto:** o *linear probe* da etapa 5.2 tem viés alto (nem no treino vai bem).
- **Variância (do modelo)** — sensibilidade do modelo às particularidades da amostra de treino.
  Variância alta = **sobreajuste**.
- **Sobreajuste (*overfitting*)** — o modelo decora o treino, inclusive o ruído, e vai pior em
  dados novos.
  - **Sinal típico:** desempenho no treino muito melhor que na validação.
- **Compromisso viés × variância** — modelos mais flexíveis reduzem o viés e aumentam a variância.
  O melhor fica no meio, ou é o flexível **com regularização**.
- **Capacidade** — o quanto um modelo consegue representar. Uma CNN tem capacidade para decorar até
  rótulos sorteados (etapa 5.1).
- **Distância (gap) treino × validação** — diferença de desempenho entre as duas partes; mede a
  variância.
  - **No projeto (5.3):** a distância de perda cresce com o tamanho da rede (DenseNet-121 0,034;
    EfficientNet-B0 0,044; ResNet-50 0,082).
- **Excesso de confiança (*overconfidence*)** — o modelo continua ordenando bem os casos, mas dá
  probabilidades extremas demais (99,9% quando deveria dizer 90%).
  - Aparece quando a perda de validação **sobe** enquanto a AUC fica parada.
  - Corrige-se com calibração (temperature scaling).
- **Instabilidade de predição (*prediction churn*)** — dois modelos com a mesma qualidade média,
  treinados com a mesma receita e sementes diferentes, que discordam em casos individuais.
  - **No projeto (5.3):** 0,9–1,7% das imagens de validação trocam de classe entre sementes, algumas
    com probabilidade acima de 99% num dos modelos.
- **Ensemble de sementes** — média das saídas do mesmo modelo treinado com várias sementes. Reduz a
  dependência de uma semente específica.
- **Número de parâmetros** — quantidade de pesos ajustáveis de uma rede (em milhões, "M"). No
  projeto, é a medida de simplicidade entre arquiteturas: EfficientNet-B0 4,0 M, DenseNet-121
  7,0 M, ResNet-50 23,5 M.
- **Curva de aprendizado** — desempenho em função do tamanho do treino ou das épocas.
- **Regularização** — qualquer técnica que limita o sobreajuste. Por exemplo: penalidade L1/L2,
  *weight decay*, dropout, early stopping, data augmentation.
  - **L1 / L2** — penalidades sobre o tamanho dos coeficientes. A L1 zera alguns; a L2 encolhe
    todos.

### Armadilhas
- **Vazamento de dados (*data leakage*)** — informação do teste "vaza" para o treino: o mesmo
  paciente nos dois lados, pré-processamento feito antes da divisão, escolha de modelo pelo teste.
  Infla os resultados.
- **Sentinela de rótulos embaralhados** — treinar com os rótulos sorteados ao acaso. A AUC tem de
  ficar perto de 0,5; se não ficar, há vazamento.
- **Controle positivo** — experimento que **provoca** vazamento de propósito, para mostrar que o
  teste o detectaria.
- **Atalho (*shortcut learning*)** — o modelo acerta por um motivo errado, correlacionado com o
  rótulo na base, mas não causal.
  - **No projeto:** compressão do JPEG, imagens coloridas, incidência AP, marcadores de texto e,
    o mais forte, a **proporção da imagem** (atalho geométrico, etapa 5.4).
- **Confundidor** — fator ligado à causa e ao rótulo ao mesmo tempo (por exemplo, a incidência AP
  no RSNA), que cria uma associação enganosa.
- **Mudança de domínio (*domain shift*)** — os dados de uso diferem dos de treino: outro hospital,
  aparelho ou população (crianças × adultos).
- **Validação externa** — avaliar o modelo em dados de outra origem. É a melhor prova de
  generalização.
  - **No projeto:** no VinDr-PCXR (5.9d), o módulo pediátrico caiu para AUC 0,698 e foi reprovado.
- **MONOCHROME1 / MONOCHROME2** — convenção de tons no DICOM. Na MONOCHROME2, valor alto = claro
  (osso branco); na MONOCHROME1, o contrário. Imagens MONOCHROME1 precisam ser invertidas antes
  do modelo; no VinDr-PCXR, 1.337 das 1.397 são MONOCHROME1.
- **Janela (*window center / width*)** — faixa de valores do DICOM que é mapeada do preto ao branco
  na tela. Uma janela que cobre toda a faixa de bits deixa a imagem "lavada"; por isso o projeto
  usa os percentis 0,5–99,5 da própria imagem no VinDr-PCXR.
- **Zero-shot** — avaliar em outro domínio **sem** nenhum ajuste a ele.
  - **No projeto (5.6):** a rede do Kermany aplicada a adultos do RSNA: AUC 0,922 no geral, mas
    0,86 dentro de cada incidência.
  - **No projeto (5C.2, candidato Z):** a saída "Pneumonia" da TorchXRayVision usada como está,
    sem nenhum treino com as crianças.
- **Avaliação deixando um hospital de fora (*leave-one-domain-out*)** — treinar com os hospitais
  disponíveis menos um e medir no que ficou de fora; repete-se para cada hospital. Mede o que
  interessa para um produto: o desempenho num hospital que o modelo nunca viu.
  - **No projeto (5C.2):** com dois hospitais, há dois sentidos: treina no Kermany e mede na
    validação do VinDr (K→V), e o contrário (V→K). A nota de cada candidato é a média das duas AUCs.
- **Escolha em etapas** — decidir uma coisa de cada vez (primeiro a rede, depois o recorte,
  depois a aumentação), cada etapa partindo da vencedora da anterior. Gasta muito menos treino que
  testar todas as combinações, mas pode perder uma combinação que só funciona em conjunto.
  - **No projeto (5C.2b–e):** uma etapa por gate, com as regras escritas antes.
- **AUC dentro do estrato (estratificada)** — a AUC calculada separadamente em cada grupo (por
  exemplo, só AP e só PA). Quando um fator de confusão separa as classes, a AUC geral fica inflada;
  dentro do grupo, ele não pode ajudar.
- **Transferência em dois passos** — ImageNet → Kermany → RSNA. **No projeto (5.6):** o passo
  intermediário (crianças) não trouxe ganho para adultos em relação a partir só do ImageNet.
- **Limite superior otimista** — resultado que, por uma falha conhecida do desenho (aqui, sem ID
  de paciente no RSNA), provavelmente superestima o desempenho real.
- **Recalibração do limiar** — escolher um novo limiar no domínio novo, sem retreinar. Muda o
  equilíbrio sensibilidade × especificidade, mas não corrige uma ordenação ruim.
- **Mudança de distribuição (*dataset shift*)** — os dados de teste ou de uso não seguem a mesma
  distribuição dos de treino, como prevalência diferente ou imagens com outras características. O
  modelo pode continuar ordenando bem os casos e mesmo assim errar o limiar e a probabilidade.
  - **No projeto (5.4):** as normais do teste do Kermany são mais largas que as do treino, e a
    especificidade cai de 0,99 para 0,71.
- **Intervenção contrafactual** — modificar de propósito uma característica da entrada, mantendo o
  resto, e medir a mudança na saída do modelo. Testa se o modelo **usa** aquela característica.
  - **No projeto (5.4):** recomprimir, reduzir ou recortar as radiografias da validação.
- **Pré-registro** — fixar por escrito, antes de ver os resultados, o que será medido, como e com
  qual critério. Impede escolher a análise depois de olhar os dados.
  - **No projeto (5.4):** o protocolo do teste foi gravado com data e hora antes da leitura.
- **Avaliação única** — o teste é usado uma vez, depois de todas as escolhas. Usá-lo para escolher
  algo transforma o teste em validação e infla o resultado.
- **Limiar oráculo** — limiar escolhido no próprio teste. Serve só como diagnóstico, nunca como
  resultado (Ewald 2006).
- **Critério de aceitação** — condição escrita antes do experimento que decide se uma mudança é
  adotada (por exemplo, "especificidade ≥ 0,90 sob a intervenção").
- **Não inferioridade** — exigir que a versão nova não seja pior que a antiga além de uma margem
  combinada antes (por exemplo, AUC no máximo 0,005 menor).
- **Resultado negativo** — o experimento não atingiu o critério. Relatá-lo é tão importante quanto
  relatar um sucesso, porque evita que outros repitam a tentativa ou superestimem o método.
- **Checagem de manipulação** — verificar se a intervenção produziu o efeito pretendido (por
  exemplo, se a rede ficou de fato insensível às faixas). Não prova que o modelo generaliza.
- **Deslocamento pareado (relativo)** — quanto a saída do modelo muda para a **mesma** imagem com e
  sem a intervenção, dividido pela distância típica entre as classes. Mede a invariância sem
  depender da confiança do modelo.
- **Aviso de fora da distribuição** — alerta da interface quando a entrada difere do que o modelo
  viu no treino (por exemplo, uma proporção de imagem incomum).
- **Domínio de aplicabilidade** — a região dos dados em que o modelo tem a confiabilidade medida
  no teste (Kuhn & Johnson, §20.5). Fora dela, a previsão é uma extrapolação, e o número de
  desempenho do teste não vale mais.
  - **No projeto (7.8b):** a ferramenta mede, para cada radiografia, se ela se parece com as do
    treino do módulo; se não se parece, o resultado vira "inconclusivo".
- **Detecção fora da distribuição (*out-of-distribution detection*, OOD)** — conferir, antes de
  confiar na saída, se a entrada vem do mesmo tipo de dado do treino. Não diz se o modelo acertou;
  diz se há base para confiar nele.
- **Portão de entrada ("é radiografia de tórax?")** — um classificador pequeno que roda antes da
  análise e decide se o arquivo é do tipo que a ferramenta sabe analisar. É mais forte que o
  detector de domínio: este diz "é radiografia, mas diferente das do treino" e deixa ver a
  leitura da rede; o portão diz "isto nem é radiografia" e recusa.
  - **No projeto (7.12):** regressão logística sobre traços das redes pediátricas; recusa
    paisagens, veículos, objetos, bichos e plantas com a mensagem "Não é possível analisar: a
    imagem não parece uma radiografia de tórax" (D7.38).
- ***Outlier exposure* (exposição a exemplos de fora)** — ensinar um detector a reconhecer o que
  não pertence ao problema mostrando a ele exemplos de outra base, que não é a do problema
  (Hendrycks, Mazeika & Dietterich 2019). O teste precisa ter tipos de exemplo que o treino não
  mostrou, senão mede só a memória.
  - **No projeto (7.12):** fotos da Caltech-101 divididas por categoria (o teste só tem categorias
    nunca vistas) e paisagens da Intel só no teste.
- **Distância de Mahalanobis** — distância que leva em conta a escala e a correlação das
  variáveis: um passo numa direção em que o treino varia pouco conta mais que o mesmo passo numa
  direção em que ele varia muito. Com uma variável só, é o número de desvios-padrão até a média.
  - **No projeto (7.8b):** medida nas 1.280 características que cada rede calcula antes da decisão,
    até a média mais próxima (normal ou positiva) do treino (Lee et al. 2018), na primeira rodada;
    na segunda, nas médias dos canais dos blocos 3 e 4 de cada rede, até a média única do treino.
- **Características da penúltima camada** — o resumo numérico da imagem que a rede calcula logo
  antes da camada final de decisão. Imagens parecidas para a rede ficam próximas nesse espaço.
  - **No projeto (7.8b):** foi a primeira tentativa, reprovada: nessa camada, uma radiografia do
    Vietnã fica igual a uma da China.
- **Camadas (blocos) intermediárias** — as etapas do meio da rede. As primeiras captam bordas e
  texturas; as finais, só o que serve para a decisão. O meio ainda guarda detalhes da imagem que a
  decisão descarta.
  - **No projeto (7.8b, D7.32):** o detector aprovado usa os blocos 3 e 4 da EfficientNet-B0
    (40 e 80 canais), onde a diferença entre hospitais ainda existe.
- **Invariância aprendida** — quando a rede, ao se especializar numa tarefa, passa a ignorar
  diferenças que não ajudaram no treino, como o hospital de origem. Bom para a tarefa no mesmo
  hospital; ruim para perceber que a imagem veio de outro.
- **Combinação de camadas (*feature ensemble*)** — juntar a medida de várias camadas da rede num
  só escore (Lee et al. 2018). No projeto, média simples das distâncias normalizadas, sem pesos
  ajustados em dados externos.
- **Conjunto de confirmação** — dados separados para conferir uma escolha feita olhando outros
  dados. Precisam ficar de fora da escolha; senão o resultado sofre o otimismo da seleção.
  - **No projeto (7.8b, segunda rodada):** o teste do VinDr e os adultos do RSNA, já que as camadas
    foram escolhidas no treino e na validação do VinDr.
- **Encolhimento de Ledoit-Wolf** — forma de estimar a covariância quando há muitas variáveis para
  poucas amostras: puxa a estimativa um pouco em direção a uma matriz simples, o que a torna
  estável e inversível.
- **Resultado inconclusivo** — a ferramenta não apresenta positivo nem negativo porque a entrada
  está fora do domínio validado. A leitura da rede fica disponível, fechada e marcada como não
  validada (D7.29).
- **Validação local** — medir o modelo numa amostra rotulada do próprio hospital antes de usá-lo
  lá, e ajustar o limiar se preciso (Youssef et al. 2023). Prevista na etapa 7.8c.
- **Releitura não independente** — usar de novo um teste já consultado. O número pode descrever
  um efeito, mas não vale como avaliação nova, porque o teste já influenciou as escolhas.
- **Otimismo da seleção** — ao escolher a melhor de várias opções pelo mesmo dado, o valor da
  vencedora tende a ser superestimado (a "maldição do vencedor").

- **Coorte** — grupo de pacientes ou exames reunido num mesmo período, lugar ou processo de coleta.
  Duas coortes do "mesmo" conjunto podem diferir em aparelho, enquadramento ou perfil dos pacientes.
  - **No projeto (5.7):** no Kermany, o teste oficial é uma coorte diferente da de treino (numeração
    própria de pacientes, normais mais largas); o modelo tem 0,981 de acurácia na coorte de
    desenvolvimento e 0,888 na do teste.
- **Redivisão (*re-split*)** — juntar treino e teste oficiais e sortear uma nova divisão. Mistura as
  coortes: o novo teste fica parecido com o treino e deixa de medir a generalização para a coorte
  nova.
- **Divisão por imagem** — sortear as imagens, e não os pacientes, entre treino e teste. Radiografias
  do mesmo paciente podem cair nos dois lados (vazamento de paciente).
- **Augmentation antes da divisão** — gerar e salvar cópias aumentadas antes de dividir. Cópias da
  mesma radiografia caem no treino e no teste: o modelo é testado numa versão girada ou clareada de
  uma imagem que já viu.
- **Seleção pelo teste** — escolher a época, o modelo ou o limiar olhando o teste. É um caso de
  otimismo da seleção.
  - **No projeto (5.7):** +1,8 p.p. no Kermany, mas −0,008 de AUC no RSNA.
- **Subconjunto limpo** — as imagens do teste sem paciente (nem cópia) no treino. Mede quanto do
  resultado sobrevive sem o vazamento.
- **Experimento de controle** — versão do experimento que muda **só um** dos fatores suspeitos,
  para separar causas que aparecem juntas.
  - **No projeto (5.7b):** misturar as coortes **sem** vazar pacientes mostrou que 96% da inflação
    vinha da mistura e não do vazamento.
- **Decomposição por subgrupo** — repartir uma métrica por origem dos dados (por exemplo, por coorte
  e por vazamento) para ver de onde vem a diferença entre dois números.

- **Adaptação local (de domínio)** — ajustar um modelo a um hospital ou coorte nova usando alguns
  exemplos rotulados de lá: só o limiar (**recalibração local**) ou um retreino com esses dados.
  - **No projeto (5.9b):** com metade do teste oficial do Kermany, a especificidade na outra metade
    foi de 0,667 para 0,855.
- **Conjunto de seleção** — dados usados só para escolher entre modelos candidatos, separados do
  teste. **No projeto (5.9b):** imagens do RSNA que nenhum modelo pediátrico viu e que não são o
  teste novo.
- **Teste novo (nunca lido)** — dados que nenhum modelo nem nenhuma decisão usou antes da leitura
  final. **No projeto (5.9):** 3.000 imagens adjudicadas do RSNA.
- **Roteamento pela idade** — a interface escolhe o modelo pela idade informada, porque cada módulo
  só foi validado na própria população (pediátrico × adulto).

### Escolhas e reprodutibilidade
- **Regra de 1 erro-padrão (1 EP)** — entre as opções cujo desempenho está a até 1 erro-padrão da
  melhor, escolhe-se a mais simples (Kuhn & Johnson, p. 75).
- **Ablação** — experimento que liga e desliga componentes (contraste, estratégia de treino) para
  medir a contribuição de cada um.
- **Busca de hiperparâmetros** — testar combinações de hiperparâmetros e ficar com a melhor na
  validação.
  - **Busca bayesiana / TPE:** usa os resultados anteriores para propor as próximas tentativas
    (*Tree-structured Parzen Estimator*).
  - **Optuna:** a biblioteca que faz isso.
- **Semente (*seed*)** — número que fixa o sorteio dos geradores aleatórios. Com a mesma semente,
  o resultado se repete.
- **Reprodutibilidade** — rodar de novo e obter o mesmo resultado.
- **Determinismo (bit a bit)** — resultados idênticos até o último dígito.
- **Tipos de validade (ameaças à validade)** — o que pode tornar uma conclusão errada, em quatro
  grupos (Cook & Campbell 1979; Wohlin et al. 2012):
  - **de conclusão estatística:** a amostra e a incerteza sustentam a conclusão?
  - **interna:** o resultado vem do que se afirma, sem vazamento nem escolha feita pelo teste?
  - **de construto:** o que foi medido é o que se queria medir (por exemplo, opacidade ×
    pneumonia; enquadramento × pulmão)?
  - **externa:** o resultado vale em outros hospitais e populações?
- **DOI (*Digital Object Identifier*)** — identificador permanente de um artigo, livro ou conjunto de
  dados (ex.: `10.1016/j.cell.2018.02.010`); `https://doi.org/` + DOI sempre leva ao documento.
  A ABNT pede o DOI na referência sempre que ele existe.
- **Crossref, DataCite e OpenAlex** — bases públicas de metadados bibliográficos. O Crossref
  registra os DOIs de artigos e livros; o DataCite, os de conjuntos de dados (PhysioNet, Mendeley,
  UCI); o OpenAlex indexa também trabalhos de conferência sem DOI (NeurIPS, ICML, ICLR).
  - **No projeto (8.4):** conferem cada referência do `REFERENCIAS.md`.
- **Referência (ABNT NBR 6023)** — a forma padronizada de descrever uma obra na lista final do
  texto: autor, título, publicação, data e DOI ou link. A edição vigente é a de 2025. Só entra na
  lista o que foi citado no texto.
- **Mermaid** — linguagem que transforma texto em diagrama (fluxogramas, sequências); o GitHub
  desenha os diagramas direto no README.
- **Conferência de reprodutibilidade** — checar, sem refazer os experimentos, que ambiente,
  dados, modelos e resultados gravados são os do trabalho (`scripts/verificar_reprodutibilidade.py`).
- **Instabilidade numérica** — quando a mesma conta dá resultados bem diferentes conforme a ordem
  das operações, o lote ou o processador (GPU ou CPU). Em ponto flutuante, somar em outra ordem
  muda os últimos dígitos (Goldberg 1991); com números muito grandes, a diferença deixa de ser
  pequena.
  - **No projeto (7.12):** para fotos, o bloco 6 das redes dá números enormes, e a mesma foto teve
    escore 1,0 em lote e 0,06 sozinha. O portão passou a usar só os blocos 3 e 4, e a decisão é
    conferida em lote, uma imagem por vez e na CPU (critério C4, D7.38).

### Desbalanceamento
- **Desbalanceamento de classes** — uma classe muito mais frequente (no Kermany, ~3 pneumonias para
  cada normal).
- **Pesos de classe** — a classe rara conta mais na perda, para o modelo não a ignorar.
- **SMOTE / sobreamostragem** — criar exemplos sintéticos ou cópias da classe rara. Feito antes da
  divisão, vaza informação (erro comum na literatura).

## 5. Preparação dos dados tabulares

- **Pré-processamento** — transformações antes do modelo: imputar, codificar, padronizar.
- **Pipeline** — sequência pré-processamento → modelo, ajustada junta e **dentro** de cada fold de
  treino, o que evita vazamento.
  - **`ColumnTransformer`:** peça do scikit-learn que aplica transformações diferentes a colunas
    diferentes.
- **Imputação** — preencher valores ausentes, por exemplo com a mediana ou a moda (o valor mais
  frequente).
- **Ausência informativa** — quando o fato de faltar o dado já indica algo sobre o rótulo. Não foi
  o caso no Cleveland.
- **One-hot (variáveis indicadoras, *dummies*)** — transforma uma variável de categorias em várias
  colunas 0/1, uma por categoria.
- **Padronização (z-score)** — subtrai a média e divide pelo desvio padrão, para todas as
  variáveis ficarem na mesma escala.
- **Yeo-Johnson / Box-Cox** — transformações que deixam uma variável assimétrica mais simétrica. A
  Box-Cox não aceita zeros; a Yeo-Johnson aceita.
- **Assimetria** — distribuição com uma cauda mais longa de um lado.
- **Outlier (valor atípico)** — valor muito distante dos demais.
  - **Cercas de Tukey:** marcam como atípico o que fica a mais de 1,5 × IIQ além dos quartis.
  - **IIQ (intervalo interquartil):** distância entre o 1º e o 3º quartil, onde fica a metade
    central dos dados.
- **Colinearidade** — duas variáveis muito correlacionadas, que "dividem" a informação entre si.
- **Variância quase nula** — variável que quase não muda e por isso pouco informa.

## 6. Modelos tabulares

- **Dummy (classificador ingênuo)** — "modelo" que ignora as variáveis e prevê sempre a mesma
  coisa. É o piso de comparação (AUC 0,5).
- **Regressão logística (LR)** — modelo linear clássico que transforma uma soma ponderada das
  variáveis numa probabilidade.
  - **No projeto:** o campeão do módulo cardíaco.
- **Coeficiente / razão de chances (*odds ratio*, OR)** — o peso de cada variável na LR. A OR diz
  quanto as chances se multiplicam quando a variável aumenta uma unidade.
- **Log-odds (logit)** — o logaritmo das chances, p/(1−p). É a escala em que a LR é linear.
- **SVM (máquina de vetores de suporte)** — encontra a fronteira que separa as classes com a maior
  margem possível.
  - **Kernel RBF:** permite fronteiras curvas.
  - **C e γ:** os hiperparâmetros de rigidez e de alcance.
- **Árvore de decisão** — sequência de perguntas do tipo "colesterol > 240?" que leva a uma
  previsão.
- **Random Forest (RF, floresta aleatória)** — média de centenas de árvores, cada uma treinada numa
  reamostragem dos dados e com variáveis sorteadas.
  - **`mtry`:** quantas variáveis cada divisão pode considerar.
- **Boosting (gradient boosting)** — árvores pequenas treinadas em sequência, cada uma corrigindo os
  erros das anteriores.
  - **Taxa de aprendizado (η):** o tamanho de cada correção.
  - **Profundidade:** quantas perguntas cada árvore faz.
- **XGBoost, LightGBM, CatBoost** — três implementações populares de boosting.
  - O LightGBM cresce as árvores folha a folha.
  - A CatBoost trata categorias de forma nativa (*target statistics*) e tem os modos **Ordered**
    e **Plain**.
- **Ensemble / *soft voting*** — combinar vários modelos pela média das probabilidades.
- **Campeão** — o modelo escolhido para uso, pela validação.

## 7. Métricas de desempenho

### Decisões em um limiar
- **Matriz de confusão** — tabela que cruza a previsão e a verdade:
  - **VP (verdadeiro positivo):** doente previsto como doente;
  - **VN (verdadeiro negativo):** sadio previsto como sadio;
  - **FP (falso positivo):** sadio previsto como doente (alarme falso);
  - **FN (falso negativo):** doente previsto como sadio (caso perdido).
- **Acurácia** — fração de acertos. Engana quando as classes são desbalanceadas.
- **Sensibilidade (recall, revocação)** — dos doentes, quantos o modelo detecta: VP/(VP+FN).
- **Especificidade** — dos sadios, quantos o modelo reconhece como sadios: VN/(VN+FP).
- **VPP (valor preditivo positivo, precisão)** — dos que o modelo chamou de doentes, quantos são
  doentes.
- **VPN (valor preditivo negativo)** — dos que o modelo chamou de sadios, quantos são sadios.
- **F1** — média harmônica entre a precisão e a sensibilidade.
- **MCC (coeficiente de correlação de Matthews)** — resumo da matriz de confusão de −1 a 1. Robusto
  ao desbalanceamento (Chicco & Jurman).
- **Limiar (*threshold*)** — o valor de p a partir do qual se diz "positivo" (o provisório é 0,5).
  - **Índice de Youden (J):** sensibilidade + especificidade − 1, um critério para escolher o
    limiar.
- **Zona equívoca (indeterminada)** — faixa de probabilidade em que o modelo não decide e indica
  "inconclusivo" (Kuhn, p. 254).

### Ordenação e probabilidades
- **Curva ROC** — sensibilidade contra (1 − especificidade) em todos os limiares possíveis.
- **AUC (área sob a curva ROC)** — de 0,5 (acaso) a 1 (perfeito). É a probabilidade de o modelo
  dar uma nota maior a um doente sorteado do que a um sadio sorteado.
  - Não depende do limiar.
  - **No projeto:** a métrica principal.
- **Curva PR / PR-AUC** — precisão contra sensibilidade, e a área sob essa curva. Mais informativa
  quando a classe positiva é rara.
- **Brier** — erro quadrático médio da probabilidade (0 = perfeito). Mede discriminação e
  calibração juntas.
- **Log-loss / entropia cruzada** — penaliza probabilidades confiantes e erradas. É também a
  **perda** usada para treinar as redes.
  - **ln 2 ≈ 0,693:** o valor de quem responde sempre 50%.
- **Calibração** — se o modelo diz 30%, cerca de 30% desses casos devem ser positivos.
  - **Inclinação de calibração:** 1 é o ideal; menor que 1 indica previsões extremas demais.
  - **CITL (calibração-na-média):** 0 é o ideal; mede se a média prevista bate com a observada.
  - **Curva de confiabilidade:** gráfico do previsto contra o observado.
- **Recalibração de Platt** — uma regressão logística aplicada à saída do modelo para corrigir a
  calibração.
- **Temperature scaling** — divide os logits da rede por um número (a "temperatura") ajustado na
  validação, para calibrar as probabilidades (Guo et al. 2017; etapa 5.4).
  - T > 1 indica excesso de confiança. Não muda a ordem dos casos, então AUC e decisões em p = 0,5
    ficam iguais.
- **ECE (erro de calibração esperado)** — divide as previsões em faixas de probabilidade (0–10%,
  10–20%…) e mede a distância média entre o previsto e o observado em cada faixa. 0 é o ideal.

## 8. Estatística

### Resumo dos dados
- **Média** — soma dividida pela quantidade.
- **Mediana** — o valor do meio, quando os dados estão em ordem. É menos sensível a valores
  extremos.
- **Percentil / quartil** — o valor abaixo do qual fica uma dada porcentagem dos dados (o quartil
  marca 25%, 50% ou 75%).
- **Variância (estatística)** — média dos quadrados das distâncias até a média; mede a dispersão.
  - Não confundir com a **variância do modelo** (seção 4).
- **Desvio padrão (dp)** — raiz quadrada da variância, na mesma unidade dos dados. É o "afastamento
  típico" em relação à média.
- **Erro-padrão (EP)** — desvio padrão de uma **estimativa** (por exemplo, de uma média ou de uma
  AUC). Diz quanto ela variaria se o estudo fosse repetido.
- **Posto (*rank*)** — posição de um valor quando os dados são ordenados.

### Incerteza e testes
- **Intervalo de confiança (IC 95%)** — faixa que, pelo método usado, contém o valor verdadeiro em
  95% das repetições do estudo.
- **IC de Wilson** — intervalo para uma proporção (sensibilidade, especificidade, fração de casos).
  Ao contrário do intervalo comum (p ± 1,96·EP), continua confiável perto de 0 e de 1 e com poucos
  casos, onde estão vários resultados do TCC (sensibilidade 0,088 no VinDr; recusa de 100% no portão).
- **IC de Hanley–McNeil** — intervalo aproximado da AUC calculado só com a AUC e o número de doentes
  e não doentes, sem as predições. Usado na 8.1 apenas onde as predições não foram gravadas.
- **IC corrigido da validação cruzada (Nadeau–Bengio)** — os folds compartilham dados de treino, então
  as estimativas não são independentes; a correção alarga o IC para não superestimar a precisão.
- **Bootstrap** — reamostrar os dados com reposição milhares de vezes para estimar a incerteza.
  - **Estratificado:** mantém a proporção das classes.
  - **Pareado:** usa os mesmos sorteios para todos os modelos comparados.
  - **Por paciente (por grupo):** sorteia pacientes inteiros, com todas as suas imagens. Usado quando
    um paciente tem várias imagens, que não são independentes (teste do Kermany: 624 imagens de 427
    pacientes).
- **Teste de hipótese, H0, p-valor** — H0 é a hipótese de "nenhum efeito". O p-valor é a chance de
  ver um resultado tão extremo se H0 fosse verdadeira. p pequeno = evidência contra H0.
- **Teste de permutação** — embaralha os rótulos muitas vezes para obter a distribuição sob H0.
- **Correção de Holm** — ajusta os p-valores quando se fazem muitos testes, para não achar
  "efeitos" por acaso.
- **Mann-Whitney / Wilcoxon** — testes que comparam dois grupos pelos postos, sem supor
  normalidade. O de Wilcoxon é a versão pareada.
- **Qui-quadrado (χ²) / exato de Fisher** — testam a associação entre variáveis de categorias. O
  de Fisher serve para amostras pequenas.
- **V de Cramér** — força da associação entre categorias, de 0 a 1.
- **Correlação de Spearman (ρ)** — correlação entre os postos de duas variáveis, de −1 a 1.
- **Teste de Kolmogorov-Smirnov (KS)** — compara duas distribuições inteiras. A estatística KS é a
  maior distância entre as duas curvas acumuladas: 0 = iguais, 1 = totalmente separadas.
- **τ e W de Kendall** — concordância entre ordenações.
  - O **τ** compara duas ordenações.
  - O **W** compara várias.
- **Índice de Jaccard** — sobreposição de dois conjuntos: tamanho da interseção dividido pelo
  tamanho da união.
- **Friedman + Nemenyi** — comparam vários modelos ao longo de vários folds pelos postos (Demšar
  2006).
- **Teste t corrigido de Nadeau-Bengio** — teste t que corrige a dependência entre os folds de uma
  validação cruzada (os treinos se sobrepõem).
- **Teste t bayesiano e ROPE** — dão a **probabilidade** de um modelo ser melhor, pior ou
  equivalente. A ROPE (*região de equivalência prática*, ±0,01 de AUC) define o que é
  "equivalente".
- **Teste de DeLong** — compara as AUCs de dois modelos avaliados nas mesmas pessoas.
- **Teste de McNemar** — compara os acertos e erros de dois classificadores nos mesmos casos (etapa
  5.4).

## 9. Explicabilidade (XAI)

### Conceitos
- **XAI (inteligência artificial explicável)** — métodos que mostram **por que** o modelo deu uma
  resposta.
- **Explicação global / local** — a global descreve o comportamento geral do modelo; a local
  explica a previsão de **um** paciente.
- **Associação × causalidade** — o que o modelo usa é associação nos dados, e não causa. As
  explicações descrevem o **modelo**, não a biologia.
- **Margem / logit** — a "nota" do modelo antes de virar probabilidade. Nas redes do projeto, a
  margem é a diferença entre os dois logits. Margem 0 = p de 0,5; margens grandes = certeza alta.

### SHAP
- **SHAP (*SHapley Additive exPlanations*)** — divide a previsão entre as variáveis usando os
  **valores de Shapley** da teoria dos jogos: quanto cada variável "contribuiu" para afastar a
  previsão da média.
  - **Aditividade:** a média (φ0) mais a soma das contribuições é exatamente igual à previsão do
    modelo, na escala de log-odds.
  - **TreeSHAP, LinearSHAP, KernelSHAP:** algoritmos para modelos de árvore, para modelos lineares
    e para qualquer modelo (aproximado), respectivamente.
  - **Background / *interventional*:** o conjunto de referência que define a "média", e o modo de
    simular a ausência de uma variável.
- **Gráficos do SHAP:**
  - **beeswarm:** um ponto por paciente e por variável;
  - **barras:** importância média;
  - **dependência:** a contribuição em função do valor da variável;
  - **waterfall:** a explicação de um paciente, passo a passo.

### LIME e efeitos das variáveis
- **LIME** — explica um caso perturbando-o aos poucos e ajustando um modelo linear simples (o
  **substituto**, *surrogate*) só na vizinhança dele.
  - **Largura do kernel:** o tamanho dessa vizinhança.
  - **Fidelidade:** quão bem o substituto imita o modelo ali (R²).
  - **Estabilidade:** se a explicação se repete com outras sementes.
- **PDP (dependência parcial)** — curva da previsão média ao variar uma variável. Engana quando as
  variáveis são correlacionadas.
- **ALE (efeitos locais acumulados)** — alternativa ao PDP que funciona com variáveis
  correlacionadas.

### Explicações em imagens
- **Mapa de calor / saliência** — imagem que destaca as regiões que mais pesaram na decisão.
- **Grad-CAM** — mapa de calor de uma CNN calculado com os gradientes da última camada convolucional
  (Selvaraju et al. 2017). A resolução é grosseira (7×7) e é ampliada para o tamanho da imagem.
  - **No projeto (5.5):** calculado sobre a margem (evidência a favor de pneumonia) e promediado
    nas 3 sementes. Nos acertos e nos erros, aponta para os campos pulmonares.
- **Camada-alvo** — a camada convolucional cujos mapas o Grad-CAM combina (a última, em geral).
- **Mapa nulo** — Grad-CAM todo zero: a rede não encontrou nenhuma evidência a favor da classe.
  Ocorre em radiografias normais e é exibido como "nenhuma evidência localizada".
- **Massa do mapa** — o mapa normalizado para somar 1, como uma distribuição. Permite medir que
  fração da evidência está em cada região (bordas, centro).
- **Teste de sanidade por randomização** — embaralha os pesos da rede. Se o mapa de calor não
  mudar, o método não explica o modelo (Adebayo et al. 2018). O Guided Backprop e o Guided
  Grad-CAM falham nesse teste.
  - **Randomização em cascata:** reinicializa os pesos do topo (cabeça) para a base, um bloco por
    vez, comparando o mapa a cada passo. **No projeto (5.5):** a correlação cai a ~0 já no
    primeiro passo; aprovado.
- **Oclusão** — explicação que cobre (aqui, borra) uma região por vez e mede quanto a saída muda.
  Não usa gradientes; serve de segundo método para conferir o Grad-CAM (Zeiler & Fergus 2014).
- **SSIM (índice de similaridade estrutural)** — compara duas imagens pela estrutura local (0 a 1).
- **Explicação plausível × correta** — um mapa que aponta para o lugar "certo" (os pulmões) não
  prova que a decisão foi tomada pelo motivo certo.
  - **No projeto (5.5):** faixas cinza fora dos pulmões viram a decisão, e o mapa passa a mostrar
    evidência dentro dos pulmões (T31).
- **Mapa de referência (linha de base) da localização** — mapa que não olha a imagem (uniforme
  ou a média das caixas do treino). **No projeto (5.6):** sem ajuste, o Grad-CAM localiza pior que a
  média das caixas (*pointing game* 0,29 × 0,58); com ajuste fino, melhor (0,76).
- **IoU, *pointing game*, energia na caixa** — medem se o mapa de calor cai dentro da caixa do
  radiologista:
  - **IoU:** sobreposição entre o mapa e a caixa;
  - ***pointing game*:** se o ponto mais quente está dentro da caixa;
  - **energia na caixa:** a fração do "calor" que fica dentro dela.

## 10. Redes neurais e visão computacional

### Estrutura de uma rede
- **Visão computacional** — área que ensina computadores a interpretar imagens.
- **Rede neural** — modelo formado por camadas de unidades simples conectadas por **pesos**.
- **Aprendizado profundo (*deep learning*)** — redes com muitas camadas.
- **CNN (rede neural convolucional)** — rede especializada em imagens. Aplica pequenos filtros
  (**convoluções**) que detectam bordas, texturas e, nas camadas finais, formas complexas.
- **Mapa de ativação / característica (*feature map*)** — a saída de uma camada convolucional.
- **Backbone / extrator de características** — a parte da rede que transforma a imagem num vetor
  de características.
- **Cabeça (*head*)** — a camada final que transforma as características na decisão.
  - **No projeto:** um dropout de 0,3 seguido de uma camada linear de 2 saídas, iniciada com zeros.

### As três arquiteturas
- **ResNet-50** — rede de 50 camadas com **conexões residuais**, atalhos que somam a entrada à
  saída de um bloco e facilitam o treino de redes profundas (He et al. 2016). Tem 23,5 milhões de
  parâmetros.
- **DenseNet-121** — rede de 121 camadas em que cada camada recebe as saídas de **todas** as
  anteriores (Huang et al. 2017). Tem 7,0 M de parâmetros, mas usa mais memória.
- **EfficientNet-B0** — rede que equilibra profundidade, largura e resolução de forma otimizada
  (Tan & Le 2019). Tem 4,0 M de parâmetros e é a mais rápida das três.

### Aprendizado por transferência
- **ImageNet** — base com ~1,2 milhão de fotos de 1.000 categorias. As redes vêm **pré-treinadas**
  nela.
- **Pré-treino / pesos do ImageNet** — o ponto de partida: a rede já sabe reconhecer bordas e
  texturas.
- **Transfer learning (aprendizado por transferência)** — reaproveitar uma rede pré-treinada numa
  tarefa nova.
- **Fine-tuning (ajuste fino)** — continuar o treino da rede pré-treinada na tarefa nova, com taxa
  de aprendizado pequena.
- **Congelar** — impedir que uma parte da rede mude durante o treino.
- **Linear probe (sonda linear)** — treinar **só** a cabeça, com o backbone congelado o tempo
  todo (como em Kermany 2018).
  - **No projeto (5C.2, candidato L):** regressão logística sobre os 1.024 traços da
    TorchXRayVision. Se funcionar, mostra que os traços aprendidos em adultos de vários hospitais
    já separam a pneumonia infantil.
- **TorchXRayVision** — biblioteca com redes pré-treinadas **em radiografias de tórax** de vários
  hospitais (Cohen et al. 2022), em vez de fotos do ImageNet. O peso usado, `densenet121-res224-all`,
  é uma DenseNet-121 com 18 saídas (uma delas "Pneumonia"), treinada em sete bases públicas de
  adultos.
  - **No projeto (5C.2a):** entra pelo mesmo cache e pelo mesmo laço de treino das outras redes;
    a conversão de escala fica dentro da rede (`cxr_pretrained.to_xrv_range`).
- **Segmentação** — classificar cada pixel da imagem (pulmão, coração, coluna...), em vez da
  imagem inteira. O resultado é uma **máscara**: uma imagem do mesmo tamanho que marca onde está
  cada estrutura.
- **PSPNet** — rede de segmentação que olha a imagem em várias escalas ao mesmo tempo (Zhao et
  al. 2017).
  - **No projeto (5C.2c):** a PSPNet da TorchXRayVision, treinada com anotações anatômicas do
    ChestX-Det (Lian et al. 2021; imagens do NIH), marca os dois pulmões para o recorte.
- **Recorte do campo pulmonar** — cortar a radiografia em volta dos pulmões antes de entregá-la
  à rede, para que ela não use o que está fora deles (letras, aparelhos, abdome, bordas).
  - **No projeto (5C.2c):** o quadrado pré-registrado (Lc) quase não recortava; venceu a **caixa
    justa** (Lj): o menor retângulo que contém os dois pulmões, com 10% de margem, reduzido para
    224 × 224. Imagem com máscara implausível entra inteira.
- **Adendo ao pré-registro** — mudança no protocolo gravada com data e hora **antes** de ver o
  resultado que ela afeta, com o motivo por escrito. É legítimo, mas precisa ser declarado: o
  leitor deve saber o que foi decidido antes e o que veio depois.
  - **No projeto (D5C.7):** a caixa justa entrou depois de ver as caixas do treino e antes de
    qualquer AUC com recorte.
- **Componente conexo** — um "pedaço" contínuo de uma máscara. Ficar só com o maior descarta
  manchas soltas que a segmentação marcou por engano.
- **Controle de qualidade da máscara** — regras fixadas antes de segmentar que dizem se uma
  máscara é plausível (no projeto: dois pulmões, cada um com ≥ 2% da imagem, do lado certo, e área
  somada entre 10% e 70%).
- **Treino em dois estágios** — primeiro só a cabeça (3 épocas), depois a rede inteira.
  - **No projeto:** a estratégia vencedora da etapa 5.2.

### Saídas e perda
- **Logit** — a saída "crua" da rede, antes de virar probabilidade.
- **Softmax / sigmoide** — funções que transformam logits em probabilidades. A sigmoide é a versão
  para duas classes.
- **Perda (*loss*)** — número que mede o quanto a rede erra. O treino tenta diminuí-lo. No projeto,
  é a entropia cruzada com pesos de classe.

### O treino
- **Gradiente / retropropagação (*backpropagation*)** — o gradiente indica em que direção mudar
  cada peso para reduzir a perda; a retropropagação é o algoritmo que o calcula.
- **Otimizador** — a regra que atualiza os pesos a partir do gradiente.
  - **Adam:** ajusta o passo de cada peso automaticamente.
  - **AdamW:** o Adam com o *weight decay* aplicado de forma correta (Loshchilov & Hutter 2019).
- **Taxa de aprendizado (*learning rate*)** — o tamanho do passo de cada atualização.
  - **No projeto:** 1e-4 = 0,0001 no backbone e 1e-3 = 0,001 na cabeça.
- **Aquecimento (*warmup*)** — a taxa começa em zero e cresce aos poucos.
- **Decaimento em cosseno** — depois, a taxa cai suavemente até zero, como uma curva de cosseno.
- **Weight decay** — regularização que puxa os pesos levemente para zero a cada passo.
- **Dropout** — desliga ao acaso parte das conexões durante o treino (30% no projeto), para a rede
  não depender de poucas pistas.
- **BatchNorm (normalização em lote)** — camada que padroniza as ativações. Ela guarda médias e
  variâncias acumuladas, que precisam ficar fixas quando o backbone está congelado.
- **Modo de treino × modo de avaliação** — no treino, o dropout está ligado e a BatchNorm se
  atualiza; na avaliação, os dois ficam fixos.

### Lotes, épocas e parada
- **Lote (*batch*)** — grupo de imagens processadas juntas (32 no projeto).
- **Passo** — uma atualização dos pesos, feita a cada lote.
- **Época** — uma passada completa por todo o treino.
- **Early stopping (parada antecipada)** — interrompe o treino quando a validação para de melhorar
  e guarda os pesos da melhor época (Goodfellow et al., §7.8).
  - **Paciência:** quantas épocas sem melhora se toleram (7 no projeto).
  - **Teto:** o número máximo de épocas (30).
- **Checkpoint** — arquivo com os pesos salvos de uma época (`best.pt` = a melhor).

### Dados e testes de sanidade
- **Data augmentation (aumento de dados)** — pequenas variações aleatórias nas imagens de treino,
  para a rede aprender o que não muda.
  - **No projeto:** rotação de ±10°, deslocamento, zoom e brilho/contraste, sem espelhar.
- **Aumentação que imita outros aparelhos** — variações que simulam como a mesma radiografia
  sairia de outro equipamento: outra curva de resposta (gama), outro contraste, outro foco
  (borramento ou nitidez), outro ruído e outro enquadramento.
  - **No projeto (5C.2d):** como a rede da sonda linear é congelada, a aumentação entrou pelos
    traços de 4 cópias alteradas de cada imagem de treino. Ajudou no sentido Kermany → VinDr e
    prejudicou mais no VinDr → Kermany; pela regra pré-registrada, não entrou (D5C.9).
- **Correção de gama** — trocar cada tom de cinza x por x^γ. Com γ < 1 a imagem clareia nos tons
  escuros; com γ > 1 escurece. Aparelhos diferentes têm curvas de resposta diferentes.
- **Máscara de nitidez (*unsharp masking*)** — realçar bordas somando à imagem a diferença entre
  ela e uma versão borrada dela: x + a·(x − borrada(x)).
- **Cópias no mesmo fold (validação cruzada agrupada por imagem)** — quando o treino tem cópias
  aumentadas, a imagem e as suas cópias precisam cair no mesmo fold. Senão, o fold de validação
  vê "a mesma radiografia" que o treino e a AUC interna fica otimista.
  - **No projeto (5C.2d):** com rótulos sorteados e cópias espalhadas, a AUC interna passou de
    0,9; agrupando, voltou para perto de 0,5.
- **Caminho bifurcado (*garden of forking paths*)** — mudar a regra de análise depois de ver os
  dados, escolhendo, entre várias formas razoáveis, a que dá o resultado mais bonito.
  - **No projeto (5C.2d):** a aumentação ganhou justamente no sentido do teste principal;
    escolher por esse sentido agora seria um caminho bifurcado. Vale a regra pré-registrada
    (média dos dois sentidos).
- **Treinos somados (*pooling*)** — treinar um único modelo com os dados de vários hospitais
  juntos.
  - **No projeto (5C.2e):** a sonda linear com Kermany + VinDr manteve a AUC dentro de cada
    hospital (0,987 e 0,819), igual à dos modelos de um hospital só.
- **Limiar por sensibilidade-alvo** — o maior limiar que ainda acerta a fração pedida dos
  positivos (no projeto, 90%), como numa triagem. Com dois hospitais, fica o menor dos dois, para
  a meta valer nos dois.
  - **No projeto (5C.2e):** +1,55 no Kermany e −3,11 no VinDr; o −3,11 derruba a especificidade
    no Kermany para 0,35.
- **Atalho da prevalência do hospital** — com hospitais de prevalências diferentes, um modelo que
  só reconhece o hospital já ordena bem os casos somados. Por isso a AUC de vários hospitais
  somados engana; mede-se a AUC dentro de cada hospital (Zech et al. 2018).
  - **No projeto (5C.2e):** só a prevalência do hospital dá AUC 0,794 nas validações somadas.
- **Comparador fixado por hash** — as predições do modelo antigo, já gravadas, entram na comparação
  sem ser recalculadas, e o SHA-256 do arquivo fica no pré-registro. Assim ninguém pode trocar o
  número do comparador depois.
- **Regra de substituição** — condições, fixadas antes do teste, para trocar o modelo da
  ferramenta por um novo.
  - **No projeto (5C.1c):** S1 a receita nova generaliza melhor; S2 AUC ≥ 0,95 no Kermany; S3
    aprovado no VinDr; S4 o mesmo limiar serve nos dois hospitais.
- **Desfecho provável registrado** — escrever no pré-registro o que a validação já sugere (por
  exemplo, "não deve substituir"), para que um resultado ruim não seja reinterpretado depois.
- **Leitura em duas fases (margens antes dos rótulos)** — primeiro o modelo dá a nota de cada
  imagem do teste, sem nenhum rótulo à vista, e essas notas são trancadas por SHA-256; só depois
  os rótulos entram. Assim não dá para mexer no modelo depois de saber quem acertou.
  - **No projeto (5C.3):** margens trancadas às 16:31:40, rótulos lidos às 16:32:05.
- **O limiar não viaja** — um modelo pode ordenar bem os casos num hospital novo (boa AUC) e mesmo
  assim errar o ponto de corte, porque a escala da nota muda com o aparelho e a população.
  - **No projeto (5C.3):** a receita nova ordenou melhor o VinDr (AUC 0,768 contra 0,698), mas no
    limiar do Kermany achou só 9% das pneumonias. Por isso a validação local (7.8c).
- **Grad-CAM devolvido à imagem inteira** — quando a rede vê só um recorte (aqui, os pulmões), o
  mapa é colocado de volta no lugar do recorte, com zero fora dele, para comparar com caixas
  marcadas na imagem inteira.
  - **No projeto (5C.3):** pico dentro da caixa em 45% das pneumonias do VinDr (modelo final),
    contra 0% do modelo atual da ferramenta.
- **Teste gasto** — um conjunto de teste lido muitas vezes deixa de ser uma prova independente:
  cada leitura vaza um pouco de informação para as decisões seguintes (Dwork et al. 2015).
  - **No projeto (5C.3):** o teste do VinDr, lido na 5.9d, na 5.9e e na 5C.3, não serve mais para
    escolher nada.
- **Teto do limiar (oráculo)** — a melhor combinação de sensibilidade e especificidade que o
  modelo daria se o limiar fosse escolhido olhando o próprio teste. Não é resultado: mostra se a
  falha é do limiar (ajustável) ou da ordem dos casos (só um modelo melhor resolve).
  - **No projeto (5C.4):** no VinDr, com sensibilidade 0,85, nenhum modelo passa de
    especificidade 0,67; a falha é de discriminação.
- **Limiar por hospital** — ponto de corte ajustado numa amostra rotulada de cada hospital, em vez
  de um único para todos, porque a escala da nota muda com o aparelho e a população.
  - **No projeto (5C.4 → 7.8c):** com o limiar do próprio Kermany, o modelo final teria
    sensibilidade 0,90 e especificidade 0,92 lá; com o limiar único, só 0,30 de especificidade.
- **Validação local** — medir o modelo numa amostra rotulada do próprio hospital antes de usá-lo
  lá, em vez de confiar só no teste de outro lugar (Youssef et al. 2023).
  - **No projeto (7.8c.1):** no Kermany o módulo pediátrico "serve"; no VinDr, "não serve"
    (AUC 0,689), mesmo com o limiar corrigido.
- **Validação cruzada do limiar** — o limiar é escolhido em parte da amostra e testado na parte
  que ficou de fora, em rodízio; assim a sensibilidade e a especificidade não ficam otimistas por
  terem sido medidas nas mesmas imagens que escolheram o limiar.
- **Recalibração logística** — ajustar só dois números (a, b) para que a probabilidade exibida,
  σ(a + b·margem), volte a corresponder à frequência real de doença no hospital, sem mexer no
  modelo (Steyerberg 2019).
  - **No projeto (7.8c.1):** no VinDr, o erro de calibração (ECE) caiu de 0,113 para 0,008.
- **Perfil do hospital** — arquivo com o limiar, a recalibração e a taxa esperada de alertas de
  um hospital, preso ao SHA-256 do modelo validado; se o modelo mudar, o perfil deixa de valer.
- **Monitoramento da taxa de alertas** — contar quantos exames o modelo sinaliza a cada janela
  (aqui, 100) e avisar quando o número sai da faixa esperada; uma mudança pode indicar outro
  aparelho, outra população ou defeito (Sculley et al. 2015).
- **Recusa por hospital** — quando a validação local reprova o módulo num hospital, a ferramenta
  não calcula nem mostra a leitura ali, para que um número sem validade não seja tomado como
  válido.
  - **No projeto (7.8c.2):** com o perfil de demonstração do VinDr, a tela mostra só "módulo não
    usado neste hospital" e o motivo (AUC 0,689).
- **Troca sensibilidade × especificidade** — subir o limiar reduz os alarmes falsos (mais
  especificidade) e deixa passar mais doentes (menos sensibilidade); descer faz o contrário. A AUC
  não muda: só se escolhe outro ponto da mesma curva ROC.
  - **No projeto (7.13):** no perfil de demonstração do Kermany, a meta 0,95 em vez de 0,90 achou
    185 das 195 pneumonias em vez de 176 (validação cruzada), ao custo de 4 alarmes falsos em
    117 normais em vez de 3.
- **Limiar do módulo × limiar do hospital** — o limiar do módulo é o do treino, onde as regras e
  os números dos alertas foram medidos; o do hospital vem da validação local e decide o
  resultado ali. Uma regra só vale no limiar em que foi medida.
  - **No projeto (7.13, D7.39):** o desacordo das 3 redes ("erro de 47% contra 9%") foi medido no
    limiar do módulo; por isso continua julgado nele mesmo quando o hospital tem limiar próprio.
- **Desacordo entre as redes** — as redes do conjunto, treinadas com sementes diferentes, ficam
  de lados diferentes do limiar. É um sinal de incerteza do caso: na validação do módulo
  pediátrico, o erro foi de 47% quando discordam e de 9% quando concordam (D5.27).
- **WCAG 2.2 AA** — diretrizes de acessibilidade para conteúdo web do W3C (2023); o nível AA é o
  piso usual em serviços públicos e de saúde.
  - **No projeto (7.9):** verificado critério a critério em `docs/acessibilidade/`.
- **Refluxo (1.4.10)** — a página precisa caber numa largura de 320 px sem rolagem horizontal
  (equivale a ampliar 400% numa tela comum); tabelas podem rolar dentro do próprio quadro.
- **Foco não encoberto (2.4.11)** — o elemento que recebe o teclado não pode ficar escondido
  atrás de uma barra fixa ou de outro conteúdo.
- **axe-core** — biblioteca que testa regras automáticas de acessibilidade na página real; acha
  só parte dos problemas, por isso entra junto com teclado e inspeção.
  - **No projeto (7.9):** 81 verificações, 0 violações, depois de corrigir os oito defeitos que
    ela e as outras verificações acharam.
- **Teste de ponta a ponta** — teste que usa o sistema inteiro de verdade (servidor, modelos,
  navegador), agindo como um usuário: clica, digita, envia arquivos e confere o que aparece.
  - **No projeto (7.10):** os 31 casos de `casos_teste/` passam pela tela no Edge.
- **Regressão visual** — comparar capturas de tela com imagens de referência aprovadas, para
  perceber quando uma mudança altera a aparência sem querer.
- **Deslocamento de layout** — conteúdo que muda de lugar enquanto a pessoa interage; um clique
  pode cair no lugar errado.
  - **No projeto (7.10):** o aviso "fora da faixa" empurrava a linha de baixo no meio do clique;
    agora o espaço fica reservado.
- **Passada de leitura** — ler o texto de cada tela como um usuário cético, procurando
  contradições, jargão e textos de rascunho que nenhuma ferramenta automática percebe.
  - **No projeto (7.11):** achou o alerta "Resultado negativo não exclui pneumonia" sobre
    resultados positivos e os códigos internos (D5.73, 5.9b) no resumo para o clínico.
- **Árvore de acessibilidade** — a versão da página que o navegador entrega ao leitor de tela:
  papéis, nomes, estados e ordem. Ler essa árvore mostra o que será anunciado.
- **Carimbo de origem** — resumo criptográfico (SHA-256) das fontes, gravado junto do que foi
  compilado; se as fontes mudarem sem nova compilação, a conferência falha.
  - **No projeto (7.11):** `web/dist/origem.json`, conferido por `tests/test_web_dist.py`.
- **Estiramento anisotrópico (augmentation de proporção)** — esticar a imagem num eixo e encolher
  no outro, mudando a forma sem mudar a área. O que sai da moldura é recortado; o que falta é
  preenchido.
  - **No projeto (5.4b):** fator s entre 1/1,6 e 1,6, para a rede deixar de usar a forma do tórax.
- **Forma aparente** — a forma do tórax como a rede a vê, depois de a imagem ser esticada para o
  quadrado. Depende da proporção original da radiografia, e não só da anatomia.
- **Reamostragem de um fator de confusão** — sortear de novo, no treino, uma característica
  espúria com a mesma distribuição nas duas classes, para ela deixar de informar o rótulo.
  - **No projeto (5.4b):** cada imagem ganhou a forma aparente de outra, sorteada de uma classe
    escolhida com chance igual.
- **Estiramento sem preenchimento (recorte)** — esticar só o eixo que precisa crescer e recortar
  o excesso, sem criar regiões vazias.
  - **No projeto (5.4c):** substituiu o preenchimento preto, que tinha virado atalho.
- **Faixas lisas aleatórias** — augmentation que pinta, ao acaso e com tom aleatório, faixas
  uniformes nas bordas da imagem, para a rede deixar de usar bordas lisas como pista.
  - **No projeto (5.4c):** metade das imagens de treino recebe faixas de 2% a 20% da largura ou
    altura.
- **Preenchimento (*padding*)** — o valor colocado onde a transformação deixa a imagem sem
  conteúdo: preto, cinza, ruído ou repetição da borda. Pode virar um atalho se acompanhar a classe.
- ***Random erasing* / *Cutout*** — augmentation que apaga um retângulo aleatório da imagem,
  forçando a rede a usar a imagem inteira (Zhong et al. 2020; DeVries & Taylor 2017).
- **Normalização ImageNet** — ajustar o brilho dos pixels com a média e o desvio que os pesos
  pré-treinados esperam.
- **224×224** — tamanho de entrada nativo das três redes, em pixels.
- **Inicialização zerada da cabeça** — começar a cabeça com pesos zero. A rede então começa com
  p = 0,5 para tudo e perda = ln 2 (Kolesnikov et al. 2020, BiT).
- **Decorar um lote (*overfit one batch*)** — teste de sanidade: a rede tem de conseguir decorar
  32 imagens. Se não consegue, há erro no código (Goodfellow et al., §11.5).
- **Rótulos sorteados** — treinar com rótulos aleatórios mostra que a rede decora até ruído, e
  portanto que acertar o treino não prova nada (Zhang et al. 2017).
- **Subconjunto de treino em modo de avaliação** — 1.000 imagens fixas do treino, avaliadas a cada
  época sem augmentation nem dropout, para medir a distância treino × validação.

## 11. Imagens: formatos e processamento

- **Pixel** — o menor ponto de uma imagem. **Tons de cinza**: um valor de 0 (preto) a 255
  (branco). **RGB**: três valores (vermelho, verde, azul).
  - **No projeto:** todas as imagens são convertidas para cinza.
- **8 bits** — cada pixel guarda 256 níveis.
- **Proporção (*aspect ratio*)** — largura dividida pela altura da imagem.
  - **No projeto:** as pneumonias do Kermany são mais largas (mediana 1,49) que as normais (1,22).
    Como toda imagem é esticada para um quadrado de 256×256, a proporção vira a **forma** do tórax
    que a rede vê.
- ***Letterbox*** — preservar a proporção preenchendo as sobras com faixas pretas. Evita a
  distorção, mas a largura das faixas também revela a proporção.
- **Colimação / bordas lisas** — o aparelho limita o feixe de raio-X a uma região, e a imagem fica
  com faixas uniformes nas bordas; a digitalização também pode criar molduras.
  - **No projeto (5.4b):** 40% das normais do treino do Kermany têm bordas laterais lisas, contra
    8% das pneumonias (atalho T30).
- **DICOM** — formato padrão de imagens médicas, com a imagem e os metadados do exame. O RSNA usa
  esse formato.
  - **MONOCHROME2:** convenção do DICOM em que o maior valor é o branco.
- **JPEG** — formato com **compressão com perdas**: descarta detalhes finos e deixa uma
  "assinatura" que pode virar atalho.
  - **Quantização:** a etapa do JPEG que arredonda os detalhes.
- **PNG** — formato **sem perdas**. É o do cache do projeto.
- **Cache 256 px** — cópia de todas as imagens já em cinza e em 256×256, para o treino não refazer
  esse trabalho.
- **Redimensionamento por área** — reduz a imagem calculando a média dos pixels de cada região. É
  suave e apaga o ruído do JPEG.
- **Histograma** — gráfico de quantos pixels há em cada nível de cinza.
- **Contraste** — diferença entre as regiões claras e escuras.
- **HE (equalização de histograma)** — redistribui os tons de cinza para usar toda a faixa de 0 a
  255. Aumenta o contraste global.
- **CLAHE (equalização adaptativa com limite de contraste)** — faz a equalização em pequenas regiões
  (grade de 8×8), com um **limite de recorte** (*clip limit*, testado com 1, 2 e 3) que evita
  exagerar o ruído (Zuiderveld 1994).
  - **No projeto:** a etapa 5.2 não encontrou ganho, e o modelo final usa a imagem **sem realce**.
- **Hash (SHA-256)** — "impressão digital" de um arquivo: muda totalmente com qualquer alteração.
  - **Hash do primeiro download:** quando o autor não publica o hash, registra-se o do primeiro
    download. Isso não prova que o arquivo é o original; garante que todas as execuções seguintes
    usem o **mesmo** arquivo. Usado no peso da TorchXRayVision (5C.2a).
  Serve para provar que o arquivo é o mesmo e para achar duplicatas exatas.
- **pHash (hash perceptual)** — impressão digital da **aparência** da imagem, que serve para achar
  imagens parecidas. Em radiografias de tórax, só a igualdade exata é confiável.
  - **No projeto:** no VinDr-PCXR (5.9e), a distância ≤ 4 marcou 9,4% do teste como "duplicata" do
    treino, mas os pares eram crianças diferentes com enquadramento parecido (sexo coincidindo só
    pelo acaso).
- **Adaptação de domínio (*domain adaptation*)** — retreinar ou ajustar um modelo com dados do
  local onde ele vai ser usado. No projeto (5.9e), treinar com o Kermany e o VinDr juntos subiu o
  AUC no VinDr de 0,69 para 0,85 sem perder o Kermany.
- **Esquecimento catastrófico (*catastrophic forgetting*)** — perda do que o modelo sabia sobre os
  dados antigos quando é treinado com dados novos. Treinar com as duas fontes juntas evita isso; no
  projeto, o modelo adaptado manteve AUC 0,987 no Kermany.
- **Teste de fumaça (*smoke test*)** — rodada curta e barata do código completo (poucas épocas,
  poucos dados) só para ver se tudo funciona de ponta a ponta antes da rodada longa. O resultado
  dele não é usado em nenhuma decisão.
- **Ponto de operação por população** — com outra prevalência e outro equipamento, as margens do
  modelo mudam de escala, e o limiar escolhido numa população não serve na outra. No projeto, o
  limiar do VinDr derrubou a especificidade no Kermany de 0,86 para 0,68.
- **Duplicata / quase-duplicata** — imagem repetida (idêntica) ou quase idêntica.
- **Sonda (*probe*)** — classificador simples usado para testar se uma informação (por exemplo, a
  compressão) separa as classes. Se separa, há risco de atalho.
- **Interpolação bilinear** — modo de calcular pixels intermediários ao girar ou redimensionar.

## 12. Computação e engenharia de software

### Hardware e desempenho
- **GPU (placa de vídeo)** — processador paralelo que acelera o treino das redes. O projeto usa uma
  NVIDIA RTX 3050 Laptop.
- **VRAM** — a memória da GPU (4 GB aqui). Limita o tamanho do lote.
- **CUDA / cuDNN** — software da NVIDIA para programar a GPU e a biblioteca de operações de redes
  neurais.
- **CPU / RAM** — o processador principal e a memória principal do computador.
- **AMP (precisão mista) / fp16 / float32 / float64** — números com 16, 32 ou 64 bits. Treinar em
  16 bits economiza memória e tempo; 64 bits dá mais precisão.
  - **GradScaler:** evita que gradientes pequenos virem zero em fp16 e pula os passos com valores
    inválidos.
  - **No projeto (6.2):** em fp16 até o tamanho do lote muda a margem (até 1/32); a ferramenta
    prevê em float32 (D6.4).
- **ULP (*unit in the last place*)** — a distância entre um número e o próximo que o formato
  consegue representar. Cresce com o valor: em float16, entre 32 e 64 o passo é 1/32.
- **Saturação numérica** — quando um número fica tão perto de 1 (ou de 0) que o computador o
  arredonda para exatamente 1.
  - **No projeto:** em float32 a probabilidade vira 1,0 a partir de margem ≈ 17. Por isso a AUC é
    calculada sobre a margem.
- **OOM (*out of memory*)** — erro de memória esgotada.
  - **Sysmem fallback:** no Windows, a GPU passa a usar a RAM em silêncio, e o treino fica muito
    mais lento.
- **img/s** — imagens processadas por segundo, a medida de velocidade.
- **DataLoader / workers** — componente que lê e prepara os lotes de imagens em paralelo (4
  processos, os *workers*).
- **channels_last** — formato de memória alternativo que, nesta GPU, deixou o treino ~9× mais lento.

### Ferramentas
- **Python** — a linguagem do projeto.
  - **PyTorch / torchvision:** redes neurais e modelos pré-treinados.
  - **scikit-learn:** modelos e ferramentas de ML clássico.
  - **OpenCV:** processamento de imagens.
  - **pydicom:** leitura de DICOM.
  - **SHAP / LIME:** explicações.
  - **pandas / NumPy:** tabelas e cálculo numérico.
  - **Matplotlib:** gráficos.
- **uv / `uv.lock`** — gerenciador de pacotes Python e o arquivo que trava as versões exatas.
- **Jupyter notebook (`.ipynb`)** — documento com código, resultados e texto intercalados.
- **`src/tcc_diag/`** — o código reutilizável do projeto (módulos Python), chamado pelos notebooks.
- **Streamlit** — biblioteca para criar a interface web da ferramenta.
- **Pydantic** — valida os dados de entrada da interface (faixas plausíveis, tipos).
  - **No projeto (7.1):** dois níveis. Valor implausível → erro com mensagem em português;
    valor plausível, mas fora do visto no treino → estimativa com aviso de extrapolação.
- **Alerta × nota (interface)** — o alerta (em destaque) fica para condições em que o erro do
  modelo é comprovadamente maior; a nota (discreta) informa sem disputar a atenção (D7.8).
- **Rampa sequencial** — escala de cor de um só tom, do claro ao escuro, para intensidade (como
  no mapa do Grad-CAM). O arco-íris (*jet*) distorce a leitura e não é usado.
- **Paleta divergente** — duas cores opostas a partir de um zero (aqui, azul = diminui o risco e
  vermelho = aumenta).
- **Profundidade de bits** — quantos tons de cinza a imagem pode ter: 8 bits = 256 tons; 12 ou
  16 bits = milhares. Radiografias de equipamento costumam ter mais de 8 bits e precisam de uma
  janela para virar 8 bits.
- **Latência (p95)** — tempo de resposta; o p95 é o tempo abaixo do qual ficam 95% das
  respostas (mais exigente que a média).
- **API** — a "porta" por onde a interface pede as análises ao Python; aqui, local (só no
  próprio computador).
- **Frontend / backend** — a parte que o usuário vê (no navegador) e a parte que calcula (no
  Python).
- **React / TypeScript / Vite** — biblioteca para montar interfaces, JavaScript com tipos e
  ferramenta que empacota a interface.
- **Fonte única (tabelas geradas)** — cada número do texto sai, por código, do arquivo onde foi
  medido, com a origem registrada (`14_valores.csv`). Evita que cópias feitas à mão divirjam.
- **dpi (pontos por polegada)** — quantos pixels cabem em 2,54 cm na impressão. A 300 dpi, uma
  figura de 16 cm precisa de 1.890 pixels de largura; com menos, fica borrada no papel.
- **PDF vetorial** — figura guardada como formas e texto, não como pixels: não perde nitidez em
  nenhum tamanho e o texto continua selecionável.
- **Gráfico de floresta (*forest plot*)** — um ponto por estudo ou avaliação, com uma linha
  horizontal para o IC, todos na mesma escala; mostra de uma vez onde as estimativas caem.
- **Gráfico de pontos ligados (*dumbbell*)** — dois pontos por item (antes e depois) ligados por
  uma linha; o comprimento da linha é a diferença.
- **Segunda codificação** — repetir numa forma (marcador, texto) a informação que a cor carrega,
  para quem não distingue as cores e para a impressão em tons de cinza.
- **booktabs / adjustbox (LaTeX)** — pacotes que dão às tabelas as linhas de qualidade editorial
  (`\toprule`, `\midrule`, `\bottomrule`) e que encolhem uma tabela larga até caber na página.
- **Componente controlado × não controlado (React)** — controlado: o campo mostra sempre o valor
  guardado pela página. Não controlado: o próprio campo guarda o valor. Trocar de um para o outro
  no meio do uso deixa a tela e os dados discordando. Foi o defeito do "Limpar ficha": a lista
  mostrava a opção antiga com a ficha vazia.
- **Busca pelas primeiras letras (*typeahead*)** — numa lista, digitar o começo do nome leva até
  a opção, como num seletor nativo. Com a lista fechada, a opção é escolhida na hora; aberta, o
  Enter confirma.
- **FastAPI** — biblioteca Python para criar a API; gera a documentação dos *endpoints* sozinha.
- **Persona** — retrato de um tipo de usuário pelo comportamento e pelo contexto (não pela
  idade ou pelo gênero); aqui, hipóteses a validar.
- **Jobs to be done (tarefas)** — o progresso que o usuário quer fazer numa situação: "quando…,
  quero…, para…".
- **Jornada do usuário** — os passos, pensamentos e sentimentos antes, durante e depois do uso.
- **Avaliação heurística** — especialista confere a interface contra regras conhecidas (as 10
  heurísticas de Nielsen), com gravidade de 0 a 4.
- **Arquitetura da informação** — como o conteúdo é organizado e nomeado (menus, páginas, ordem).
- **SUS (System Usability Scale)** — questionário de 10 itens que dá uma nota de 0 a 100 à
  usabilidade; 68 é a média, acima de 80 é considerado excelente.
- **Divulgação progressiva** — mostrar primeiro o essencial e deixar os detalhes a um clique.
- **Identidade visual** — o conjunto que faz a ferramenta ser reconhecível e coerente: nome,
  símbolo, cores, fontes, ícones e tom de voz, descritos num manual.
- **Design system** — as regras e peças reutilizáveis da interface (tokens e componentes), para
  que todas as telas sigam o mesmo padrão sem repetir decisões.
- **Token de design** — um valor de estilo com nome de papel (`--cor-texto`, `--raio-cartao`).
  Os componentes usam o nome, nunca o valor; trocar o tema muda só os valores.
- **Tema** — conjunto de valores dos tokens (escuro, claro, alto contraste). Aqui, o escuro é o
  padrão.
- **OKLCH** — forma de descrever uma cor por luminosidade (L), intensidade (C) e matiz (H) em
  que passos iguais parecem iguais ao olho; facilita montar escalas de cor coerentes.
- **Contraste (WCAG)** — razão entre a luminância do texto e a do fundo, de 1:1 a 21:1. Mínimo
  de 4,5:1 para texto comum (nível AA) e 7:1 no nível AAA; 3:1 para bordas e gráficos.
- **WCAG 2.2** — diretrizes internacionais de acessibilidade para a web (W3C); os níveis são A,
  AA e AAA.
- **Daltonismo (protanopia, deuteranopia)** — dificuldade de distinguir vermelho e verde (cerca
  de 8% dos homens). A paleta é testada por simulação para que pares importantes continuem
  distintos.
- **ΔE (delta E)** — distância entre duas cores; aqui em OKLab × 100. Abaixo de ~15, duas cores
  são difíceis de separar mesmo para quem vê todas as cores.
- **Paleta divergente** — duas cores opostas a partir de um ponto neutro (azul = diminui,
  vermelho = aumenta, no gráfico de contribuições).
- **Alto contraste** — modo de acessibilidade com texto ≥ 7:1 e bordas reforçadas.
- **Fonte variável / embutida** — um só arquivo com todos os pesos / fonte que acompanha a
  aplicação, em vez de vir da internet.
- **OFL (SIL Open Font License)** — licença livre de fontes: permite usar e redistribuir junto
  com a aplicação, mantendo o arquivo da licença.
- **SVG** — formato de imagem vetorial (desenhada por formas), nítida em qualquer tamanho; usado
  no símbolo e nos ícones.
- **Tom de voz** — o jeito de escrever da ferramenta (clínico, honesto, direto); a voz é
  constante, o tom muda com a situação (resultado, erro, alerta).
- **SPA (aplicação de página única)** — a interface carrega uma vez e troca de tela sem recarregar a
  página; os endereços (`/raio-x`) continuam funcionando se forem abertos direto.
- **Build (compilação da interface)** — transforma o código TypeScript em arquivos prontos para o
  navegador (`web/dist`); feito uma vez, com `npm run build`.
- **Node.js / npm** — ambiente que roda as ferramentas da interface e instalador dos pacotes dela
  (equivalentes, no lado web, ao Python e ao uv).
- **Vitest / Testing Library** — testes da interface; a Testing Library usa a tela como o usuário
  (procura botões e campos pelo nome visível), não pelo código interno.
- **Região *live* (anúncio)** — trecho da página que o leitor de tela lê sozinho quando muda (por
  exemplo, "Análise concluída").
- **Foco** — o elemento que recebe o teclado; o contorno de foco mostra onde ele está.
- **Teste manual** — pessoa usa o app com casos preparados e compara a tela com o resultado
  esperado (pasta `casos_teste/`). Complementa os testes automáticos: avalia a leitura humana
  da tela.
- **Teste de ponta a ponta (*end-to-end*)** — teste que usa a interface como o usuário (envia
  o arquivo, clica, lê a tela), passando por todas as camadas.
- **Camada de serviço** — código entre a interface e os modelos: valida a entrada, chama o
  modelo certo e devolve resultado, explicação e avisos. A interface só exibe; assim a lógica
  fica testável sem a tela (`src/tcc_diag/inference/`).
- **Extrapolação** — usar o modelo com valores fora da faixa vista no treino. O resultado pode
  parecer normal e ainda assim não ter base nos dados.
- **git / GitHub / commit / push** — controle de versões:
  - **commit:** um "salvamento" registrado;
  - **push:** o envio para o GitHub.
- **pytest / teste automatizado** — programas que verificam o código sozinhos.
  - **teste pulado (*skip*):** o teste não roda porque falta algo que ele exige (aqui, dados
    locais fora do git) e diz o motivo. Diferente de falha.
  - **`conftest.py`:** arquivo de configuração comum a todos os testes do pytest.
- **Cobertura de testes** — fração das linhas do código que é executada por algum teste. Não
  prova que o código está certo, mas mostra o que nunca foi exercitado. Meta do projeto: 80%.
- **Replay (reprodução das decisões)** — refazer, com o código atual e os arquivos guardados,
  cada escolha já congelada (limiar, temperatura, modelo escolhido) e cada número publicado, e
  exigir o mesmo resultado. No projeto, cobre toda a Fase 5 (`tests/test_phase5_replay.py`).
- **Orquestrador** — função que só coordena outras (o laço que treina cada semente, pula as já
  feitas e grava os resultados), sem fazer a conta principal.
- **ruff** — verificador de estilo e de erros comuns no código.
- **assert / verificação** — checagem dentro do notebook que interrompe a execução se algo estiver
  errado. As seções "✅ Verificações" usam esse recurso.
- **joblib / `.pt`** — formatos de arquivo para salvar o modelo tabular e os pesos das redes.

### Boas práticas
- **Artefato** — arquivo produzido pelo projeto: modelo salvo, tabela, figura.
- **Model card** — ficha do modelo: uso pretendido, dados, desempenho, limitações.

### Caminho até o produto (trabalho futuro)
- **Software como dispositivo médico (*Software as a Medical Device*, SaMD)** — software com
  finalidade médica (diagnóstico, por exemplo) que funciona sem fazer parte do hardware de um
  equipamento. No Brasil, regulado pela ANVISA (RDC 657/2022, específica, e RDC 751/2022, geral).
- **ISO 13485 / IEC 62304 / ISO 14971 / IEC 62366** — normas usuais de dispositivos médicos:
  sistema de gestão da qualidade; ciclo de vida do software; gestão de risco; usabilidade.
- **PACS** — o sistema do hospital que guarda e distribui as imagens (em DICOM).
- **HL7 / FHIR** — padrões de troca de dados clínicos entre sistemas; o resultado da ferramenta
  iria para o prontuário por eles.
- **Estudo com leitores (*reader study*)** — médicos laudam os mesmos exames com e sem a
  ferramenta; mede se ela melhora a decisão humana, e não só a do modelo.
- **Estudo prospectivo** — a ferramenta é usada em pacientes novos, no fluxo real, e os
  desfechos são acompanhados depois. Os estudos deste TCC são retrospectivos (dados já existentes).
- **Monitoramento pós-implantação** — acompanhar, no uso real, a proporção de positivos, a fração
  fora do domínio e o desempenho, para perceber quando o modelo degrada (por exemplo, com um
  aparelho novo).
- **Predições de referência (*golden predictions*)** — previsões guardadas para conferir que o
  modelo recarregado responde igual.
- **`state_dict`** — o dicionário com os pesos de uma rede do PyTorch (nome da camada → tensor),
  sem código. É o que o artefato de raio-X guarda.
- **`weights_only` / *pickle*** — o formato *pickle* do Python pode guardar instruções que rodam
  ao abrir o arquivo. `torch.load(weights_only=True)` só aceita tensores e tipos simples e
  recusa o resto: abrir um arquivo de pesos não executa código.
- **Conjunto (*ensemble*) de sementes** — as mesmas redes treinadas com sementes diferentes; a
  saída é a média das margens. A diferença entre elas mostra a concordância do conjunto.
- **Índice de artefatos (`models/manifest.json`)** — lista única dos módulos da ferramenta com o
  SHA-256 de cada arquivo; `check_index` confere tudo contra o disco.
- **Equidade (auditoria por subgrupo)** — comparar o desempenho entre grupos de pacientes (sexo,
  idade, incidência) para ver se o modelo falha mais em algum deles (Abgrall et al. 2024, item 7).
- **Training-serving skew / glue code** — riscos de engenharia de ML (Sculley et al. 2015):
  - **training-serving skew:** o modelo em uso recebe os dados preparados de forma diferente do
    treino;
  - **glue code:** código de "cola" duplicado entre etapas, que se desencontra com o tempo.
  - **No projeto (6.1):** a troca do decodificador de JPEG (Pillow → `pylibjpeg`) mudou os pixels
    do RSNA em ±1 tom sem nenhuma mudança no código; o teste de paridade pegou.
- **Teste de paridade** — teste que confere se dois caminhos que deveriam dar o mesmo resultado
  (por exemplo, o pré-processamento do treino e o da interface) dão **exatamente** o mesmo, bit a
  bit. No projeto, roda em 60 imagens de cada fonte de dados.
- **Decodificador (*decoder*)** — biblioteca que transforma o arquivo comprimido (JPEG, JPEG
  2000) de volta em pixels. Em compressão com perdas, decodificadores diferentes podem arredondar
  de forma diferente e gerar pixels um pouco diferentes do mesmo arquivo.
- **Caminho único de inferência** — uma só função leva o arquivo enviado até a entrada do modelo,
  usada tanto na avaliação quanto na interface (`vision/prepare.py`).

## 13. Referências citadas pelo sobrenome

### Livros e métodos gerais
- **Kuhn & Johnson (2013)** — *Applied Predictive Modeling*. O livro-base de modelagem do projeto,
  de onde vêm a regra de 1 EP, o pré-processamento dentro do fold, a validação cruzada e a zona
  equívoca.
- **Goodfellow, Bengio & Courville (2016)** — *Deep Learning*. Livro-texto de redes profundas
  (early stopping, depuração).
- **Molnar (2025)** — *Interpretable Machine Learning*, 3.ª edição. Livro on-line sobre explicabilidade (SHAP, LIME,
  ALE, Grad-CAM).
- **Sculley et al. (2015)** — dívida técnica em sistemas de ML.
- **Varma & Simon (2006); Cawley & Talbot (2010)** — o otimismo de escolher e avaliar nos mesmos
  dados, e a validação aninhada como remédio.
- **Ambroise & McLachlan (2002)** — o viés de selecionar variáveis fora da validação cruzada.
- **Fawcett (2006)** — a curva ROC.
- **Chicco & Jurman (2020)** — o MCC.
- **Altman & Bland (1994)** — intervalos de confiança para sensibilidade e especificidade.
- **Nadeau & Bengio (2003); Bouckaert & Frank (2004)** — o teste t corrigido.
- **Corani & Benavoli (2015)** — o teste bayesiano com ROPE.
- **Demšar (2006)** — Friedman e Nemenyi.
- **DeLong et al. (1988)** — o teste de comparação de AUCs.
- **Platt (2000)** — a recalibração de Platt.
- **Guo et al. (2017)** — o *temperature scaling*.
- **Van Calster et al. (2019)** — como medir a calibração.
- **Holm (1979)** — a correção para múltiplos testes.
- **Ewald (2006)** — mostrou por simulação que escolher o limiar depois de ver os dados exagera o
  desempenho (citado por Kuhn & Johnson, p. 425).
- **Bergsma (2013)** — a correção do V de Cramér.
- **Yeo & Johnson (2000)** — a transformação Yeo-Johnson.
- **TRIPOD+AI** — diretriz de como relatar modelos de predição clínica.

### Doença cardíaca
- **Detrano et al. (1989)** — artigo original do Cleveland (regressão logística, validação externa
  nos outros centros).
- **Ahmadian 2025, Alsabhan 2025, Upadhyayula 2025, Nissa 2024** — trabalhos recentes de predição
  cardíaca auditados no projeto (alguns com vazamento ou com dados duplicados).

### Modelos tabulares
- **Breiman (2001)** — a Random Forest.
- **Chen & Guestrin (2016)** — o XGBoost.
- **Prokhorenkova et al. (2018)** — a CatBoost.
- **Akiba et al. (2019)** — o Optuna.

### Explicabilidade
- **Lundberg & Lee (2017); Lundberg et al. (2020)** — SHAP e TreeSHAP.
- **Ribeiro et al. (2016)** — LIME (e o exemplo do "husky × lobo", um atalho clássico).
- **Selvaraju et al. (2017)** — Grad-CAM.
- **Zeiler & Fergus (2014)** — visualização de CNNs e mapas de oclusão.
- **Ghorbani et al. (2019); Kindermans et al. (2019)** — fragilidade dos mapas de pixel.
- **Adebayo et al. (2018)** — os testes de sanidade dos mapas de saliência.
- **Carriero 2025; Cinà 2022** — limites da leitura causal de explicações.
- **Abgrall 2024; Amershi et al. (2019)** — boas práticas de interfaces de IA com pessoas.

### Pneumonia e imagens
- **Kermany et al. (2018)** — artigo da base de radiografias pediátricas (transfer learning com
  camadas congeladas).
- **Kundu 2021, Sebastian 2025, Ennab 2025, Buriboev 2025, Salehi 2021** — trabalhos de pneumonia
  em radiografias auditados (hiperparâmetros, CLAHE, vazamentos).
- **Shih et al. (2019)** — as anotações do RSNA.
- **He et al. (2016); Huang et al. (2017); Tan & Le (2019)** — ResNet, DenseNet e EfficientNet.
- **Lee et al. (2018)** — detecção de entradas fora da distribuição pela distância de Mahalanobis
  nas características da rede, combinando várias camadas (usada na 7.8b; a segunda rodada usa
  as camadas intermediárias).
- **Hendrycks & Gimpel (2017); Hendrycks, Mazeika & Dietterich (2019)** — linha de base de
  detecção de entradas fora da distribuição e *outlier exposure* (base do portão da 7.12).
- **Fei-Fei, Fergus & Perona (2004)** — a Caltech-101 (fotos de 101 categorias), usada como
  "não radiografia" no portão; **Bansal (2018)**, as paisagens da Intel Image Classification.
- **Ledoit & Wolf (2004)** — o encolhimento que estabiliza a covariância com muitas variáveis.
- **Youssef et al. (2023)** — defendem trocar a validação externa única por validações locais
  recorrentes, em cada hospital (7.8c).
- **Cohen et al. (2022)** — TorchXRayVision: redes e bases públicas de radiografias de tórax de
  vários hospitais (candidata da Fase 5C). O peso "all" foi treinado com NIH, PadChest, CheXpert,
  MIMIC-CXR, OpenI e RSNA, por isso essas bases não servem como teste final (D5C.2).
- **Reis et al. (2022)** — o BRAX (*Scientific Data* 9:487).
- **Gulrajani & Lopez-Paz (2021)** — mostraram que o treino comum bem ajustado, com boa
  aumentação, costuma empatar com os métodos específicos de generalização de domínio (Fase 5C).
- **Zuiderveld (1994)** — o CLAHE.
- **Shorten & Khoshgoftaar (2019)** — revisão de data augmentation (segurança da transformação,
  p. 7; preenchimento, p. 8; *random erasing*, p. 15–16; ruído, p. 8; cor, p. 9; nitidez e
  borramento, p. 11 — usados na 5C.2d).
- **Zhang et al. (2020)** — aumentação empilhada (qualidade, aparência e geometria) para
  generalizar a hospitais não vistos (IEEE TMI 39(7)). Base da 5C.2d.
- **Gelman & Loken (2013)** — *The garden of forking paths*: análises decididas depois de ver os
  dados inflam os resultados, mesmo sem má-fé.
- **Zhong et al. (2020); DeVries & Taylor (2017)** — *random erasing* e *Cutout*.

### Treino de redes
- **Zhang et al. (2017)** — redes decoram até rótulos aleatórios.
- **Kolesnikov et al. (2020, BiT)** — receitas de transferência; cabeça iniciada com zeros.
- **Loshchilov & Hutter (2019)** — AdamW.
- **Micikevicius et al. (2018)** — treino em precisão mista.
- **Geirhos et al. (2020)** — aprendizado por atalho.
- **Zech et al. (2018)** — redes de radiografia de tórax que generalizam mal entre hospitais; AUC somada inflada pela prevalência de cada hospital (p. 8 e 11) e limiar pela sensibilidade-alvo (p. 6).
- **DeGrave, Janizek & Lee (2021)** — redes de COVID-19 em radiografias que acertavam por
  atalhos fora dos pulmões (marcas de texto, bordas, posição), e não pela doença.
- **Zhao et al. (2017); Lian et al. (2021)** — a PSPNet e a base ChestX-Det, usadas no recorte
  do campo pulmonar (5C.2c).
- **Milani Fard et al. (2016)** — definem e tentam reduzir a instabilidade de predição (*churn*)
  entre versões de um modelo.
- **Summers & Dinneen (2021)** — mostram que a aleatoriedade do treino (semente, ordem dos lotes)
  sozinha muda as predições de redes neurais.

## 14. Jargão interno do projeto

### Organização do trabalho
- **Fase / etapa (por exemplo, 5.3)** — a divisão do trabalho no `PLANO_DESENVOLVIMENTO.md`.
  - **Fases 0–3:** ambiente e módulo cardíaco.
  - **Fases 4–5:** imagens.
  - **Fase 6:** consolidação do código.
  - **Fase 7:** interface.
  - **Fase 8:** consolidação científica.
- **Gate (aprovação)** — ponto de parada no fim de cada etapa, à espera de "Aprovado, podemos
  avançar".
- **D5.9, D4.13… (decisões)** — decisões numeradas por fase, com justificativa, registradas nos
  notebooks e nos arquivos de resumo.
- **T24, T25… (ameaças à validade)** — riscos que podem enganar as conclusões, listados em
  `NOTAS_ARTIGO.md` §3.
- **`NOTAS_ARTIGO.md`** — diário de tudo o que vai para o artigo (números, métodos, achados).
- **`PLANO_DESENVOLVIMENTO.md`** — o plano, com o andamento das etapas.
- **`PERGUNTAS_E_RESPOSTAS.md`** — dúvidas conceituais respondidas ao longo do projeto.

### Termos de dados e treino
- **Configuração-base** — os hiperparâmetros de treino padrão da etapa 5.1.
- **Teste oficial (624)** — o teste do Kermany, mantido intocado até a etapa 5.4.
- **Teste deduplicado (618)** — o mesmo teste sem as imagens repetidas, usado como análise de
  sensibilidade.
- **Divisão com vazamento** — divisão "errada", por imagem, como a da literatura. Foi gerada só
  para mostrar o seu efeito (etapa 5.7).
- **Subconjunto equilibrado por incidência (RSNA)** — amostra em que AP e PA têm a mesma proporção
  de opacidades. Assim, a incidência deixa de indicar o rótulo.
- **`ft_val`, `ft_train`** — partes de validação e de treino do RSNA para o ajuste fino.
- **Atalho de compressão (T22, T24)** — as imagens normais do treino do Kermany foram comprimidas de
  forma diferente das de pneumonia. A rede poderia classificar pela compressão, e não pelo pulmão.
- **Atalho geométrico (T29)** — achado da etapa 5.4: a rede usa a forma do tórax no quadrado de
  256 px, que depende da proporção da imagem original. Normais "largas" viram pneumonia. É a causa
  principal da especificidade baixa no teste.
- **T31 (explicação plausível, decisão por atalho)** — achado da etapa 5.5: o Grad-CAM é fiel ao
  modelo, mas mostra evidência pulmonar plausível também quando a decisão vem do enquadramento.
- **S1** — o critério bloqueante da 5.5 (teste de sanidade do Grad-CAM), em `12_criterios_gradcam.json`.
- **Atalho das bordas lisas (T30)** — achado da etapa 5.4b: a rede lê faixas uniformes nas
  laterais como sinal de normal e em cima/embaixo como sinal de pneumonia, porque as normais do
  treino têm mais bordas laterais lisas.
- **Braços `aleatoria` e `reamostra`** — as duas versões do augmentation de proporção testadas na
  5.4b (fator sorteado igual para todas × forma aparente reamostrada por classe).
- **C1–C5 / C6** — os critérios de aceitação da 5.4b (`11b_criterios.json`) e da 5.4c
  (`11c_criterios.json`, com o C6 das faixas), gravados antes dos treinos.
- **`remediation.Stage` (`R.B`, `R.C`)** — o objeto que guarda a configuração de cada etapa de
  remediação: pastas, arquivos, braços e critérios.
- **`11_pontos_operacao.json`** — o arquivo congelado com temperatura, limiares e protocolo do
  teste, gravado antes da leitura do teste.
- **Dependência da incidência (T25)** — no RSNA, o modelo dá nota maior a radiografias AP mesmo
  sem doença (achado da etapa 5.2).
- **Arquitetura de referência** — a rede escolhida pela validação para ir para a interface (etapa
  5.3). É a **EfficientNet-B0** (D5.17), por empate com a DenseNet-121 e menor tamanho.
- **Execução copiada** — treino da ablação (5.2) reaproveitado na 5.3, por ter exatamente a mesma
  configuração e semente (treino reprodutível bit a bit).
- **T27 / T28** — ameaças registradas na 5.3: a ordem das arquiteturas muda fora do domínio (T27), e
  as predições individuais mudam com a semente (T28).
- **Regra da interface** — como a ferramenta cardíaca decide entre o modelo completo e o reduzido,
  conforme os exames disponíveis.
