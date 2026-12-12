# Notas para o Artigo Científico

> Arquivo vivo, atualizado ao final de cada etapa. Reúne o que deve constar no artigo e que
> não fica evidente só pelo código: números exatos, justificativas, versões, armadilhas da
> literatura e ameaças à validade. **Não é o texto do artigo**: é a matéria-prima organizada.

---

## 1. Posicionamento e contribuição

### 1.1 Mensagem central (rascunho)
Ferramentas de apoio ao diagnóstico só são úteis se (a) o desempenho reportado for **honesto**
e (b) as explicações forem **verificáveis**. O artigo mostra um sistema com dois módulos
(pneumonia em raio-X; risco cardíaco tabular) avaliados com protocolo livre de vazamento, e com
explicações (SHAP, LIME, Grad-CAM) **validadas quantitativamente**, e não só exibidas.

### 1.2 Contribuições candidatas (confirmar com os resultados)
1. **Protocolo de avaliação rigoroso** em contraste com a literatura revisada:
   - split por paciente;
   - teste oficial intocado;
   - CV aninhada no tabular;
   - IC 95% e testes estatísticos.
2. **Auditoria metodológica da literatura de base**: vazamento e seleção no teste identificados
   em artigos muito citados (ver §4), com página.
   - **[Confirmada, etapa 2.6] O `heart.csv` do Kaggle (1.025 linhas), muito usado na literatura cardíaca, é o Cleveland duplicado.**
     - As 302 linhas únicas são pacientes do `processed.cleveland.data`, com verificação linha a linha e teste automático.
     - As codificações estão embaralhadas e o **alvo está invertido** (`target` = 1 significa *sem* doença).
     - A descrição de "junção de 4 centros" é falsa: a junção real tem 920 pacientes.
     - O split aleatório desse arquivo põe cópias do mesmo paciente no treino e no teste: 96% das linhas de teste. Isso basta para RF/XGBoost chegarem a 0,997 de acurácia (§2.16).
   - **[Etapa 2.2, revista na 2.6]** A origem dos dados de Alsabhan 2025 é incerta (§2.9, §4.2).
3. **Validação das explicações** [Etapa 3.5: direções clinicamente plausíveis em 11 de 13 variáveis; paradoxo de seleção na dor torácica; inversão condicional da idade; forma do efeito dependente do modelo. SHAP confirmado nas etapas 3.1–3.3: exato < 10⁻¹⁵, estável ρ ≈ 0,91, top-3 = literatura, concordância entre modelos W = 0,92, casos fora-da-amostra e perfil sistemático dos falsos-negativos. LIME na 3.4: estável (0,94) mas quase global (tamanho efetivo 99%), fidelidade moderada (R² 0,65) e top-1 igual ao SHAP em só 42%]:
   - aditividade e estabilidade do SHAP;
   - estabilidade e fidelidade do LIME;
   - sanity check do Grad-CAM **[confirmado, etapa 5.5: aprovado nas 3 arquiteturas]**;
   - **[etapa 5.5] explicação plausível ≠ decisão correta:** uma intervenção fora dos pulmões vira a decisão e o Grad-CAM passa a mostrar evidência dentro dos pulmões (§2.29, T31);
   - localização do Grad-CAM medida contra as caixas do RSNA **[confirmada, etapa 5.6: sem ajuste, *pointing game* 0,29, abaixo do mapa médio das caixas (0,58); após o ajuste fino, 0,76]**.
4. **Validação externa / mudança de domínio**: Kermany (pediátrico) → RSNA (adulto). **[Confirmada, etapa 5.6]** Zero-shot: 0,922 geral, mas 0,86 dentro de cada incidência; a rede é em boa parte um detector de incidência (AP × PA nas normais: 0,96). A validação externa revelou a ordem real das arquiteturas (T27) e o ganho das remediações. Ajuste fino equilibrado: 0,980, sem ganho do pré-treino pediátrico; Grad-CAM localiza só depois do ajuste (*pointing game* 0,29 → 0,76; mapa médio das caixas: 0,58) (§2.30). **[5.9]** Com pacientes reais (mapeamento para o NIH), o ajuste fino limpo fica em 0,967, e um **módulo adulto** validado num teste nunca lido chega a 0,976 (AP 0,976; PA 0,974), sem dependência da incidência (§2.33, §2.35).
5. **Ferramenta integrada** com explicações, incerteza e avisos de uso (alinhada a Abgrall 2024, Tab. 1).
6. **[Confirmada: tabular na etapa 2.6; imagens nas etapas 5.7–5.7b] Replicação do vazamento (experimento controlado):** os mesmos modelos são avaliados sob os protocolos com vazamento encontrados na literatura e sob o protocolo correto. A diferença **mede** quantos pontos percentuais dos resultados publicados vêm de vazamento. Etapas 2.6 (tabular) e 5.7 (imagens).
   - Tabular: CV não aninhada; SMOTE antes do split; seleção de variáveis no conjunto inteiro; `heart.csv` do Kaggle com duplicatas; variabilidade de split único.
   - Imagens: split por imagem; seleção pelo teste; augmentation antes do split. As variantes com vazamento são avaliadas também no teste limpo e no RSNA.
   - **[Imagens, 5.7–5.7b; §2.31]** As práticas reproduzem os números publicados (0,888 → 0,975–0,976 de acurácia; 0,936 com época e limiar pelo teste × 0,928 de Kermany 2018). Mas, ao contrário do tabular, **o vazamento de paciente vale só ≈ +0,4 p.p.**: um controle pré-registrado sem vazamento mantém 96% do ganho. A inflação vem da **redivisão**, que tira do teste a coorte do teste oficial (o protocolo correto já tem 0,981 na coorte de desenvolvimento). No RSNA, a seleção pelo teste piora (−0,008), e treinar com as duas coortes melhora (+0,019, com ou sem vazamento). Figuras `13b_vazamento.png` e `13b_controle.png`.
   - **Mensagem:** números menores que os da literatura são esperados e são, em parte, o próprio resultado. Candidato a figura central: barras "protocolo da literatura × protocolo correto" com IC.
7. **[Confirmada, etapas 2.2–2.3] A complexidade não se paga no Cleveland.**
   - Nenhum dos 5 modelos de ML (RF, SVM, XGBoost, LightGBM, CatBoost) supera a regressão logística.
   - A probabilidade a posteriori de algum superá-la por > 0,01 de AUC é ≤ 6%.
   - Sem o laço externo, a ordenação se inverteria: pela AUC da busca, o LightGBM empataria com a LR; na avaliação independente, é o pior.
   - Detalhes em §2.10–§2.11.
8. **[Confirmada, etapa 2.4] A regularização otimizada para a AUC descalibra subgrupos.**
   - A penalização L2 encolhe o efeito do sexo, e **todos** os modelos superestimavam o risco das mulheres (CITL −0,33 a −0,64), embora a calibração geral parecesse perfeita.
   - O diagnóstico foi comprovado variando a penalização. A correção é uma recalibração aninhada com intercepto por sexo, que leva a CITL feminina de −0,53 para +0,04 sem perder AUC.
   - **Mensagem:** a calibração precisa ser avaliada por subgrupo, um ponto de justiça algorítmica alinhado ao TRIPOD+AI. Detalhes em §2.12.
9. **[Confirmada, etapa 2.4] Saída em três faixas (zona equívoca) em vez de sim/não.**
   - Com limiares aninhados: 23% indeterminados, VPN 0,93 na faixa de baixo risco, só 6,4% dos doentes classificados como "baixo risco".
   - Com o limiar único, ~20% dos doentes seriam "negativos".
   - Desenho de interface fundamentado (Kuhn p. 254; Abgrall 2024).
10. **[Confirmada, etapas 2.5–2.5b] Imputar exames ausentes não é neutro; um modelo próprio sem eles é mais seguro.**
    - Sem `ca`/`thal`, o modelo completo com imputação pela moda (valores de paciente saudável) subestima o risco: 20% dos doentes em "baixo risco".
    - O modelo reduzido, treinado sem esses exames e avaliado pelo mesmo protocolo, fica calibrado (CITL 0,00), com só 6% dos doentes em "baixo risco" e AUC de 0,880 contra 0,867.
    - Nos outros centros do UCI, os doentes em "baixo risco" caem de 16–17% para 1–7%.
    - Detalhes em §2.13 e §2.15.
11. **[Etapa 4.1; resolvido na 5.4: neutralizado pelo pré-processamento] O conjunto de treino do Kermany tem um atalho de compressão que não existe no teste.**
    - **Desfecho (5.4, §2.26):** recomprimir as normais da validação em JPEG q75 não muda as predições. O redimensionamento por área neutralizou o atalho, que **não** explica a especificidade baixa no teste. A explicação é o item 12.
    - Normais de treino em JPEG ~q95 com EXIF/ICC; pneumonias e todo o teste em ~q75.
    - Uma sonda só de metadados acerta 100% no treino e fica abaixo do acaso no teste (AUC 0,38).
    - O pré-processamento por área reduz a assinatura; a Fase 5 mede o efeito em CNNs (especificidade validação × teste, desempenho por tamanho, RSNA).
    - Se confirmado, é uma explicação concreta para a especificidade baixa relatada no teste do Kermany, além do desbalanceamento.

12. **[Confirmada, etapas 5.4–5.4c] A especificidade baixa no teste do Kermany vem de atalhos de enquadramento, demonstrados por intervenção, e não só do desbalanceamento.**
    - **Atalho geométrico (T29):** esticar para o quadrado codifica a proporção original na forma do tórax. Recortar as normais da validação até a proporção das pneumonias derruba a especificidade de 0,99 para 0,55. No teste, a especificidade cai de 0,92 para 0,42 entre o terço mais estreito e o mais largo das normais (§2.26).
    - **Atalho das bordas lisas (T30):** 40% das normais do treino têm bordas laterais lisas, contra 7,6% das pneumonias. Uma faixa cinza em cima e embaixo leva a especificidade da referência a 0,25 (§2.27).
    - **Duas remediações pré-registradas, com resultado negativo honesto (§2.27–2.28):**
      - cortam a dependência geométrica pela metade, sem eliminá-la;
      - eliminam o atalho das bordas;
      - melhoram a transferência para o RSNA (`ft_val`, descritivo: 0,75 → 0,78–0,80; **teste do RSNA, 5.6: 0,922 → 0,931–0,939**, p Holm < 0,001);
      - não passam no critério de invariância fixado antes, e o modelo original foi mantido.
    - **A validação interna não distingue nenhuma dessas versões** (AUC 0,998–0,999 em todas). Só as intervenções e o domínio externo distinguem.
    - **Mensagem:** atalhos de aquisição vêm encadeados, e a validação interna é cega a eles. Redimensionar sem preservar a proporção é a prática comum (Buriboev 2025, p. 5), então o achado vale para outros trabalhos com o Kermany.
    - **Candidata a figura central da Discussão de visão:** `11_atalho_geometria.png` + `11c_invariancia.png`.
    - **[5.9b] A especificidade baixa é corrigível com dados locais:** com metade do teste oficial no treino e o augmentation de enquadramento, a outra metade chega a especificidade 0,855 e acurácia 0,936 (metas atingidas); só um limiar local já atinge 0,838 / 0,920 (§2.34).

### 1.1b Posicionamento (resposta a "replicar ou superar?")
Não buscamos superar os números publicados nem apenas replicá-los. As **técnicas** e os **dados** são os das referências (replicação). O **protocolo de avaliação** é deliberadamente mais rigoroso, e é nele que está a contribuição. Metas declaradas *a priori* (`PLANO_DESENVOLVIMENTO.md`): tabular com acurácia de 0,83–0,87 (faixa honesta de Detrano 1989 e Ahmadian 2025); acima de 0,95, investigar vazamento.

### 1.3 Ressalva de escopo (declarar explicitamente)
Não há dataset com raio-X e dados clínicos do mesmo paciente. A ferramenta é uma
**plataforma unificada com dois módulos independentes**, sem fusão multimodal. Não chamar de
"modelo multimodal".

### 1.4 Veículos possíveis (avaliar com o orientador)
- **SBCAS**: Simpósio Brasileiro de Computação Aplicada à Saúde (SBC).
- **CBEB**: Congresso Brasileiro de Engenharia Biomédica.
- **Research on Biomedical Engineering** (Springer; antiga Revista Brasileira de Eng. Biomédica).

### 1.5 Diretrizes de relato a seguir
- **TRIPOD+AI** (Collins et al., BMJ 2024): modelos de predição clínica, para o módulo tabular.
- **CLAIM** (Checklist for AI in Medical Imaging, atualização 2024): módulo de visão.
- Montar a tabela de conformidade com o checklist como material suplementar.

---

## 2. Métodos: detalhes de reprodutibilidade

### 2.1 Ambiente computacional (Etapa 0.1)
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU, **4 GB VRAM**, compute capability 8.6; Intel Core i5-12500H; 24 GB RAM; Windows 11 Pro.
- **Software:** Python 3.12.16, gerenciado por **uv 0.13.7**, com dependências travadas em `uv.lock`.
- **Versões-chave:**

  | Pacote | Versão |
  |---|---|
  | PyTorch | 2.11.0 (CUDA 12.8; cuDNN 9.19) |
  | torchvision | 0.26.0 |
  | scikit-learn | 1.9.1 |
  | XGBoost | 3.4.1 |
  | LightGBM | 4.7.0 |
  | CatBoost | 1.2.10 |
  | SHAP | 0.54.1 |
  | Optuna | 5.0.0 |
  | OpenCV | 5.0.0 |
  | pydicom | 3.0.2 |
  | Streamlit | 1.67.0 |

- **Relevância:** a VRAM de 4 GB **restringe batch e resolução**. Relatar batch size e uso de precisão mista (AMP) e citar como limitação e escolha de engenharia (hardware acessível).

### 2.2 Reprodutibilidade (Etapa 0.2)
- **Sementes fixas** (`set_seed`): Python, NumPy, PyTorch CPU/GPU; cuDNN determinístico; `CUBLAS_WORKSPACE_CONFIG`. Seed padrão 42; relatar as seeds de cada experimento.
- **Testado:** mesma seed → mesma sequência, inclusive na GPU.
- **Ressalva:** operações de GPU podem ter diferenças residuais (~1e-6) mesmo com determinismo.
- **Caminhos centralizados** (`paths.py`): o mesmo código roda local e no Kaggle (`TCC_DATA_DIR`).
- **Versionamento:**
  - Código em git (GitHub).
  - Dados **fora** do git, regeneráveis por script e verificados por SHA-256.
  - Pesos de modelos fora do git, com manifesto de hash (Fase 6).
- **Base conceitual:** Sculley et al. (2015): dívidas de reprodutibilidade (p8), de configuração (p6) e *glue code* (p5).

### 2.3 Dados: UCI Heart Disease, Cleveland (Etapa 0.3)
- **Arquivo:** `processed.cleveland.data` (UCI id 45), SHA-256 `a74b7efa387bc9d1…` (completo em `configs/data_manifest.json`).
- **Composição:**
  - 303 pacientes, 13 preditores + alvo `num` (0–4).
  - Distribuição 164/55/36/35/13, **idêntica** à seção 10 do `heart-disease.names`.
- **Alvo binário:** presença (`num` 1–4) × ausência (0), convenção da própria documentação (seção 4). Resultado: **139 positivos / 164 negativos (prevalência 45,9%)**, classes quase balanceadas, sem necessidade de reamostragem.
- **Ausentes:** 6 células em 6 pacientes, `ca` (4) e `thal` (2). Dos 6, **4 são negativos e 2 positivos** (corrigido na etapa 1.1; a versão anterior desta nota dizia 5/1, erro de contagem). O marcador no arquivo processado é `?`; na documentação é `-9.0`, que vale para os arquivos não processados. Verificado que não há `-9` mascarado.
- **0 duplicatas exatas.**
- **Faixas observadas:**

  | Variável | Mínimo | Mediana | Máximo |
  |---|---|---|---|
  | Idade (anos) | 29 | 56 | 77 |
  | PA de repouso (mm Hg) | 94 | 130 | 200 |
  | Colesterol (mg/dl) | 126 | 241 | 564 |
  | FC máxima (bpm) | 71 | 153 | 202 |
  | oldpeak (mm) | 0 | 0,8 | 6,2 |

- **Arquivo descartado:** o `cleveland.data` bruto, corrompido segundo o aviso `WARNING` da própria UCI. Mencionar em uma frase.
- **Copiados para validação externa opcional:** Hungarian (294), Switzerland (123), VA (200), no espírito de Detrano et al. (1989).

### 2.4 Dados: Chest X-Ray, Kermany/Guangzhou (Etapa 0.4)
- **Fonte e arquivo:** Kaggle `paultimothymooney/chest-xray-pneumonia` (versão de 2018-03-24), .zip de 2,46 GB (= 2,29 GiB). SHA-256 do .zip e hash agregado das 5.856 imagens em `configs/data_manifest.json`.
- **Armadilhas do .zip** (relatar como nota de reprodutibilidade):
  - O arquivo contém **duas cópias** do dataset (`chest_xray/` e `chest_xray/chest_xray/`). Verificamos que são idênticas (nomes + CRC32), e só uma foi extraída.
  - Também traz metadados `__MACOSX`, descartados.
  - Quem usar `glob` recursivo sem cuidado **dobra** o dataset.
- **Contagens** (idênticas às esperadas):

  | Split | Normal | Pneumonia | Total |
  |---|---|---|---|
  | Treino | 1.341 | 3.875 | 5.216 |
  | Validação | 8 | 8 | 16 |
  | Teste | 234 | 390 | 624 |

  A diferença para Kermany 2018 (p7: treino 5.232 = 1.349 N + 3.883 P) são as 16 imagens que o Kaggle moveu para "val".
- **Proporção:** ~3:1 pneumonia:normal no treino; 1,67:1 no teste.
- **Subtipos de pneumonia:** bacteriana 2.780, viral 1.493 (total 4.273 = 3.875 + 8 + 390) (só informativo; a tarefa é binária).
- **Qualidade:**
  - 0 imagens ilegíveis.
  - 5.573 em tons de cinza (L) e **283 RGB**.
  - Larguras de 384 a 2.916 px (mediana 1.281); alturas de 127 a 2.713 px (mediana 888); razão L/A de 0,84 a 3,38 (mediana 1,42).
  - A resolução heterogênea justifica o redimensionamento padronizado.
- **ID do paciente pelo nome do arquivo:**
  - Padrões: `person{ID}_{bacteria|virus}_{n}[_k]`, `[NORMAL2-]IM-{ID}-{seq}[-{sub}]`.
  - 100% das imagens com ID extraído.
  - Pacientes únicos: treino 1.211 N / 1.635 P; teste 225 N / 202 P; até ~2,4 imagens por paciente (pneumonia, treino).
  - **Implicação:** o split por imagem coloca o mesmo paciente em treino e validação.
- **Conflito com o artigo original:** Kermany 2018 (p7) fala em teste com "624 patients", mas pelos nomes de arquivo o teste tem 427 IDs. Também diz "5,856 patients" para o total, o que é inconsistente. Os números de pacientes do artigo original não são confiáveis; reportar a contagem pelos IDs, com essa ressalva.
- **Duplicatas:**
  - 30 grupos de duplicatas **exatas** (SHA-256), 62 imagens, **todas dentro do mesmo split** (24 no treino, 6 no teste). Nenhuma cruza treino↔teste.
  - 1 par de duplicatas exatas com **IDs diferentes** (`NORMAL2-IM-0095`/`0096`, teste), o que indica erro de rotulagem de paciente. Visualmente, essa radiografia **parece de adulto** num dataset declarado pediátrico (1–5 anos): observação qualitativa, a mencionar com cautela.
  - O teste contém 12 imagens em grupos duplicados, o que dá peso duplo a alguns casos nas métricas. Avaliar o impacto na Fase 5 (métricas com e sem deduplicação).
- **Quase-duplicatas (pHash 64 bits):**
  - Pares treino↔teste: 0 com dist = 0, 1 com ≤ 2, 26 com ≤ 4, 284 com ≤ 6.
  - **A inspeção visual dos pares mais próximos mostrou crianças diferentes**, inclusive de classes diferentes.
  - **Conclusão metodológica:** em radiografias de tórax, o pHash com limiar > 0 não serve para detectar duplicatas, porque as imagens são intrinsecamente parecidas. Só dist = 0 / SHA-256 são confiáveis. Útil como nota metodológica.
- **IDs coincidentes treino↔teste:**
  - **Normais:** faixas de ID disjuntas (teste 1–381 × treino 115–1.423, por prefixo), o que é consistente com um bloco de teste separado.
  - **Pneumonia:** 170 IDs coincidem, cobrindo **320 das 390** imagens de pneumonia do teste. Porém a similaridade visual entre imagens com o mesmo ID **não difere** da de pares sorteados (mediana de 22 bits em ambos; Mann-Whitney p = 0,69).
  - **Conclusão:** numeração independente por pasta é a explicação mais provável. Declarar como ameaça (T7), com a evidência.
- **Potencial atalho (*shortcut*):** **todas as 283 imagens RGB estão em treino/PNEUMONIA**. Sem conversão para tons de cinza, o modelo poderia aprender "cor ⇒ pneumonia". Mitigação: conversão obrigatória para cinza (Fase 4) e teste automatizado. Bom exemplo para a discussão sobre *shortcut learning* (Molnar; husky × lobo de Ribeiro 2016).

### 2.5 Dados: RSNA Pneumonia Detection Challenge (Etapa 0.5)
- **Fonte:** competição Kaggle `rsna-pneumonia-detection-challenge` (stage 2), .zip de 3,93 GB. Anotações de Shih et al. (2019) sobre um subconjunto do NIH ChestX-ray14. Hashes em `configs/data_manifest.json`.
- **Uso:** só as **26.684 imagens de treino rotuladas**. As 3.000 de teste da competição não têm rótulo.
- **Rótulos (por imagem):**

  | Classe | Imagens | % |
  |---|---|---|
  | Lung Opacity (`Target` = 1) | 6.012 | 22,5% |
  | No Lung Opacity / Not Normal | 11.821 | 44,3% |
  | Normal | 8.851 | 33,2% |

  - Coerência total entre os dois CSVs: `Target` = 1 ⇔ Lung Opacity ⇔ ao menos uma caixa. Zero conflitos.
  - "Not Normal" = outras alterações sem opacidade suspeita de pneumonia (Shih p2–3). **Decisão de mapeamento para a tarefa binária a registrar na Fase 4** (ver T12).
- **Caixas:**
  - 9.555 caixas nos 6.012 positivos (1 caixa: 2.614; 2: 3.266; 3: 119; 4: 13).
  - Todas dentro da imagem.
  - **Área mediana = 6,2% da imagem.** Isso é relevante para interpretar o IoU do Grad-CAM, que é grosseiro (resolução 7×7 na última camada): IoU alto é difícil com alvos pequenos. Preferir também *pointing game* e energia dentro da caixa.
- **Imagens:** 100% legíveis; todas 1024×1024, 8 bits, MONOCHROME2, modalidade CR, tórax. O formato é uniforme, ao contrário do Kermany (heterogêneo, com JPEG e algumas imagens RGB).
- **Demografia:**
  - Sexo: 15.166 M / 11.518 F.
  - Idade: mediana 49 anos; 1.276 menores de 18.
  - **5 idades impossíveis (148–155)**, erro de registro, tratadas como ausentes.
  - Contraste de população com o Kermany (1–5 anos), o que caracteriza a mudança de domínio.
- **⚠ Confundidor de incidência (achado importante):**

  | Incidência | Imagens | % positivas |
  |---|---|---|
  | AP | 12.173 | **38,3%** |
  | PA | 14.511 | **9,3%** |

  - A incidência AP é feita em pacientes acamados ou mais graves, então "AP" carrega informação sobre o rótulo.
  - Um modelo pode aprender a reconhecer a incidência (posição da escápula, magnificação cardíaca, marcadores) em vez da opacidade.
  - **Relatar métricas estratificadas por AP/PA** na validação externa e no Grad-CAM. Excelente ponto para a discussão de *shortcut learning*.
- **⚠ Sem identificador de paciente real:**
  - `PatientID`, `StudyInstanceUID` e `SeriesInstanceUID` são **únicos por imagem** (anonimização do Kaggle).
  - Shih et al. (p4) relatam ~12,3 mil pacientes para ~30 mil imagens (até 75 imagens/paciente).
  - **Evidência concreta encontrada:** 2 pares com pHash idêntico. Um é a mesma imagem com 2 IDs (62 M AP); o outro é o mesmo paciente em exames de anos diferentes (58 → 59 M PA, com marcador "L" distinto).
  - **Consequências:**
    - Validação externa (treino Kermany → teste RSNA): **sem impacto**.
    - Fine-tuning no RSNA: **possível vazamento** entre treino e teste, inevitável com os dados públicos. Declarar e tratar esse resultado como limite superior otimista.
  - Mitigação possível (trabalho futuro): mapear as imagens para o NIH ChestX-ray14, que tem `Patient ID`, por correspondência de pixels. O custo é alto (~42 GB).
- **0 duplicatas exatas de arquivo.**

### 2.6 Custo computacional e engenharia de treino (Etapa 0.6)
- **Condições da medição:** RTX 3050 Laptop (4 GB), entrada sintética 224×224, AMP fp16, modo determinístico, fine-tuning completo com AdamW. Resultados em `reports/metrics/gpu_benchmark.json`.

  | Arquitetura | Parâm. | Batch máx. (treino) | Treino b=32 | VRAM b=32 | Inferência b=64 |
  |---|---|---|---|---|---|
  | ResNet-50 | 23,5 M | 64 | 193 img/s | 1,73 GB | 605 img/s (1,7 ms/img) |
  | DenseNet-121 | 7,0 M | 48 | 176 img/s | 2,16 GB | 555 img/s (1,8 ms/img) |
  | EfficientNet-B0 | 4,0 M | 64 | 322 img/s | 1,47 GB | 1.292 img/s (0,8 ms/img) |

- **Batch de trabalho = 32 para as três redes:**
  - Comparação justa, porque o mesmo batch dá a mesma dinâmica de otimização.
  - Pico ≤ 2,2 GB, deixando folga para Grad-CAM e eventuais imagens maiores.
- **Observação para a discussão:** a DenseNet-121 tem **menos parâmetros** que a ResNet-50 (7,0 × 23,5 M), mas usa **mais VRAM** e é **mais lenta**, porque concatena os mapas de ativação de todas as camadas anteriores (Huang 2017). Parâmetros ≠ custo de memória.
- **Custo do protocolo:** ≤ ~4 h de GPU no total (limite superior com 30 épocas por execução; o early stopping reduz). Viável em hardware de consumo. **Decisão: treino local**, com o Kaggle só como reserva.
- **Achados de engenharia** (valem uma subseção curta ou nota de reprodutibilidade):
  1. **`channels_last` + BatchNorm em modo de treino é ~9× mais lento** nesta GPU/versão (PyTorch 2.11 + cuDNN 9.19): ResNet-50 com 23 × 203 img/s. A inferência não é afetada (691 × 587 img/s). É uma "otimização" recomendada que piorou o desempenho; só foi detectada porque medimos.
  2. **Sysmem Fallback no Windows:** ao esgotar a VRAM, o driver NVIDIA usa a RAM do sistema em vez de lançar OOM. O treino fica ~200× mais lento, sem erro (ResNet-50, batch 64: 1 img/s). Mitigação: `torch.cuda.set_per_process_memory_fraction(0.95)` mais um detector de lentidão.
  3. O modo determinístico do cuDNN **não** teve custo mensurável aqui (22,5 img/s em todos os modos, no cenário com o bug). Reproduzibilidade sem penalidade de desempenho.

### 2.7 EDA clínica do Cleveland (Etapa 1.1)
Notebook `01_tab_eda_clinica.ipynb`; resumo em `reports/metrics/01_eda_resumo.json`; Tabela 1 em `reports/tables/01_tabela1_caracteristicas.csv`.
- **A amostra é a de derivação de Detrano (1989), Tabela I (p. 306).** Idade média 54,4 × 54; homens 68,0% × 68; doença 45,9% × 46; PAS 131,7 × 132; MVD entre doentes 60,4% × 60. Todas as diferenças são ≤ 0,6. Vale uma frase em Métodos: poucos trabalhos verificam isso.
  - **Achado útil:** a proporção de `num ≥ 2` entre os doentes reproduz a MVD (doença multiarterial). Isso apoia a leitura de `num` como contagem de vasos com estreitamento > 50%.
  - A coluna "Angina 53%" da Tabela I não foi reproduzida, porque o artigo não define a categoria.
- **Viés de espectro (Limitações):** são 303 pacientes consecutivos **encaminhados para angiografia**, sem infarto prévio, com prevalência de 46%. Detrano (p. 309) alerta que o desempenho é melhor nesse tipo de população. A ferramenta **não** se aplica à triagem populacional.
- **Associações univariadas** (descritivas; nenhuma seleção feita com elas):
  - AUC: `ca` 0,75, `thalach` 0,75 (↓), `oldpeak` 0,74, `slope` 0,69, `age` 0,64, `trestbps` 0,57, `chol` 0,57 (IC 0,51–0,63).
  - V de Cramér corrigido: `thal` 0,52, `cp` 0,51, `ca` 0,48, `exang` 0,43, `slope` 0,38, `sex` 0,27, `restecg` 0,16, `fbs` 0,00.
  - Holm (13 testes): só `fbs` (p = 0,66), `chol` e `trestbps` (p = 0,078) ficam sem significância.
  - **Para a Discussão:** o núcleo `thal`/`cp`/`ca` coincide com o top-3 de Ahmadian 2025. É a referência para validar o SHAP na Fase 3. Nenhum preditor isolado passa de AUC 0,75, o que torna AUC multivariada > 0,95 suspeita de vazamento.
- **Colinearidade:** a maior é `oldpeak`–`slope`, ρ = 0,59 (ambos descrevem o segmento ST), abaixo do limiar 0,75 de Kuhn (p. 47). Correlações moderadas `oldpeak`/`slope`/`thalach` podem dividir o crédito no SHAP: citar ao interpretar.
- **Outliers:** as cercas de Tukey 1,5 sinalizam 20 valores; só `chol = 564` passa de 3 × IIQ (mulher de 67 anos, sem doença). Nenhum valor é fisiologicamente implausível. **Todos foram mantidos** (Kuhn p. 33–34: n pequeno, não remover às pressas).
  - 66 pacientes (22%) passam de `220 − idade` em FC máxima (até 29 bpm), o que é esperado pela dispersão da fórmula.
- **Assimetria:** `oldpeak` 1,26 (32,7% de zeros, inflada em zero) e `chol` 1,13; razão máx./mín. < 20 em todas. Box-Cox é inviável com zeros, então Yeo-Johnson fica como candidata só para LR/SVM.
- **Ausentes:** teste exato de Fisher, ausente × doença: OR 0,58, p = 0,69. Não há evidência de ausência informativa, com baixo poder (n = 6). Um indicador de ausência seria ele próprio um preditor de variância quase nula (razão 49,5 > 20; Kuhn p. 44–45), argumento objetivo para **não** criá-lo.
  - Mantidos os 303 (não 297). **Ao comparar com a literatura, anotar quem usa 297 (complete-case).**
- **Nível raro:** `restecg = 1` (ST-T) tem n = 4 (1,3%). Decisão da 1.2: manter os 3 níveis, com agrupamento ST-T ∪ HVE como análise de sensibilidade.
- **Não monotonicidade:** em `slope`, a inclinação plana (65%) supera a descendente (57%), contra 25% na ascendente. Justifica one-hot em vez de tratar `slope` como número nos modelos lineares.
- **Subgrupo por sexo:**
  - 97 mulheres (32%), com prevalência de 25,8%, contra 55,3% nos homens; só 25 mulheres doentes.
  - Relatar métricas por sexo, com IC largos declarados (TRIPOD+AI).
  - Ligação com a literatura de viés de sexo em cardiologia: as mulheres são sub-representadas nas amostras de angiografia.
- **Testes usados (Métodos):**
  - Mann-Whitney para as numéricas.
  - χ² para as categóricas, com p por permutação Monte Carlo (10⁴) quando há frequência esperada < 5 (`restecg`).
  - Holm; AUC com bootstrap estratificado (2.000).
  - Cramér's V com correção de viés de Bergsma (2013).
- **Decisões D1.1–D1.9** registradas no notebook e no JSON, para citar em Métodos ("Pré-processamento").

### 2.8 Pré-processamento e sentinelas de vazamento (Etapa 1.2)
Código em `src/tcc_diag/tabular/preprocessing.py`; notebook `02_tab_preprocessamento_pipeline.ipynb`; resumo em `reports/metrics/02_preprocessamento_resumo.json`.
- **Texto para Métodos (rascunho):** "Todo o pré-processamento (imputação por mediana/moda, padronização ou transformação de Yeo-Johnson, codificação one-hot) foi encapsulado em *pipelines* do scikit-learn e reajustado em cada fold de treino, de modo que nenhuma estatística do fold de teste influenciou o modelo (Kuhn & Johnson 2013, p. 42)."
- **Famílias:**
  - LR/SVM: padronização (ou Yeo-Johnson) + one-hot.
  - RF: one-hot, sem escala.
  - XGBoost/LightGBM: NaN nativo nas numéricas e em `ca`, one-hot nas nominais.
  - CatBoost: categorias nativas.
  - 22 colunas comuns às 5 primeiras famílias, o que facilita comparar o SHAP entre modelos.
- **One-hot nas árvores:** justificar com Kuhn p. 400 (categorias agrupadas × independentes, sem diferença prática).
- **Sentinela de rótulos embaralhados** (100 permutações, CV 10-fold, hiperparâmetros padrão):
  - AUC nula média entre 0,497 e 0,503 nos 6 modelos (dp ~0,05; p95 ≈ 0,57–0,59);
  - p = 1/101 em todos.
  - **Relatar como evidência de ausência de vazamento.** Figura `02_rotulos_embaralhados.png` (candidata a material suplementar).
- **Controle positivo** (Ambroise & McLachlan em miniatura: 500 variáveis de ruído, rótulos embaralhados, 30 repetições):
  - seleção das 10 "melhores" variáveis **fora** da CV: AUC = 0,714 ± 0,015;
  - **dentro** da CV: 0,488 ± 0,048.
  - **Dado de impacto para a Introdução/Discussão:** com dados sem nenhum sinal, o vazamento por seleção "cria" um modelo com AUC ~0,71. Figura `02_controle_positivo_selecao.png`. Prévia da etapa 2.6.
- **Achado de engenharia (CatBoost):** com as categorias tratadas por *target statistics*, um ajuste em 303 pacientes leva ~4,6–7 s, contra ~0,15 s com one-hot interno (`one_hot_max_size=4`), com AUC equivalente (0,904–0,913).
  - Na CV aninhada, a diferença é de ~10–15 h contra ~0,3 h.
  - O *ordered boosting* sozinho multiplica o custo por ~15.
  - Prokhorenkova (§3.1) motiva as TS para alta cardinalidade; aqui todas as categóricas têm ≤ 4 níveis.
  - Mencionar ao justificar a configuração da CatBoost.
- **Yeo-Johnson** (lambdas no fold de treino): assimetria de `chol` 1,23 → −0,01 e de `oldpeak` 1,28 → 0,13. Em `oldpeak` não chega a zero por causa do pico de 33% de zeros.
- **`restecg = 1` nos 30 folds externos:** está sempre no treino (4 pacientes em 20 folds, 3 em 8, 2 em 2).
- **Detalhe de reprodutibilidade:** `cat_features` como tupla. O `clone` do scikit-learn 1.9 falha com lista, porque a CatBoost faz *deepcopy* dos parâmetros.

### 2.9 Protocolo de CV aninhada e modelos de referência (Etapa 2.1)
Código em `src/tcc_diag/tabular/{nested_cv,models}.py`; notebook `03_tab_modelagem_cv_aninhada.ipynb`; resumo em `reports/metrics/03_cv_aninhada_resumo.json`. As predições OOF ficam em `reports/metrics/tab_oof_{dummy,lr}.csv` e os folds em `data/interim/splits/heart_outer_folds.csv` (SHA-256 no JSON).
- **Texto para Métodos (rascunho):** "O desempenho foi estimado por validação cruzada aninhada. O laço externo usou 10 folds estratificados repetidos 3 vezes (30 conjuntos de teste), idênticos para todos os modelos (Kuhn & Johnson 2013, p. 78–79). Em cada treino externo, os hiperparâmetros foram escolhidos por busca bayesiana (Optuna, TPE; 50 tentativas) maximizando a AUC média de uma CV estratificada interna de 5 folds. O modelo foi então reajustado no treino externo inteiro e avaliado uma única vez no fold externo. Relatamos a média e o desvio-padrão nos 30 folds e um IC 95% corrigido para a dependência entre folds (Nadeau & Bengio 2003)."
- **Resultados de referência** (30 folds externos; métricas com limiar 0,5 provisórias):
  - **Dummy:** AUC 0,500; Brier 0,248; acurácia 0,541. É o piso de referência.
  - **LR, discriminação:** AUC 0,913 ± 0,050; IC95% corrigido 0,874–0,951; AUC agregada por repetição 0,897–0,908.
  - **LR, no limiar 0,5:** acurácia 0,848 ± 0,071; sensibilidade 0,791; especificidade 0,896; MCC 0,698 ± 0,146.
  - **LR, probabilidades e treino:** Brier 0,122; AUC no treino 0,931 (gap ≈ 0,02).
- **Otimismo da busca ≈ 0 na LR:** melhor AUC interna 0,913 × externa 0,913, diferença de −0,0002. Isso confirma Kuhn p. 78 para n moderado e 3 hiperparâmetros. **Não generalizar** antes de ver os modelos flexíveis (2.2).
- **Hiperparâmetros estáveis:** L2 em 29 de 30 folds; C mediano ≈ 0,17 (0,04–1,35), longe dos limites; Yeo-Johnson escolhido em 6 de 30. A busca converge: o ganho médio é de 0,0006 depois da 20ª tentativa e de 0,0002 depois da 30ª; a melhor tentativa saiu, em mediana, na 33ª.
- **AUC interna × externa por fold: ρ de Spearman = −0,79.** Treino e teste de um fold são complementares: um fold externo "difícil" deixa o treino "fácil". O melhor valor interno de um fold não prevê o externo; só a média sobre muitos folds é confiável (bom argumento para a Discussão sobre relatar validação interna).
- **Ruído do fold:** o dp de 0,05 da AUC entre folds de ~31 pacientes é bem maior que a variação da AUC interna (dp 0,007). Isso justifica comparações **pareadas por fold** (2.3) e o IC corrigido: o IC t ingênuo seria ~2,1× mais estreito.
- **Por sexo (descritivo; T16):**
  - AUC nas mulheres 0,918 (IC95% 0,843–0,973; 25 doentes) × homens 0,888 (0,838–0,930).
  - A probabilidade média prevista nas mulheres (≈ 0,32) supera a prevalência observada (0,26), o que sugere superestimação do risco feminino. **Verificar a calibração por sexo na 2.4.**
- **Sentinela da CV aninhada** (rótulos embaralhados; 10 permutações × 10 folds × 50 tentativas):
  - AUC externa nula 0,494 ± 0,042 (0,44–0,57);
  - melhor AUC interna nula 0,540 ± 0,026: é o otimismo que um estudo sem laço externo relataria sob H0;
  - rótulos reais superam todas as permutações (p = 1/11).
- **Comparação com a literatura:** a acurácia da LR (0,848) supera um pouco a de Ahmadian 2025 (Tab. 8, p. 14: 0,798–0,835 em CV 10-fold com seleção ANOVA, mesmos dados). **[Corrigido na etapa 2.2]** Alsabhan 2025 (0,848) **não** é comparável: usa a junção dos 4 centros (p. 3), com ~1.020 linhas.
- **Detalhes de reprodutibilidade:**
  - semente interna = 42·1000 + 100·repetição + fold;
  - resultado idêntico com 1, 2, 3 ou 14 processos (testado);
  - `penalty` está obsoleto no scikit-learn 1.9, por isso L1/L2 via `l1_ratio` com `liblinear`;
  - coincidência verificada: as repetições 1 e 3 têm a mesma AUC agregada (0,90805), com exatamente 2.096 pares discordantes cada, embora as predições difiram (r = 0,984). Não é erro.
- **Custo:** LR ~2,5 min (7.500 ajustes; ~60 ms por ajuste, dominado pelo overhead do `ColumnTransformer`); sentinela ~7 min.

### 2.10 Cinco modelos na CV aninhada (Etapa 2.2)
Notebook `03b_tab_modelos_cv_aninhada.ipynb`; cálculo em `scripts/run_tab_nested_cv.py` (cache validado); resumo em `reports/metrics/03b_cv_aninhada_modelos_resumo.json`; tabela em `reports/tables/03b_cv_aninhada_modelos.csv`.
- **Resultado central: nenhum modelo supera a LR.**

  | modelo | AUC (IC95% corrigido) | Δ vs LR [IC] | Brier | acurácia@0,5 | MCC@0,5 |
  |---|---|---|---|---|---|
  | LR | 0,913 (0,874–0,951) | — | 0,122 | 0,848 | 0,698 |
  | SVM-RBF | 0,906 (0,867–0,945) | −0,007 [−0,017; 0,004] | 0,121 | 0,837 | 0,676 |
  | RF | 0,910 (0,870–0,950) | −0,003 [−0,018; 0,012] | 0,149 | 0,832 | 0,668 |
  | XGBoost | 0,906 (0,863–0,949) | −0,007 [−0,026; 0,012] | 0,125 | 0,832 | 0,669 |
  | LightGBM | 0,903 (0,859–0,947) | −0,010 [−0,029; 0,009] | 0,125 | 0,831 | 0,668 |
  | CatBoost | 0,908 (0,869–0,947) | −0,005 [−0,023; 0,014] | 0,127 | 0,838 | 0,679 |

  A amplitude entre os modelos (0,01) é 5× menor que o dp entre folds (0,05). **Mensagem para o artigo:** no Cleveland, com protocolo limpo, os modelos de boosting e a RF **não** superam a regressão logística. Isso concorda com Kuhn p. 79 e contrasta com a literatura que relata o contrário.
- **Otimismo cresce com a flexibilidade:** LR −0,000; RF 0,004; CatBoost 0,005; XGBoost 0,007; SVM 0,008; LightGBM 0,011.
  - Pela AUC **interna** (o que um estudo sem laço externo relataria), todos empatam em 0,913–0,915, e o LightGBM pareceria igual à LR.
  - Pela **externa**, o LightGBM é o pior. **O laço externo muda a ordenação.** Bom argumento para a Discussão.
- **Gap treino − externa:** LR 0,018; SVM 0,024; RF 0,039; XGBoost e CatBoost 0,050; LightGBM 0,058. O boosting fica no limite de 0,05 do plano ou acima dele; detalhar na 2.4.
- **Os modelos escolhem configurações quase aditivas:**
  - XGBoost e CatBoost com profundidade mediana de 2,5 e learning rate de ~0,01–0,02;
  - SVM com γ ≈ 0,001 (kernel quase linear);
  - RF com `mtry` = 1 em 18 de 30 folds.
  - O sinal do Cleveland é aproximadamente aditivo e linear, o que explica a LR.
- **Limites do espaço (decisão D2.9):**
  - Na 1ª rodada, `mtry` = 2 (limite) em 21 de 30 folds e a profundidade da CatBoost = 2 em 15 de 30. As faixas foram ampliadas até o mínimo natural.
  - A AUC não mudou: RF Δ −0,001 [−0,007; 0,004]; CatBoost Δ −0,002 [−0,011; 0,008]. A superfície é plana.
  - A 1ª rodada está guardada em `reports/metrics/rodada1_faixa_estreita/`. Relatar como análise de robustez.
- **CatBoost Ordered × Plain** (sensibilidade pareada com os hiperparâmetros do Plain):
  - ΔAUC −0,002 [−0,009; 0,005]; Ordered melhor em 11, pior em 14 e empate em 5 dos folds; Wilcoxon p = 0,28.
  - Não confirma o ganho "em datasets pequenos" de Prokhorenkova (p. 8), cujos "pequenos" têm < 40 mil exemplos.
  - Decisão: Plain (12× mais barato).
- **Sentinelas** (5 permutações × 10 folds × 20 tentativas):
  - AUC externa nula de 0,472 a 0,516; interna nula de 0,527 a 0,567; real (0,903–0,913) muito acima do máximo nulo (≤ 0,58).
  - A CatBoost fica levemente abaixo de 0,5 (0,472), dentro da tolerância; o vazamento puxaria a AUC para cima.
- **Por sexo:**
  - Todos discriminam um pouco melhor nas mulheres (AUC 0,918–0,933 × 0,877–0,888).
  - **Todos superestimam o risco feminino:** p̂ média de 0,29 (SVM) a 0,37 (RF) contra prevalência de 0,26; os homens ficam levemente subestimados.
  - É um padrão dos dados, não de um modelo. Calibração por sexo obrigatória na 2.4 (T16).
- **Literatura (mesmos dados):**
  - Ahmadian: RF e SVM em 0,80–0,83 batem com os nossos.
  - O XGBoost deles (0,862, Tab. 13, p. 15), com hiperparâmetros "re-tuned" na mesma CV, fica 3 pontos acima do nosso (0,832). Isso ilustra o otimismo sem laço externo; a etapa 2.6(a) mede essa diferença.
- **Engenharia e reprodutibilidade:**
  - Dummy e LR foram refeitos pelo script e saíram **idênticos** aos do notebook 03 (hiperparâmetros, métricas e cada probabilidade).
  - Cache validado por SHA-256 dos folds + assinatura do código da receita + protocolo.
  - Custo da CV aninhada: RF 19 min (1.000 árvores); CatBoost 3,5; SVM 1,7; XGBoost 1,2; LightGBM 0,8; LR 1,2.
  - `SVC(probability=True)` está obsoleto no scikit-learn 1.9; usar `CalibratedClassifierCV(SVC(), ensemble=False)`.
- **Correção registrada (revista na etapa 2.6):** Alsabhan 2025 não é o Cleveland-303 limpo. O artigo diz usar a junção de 4 centros (p. 3), mas o teste de 204 pacientes corresponde a ~1.020 linhas, o que sugere o `heart.csv` do Kaggle (= Cleveland duplicado; §2.16), e não a junção real (920 → teste de 184). Ao mesmo tempo, a RF com 0,878 é incompatível com duplicatas não removidas. **Origem dos dados: incerta**; o trabalho fica fora das comparações diretas (nota no notebook 03, §2.9, §4.2).

### 2.11 Comparação estatística e campeão (Etapa 2.3)
Notebook `04_tab_comparacao_campeao.ipynb`; funções em `src/tcc_diag/stats.py` (testadas em `tests/test_stats.py`; DeLong conferido contra força bruta); resumo em `reports/metrics/04_comparacao_campeao_resumo.json`; tabelas `reports/tables/04_teste_t_corrigido_pares.csv` e `04_bayes_rope_vs_lr.csv`.
- **Texto para Métodos (rascunho):** "Como os folds de validação cruzada compartilham dados de treino, as comparações entre modelos usaram o teste t pareado corrigido de Nadeau e Bengio (2003), na forma de Bouckaert e Frank (2004), com correção de Holm para os 15 pares, e o teste t bayesiano correlacionado (Corani & Benavoli 2015) com região de equivalência prática de ±0,01. O teste de Friedman com pós-teste de Nemenyi (Demšar 2006) e o teste de DeLong sobre as predições fora-da-amostra foram usados como análises complementares. O modelo final foi escolhido pela regra de um erro-padrão (Kuhn & Johnson 2013, p. 75): o modelo mais simples cuja AUC média estivesse a até um erro-padrão da melhor."
- **Resultados:**
  - **AUC, nenhuma diferença:** Friedman p = 0,24 (postos 2,97–3,97; CD = 1,38); t corrigido com Holm p = 1 em todos os 15 pares (p brutos 0,19–0,97); DeLong p ≥ 0,27 nas 15 comparações (5 modelos × 3 repetições).
  - **Equivalência (ROPE ±0,01):** P(modelo supera a LR) ≤ 0,06 para todos; P(equivalentes) de 0,49 a 0,79; P(LR melhor) de 0,16 a 0,49. **Evidência positiva** de equivalência ou de vantagem da LR, e não só falta de poder.
  - **Brier:** Friedman p = 1,6 × 10⁻⁵, com a RF pior que todos (Nemenyi p ≤ 0,015). No t corrigido, LR × RF dá Δ = 0,027, p bruto 0,007, mas p de Holm 0,098. No bayesiano, a RF é pior que a LR com P = 0,96.
  - **Ranking entre repetições:** a LR é a 1ª nas repetições 1 e 3 e a 3ª na 2, onde a RF é a 1ª. **Uma única CV 10-fold poderia ter "eleito" a RF.** Bom argumento sobre o valor de repetir a CV.
- **Campeão = Regressão Logística:**
  - Tem a maior AUC média (0,913) e é o modelo mais simples.
  - É campeã com o EP ingênuo (0,009; 5 modelos dentro de 1 EP) e com o corrigido (0,019; 6 modelos dentro).
  - **Frase para o Resumo/Conclusão:** "No Cleveland, com protocolo livre de vazamento, nenhum dos cinco modelos de *machine learning* superou a regressão logística; a probabilidade a posteriori de qualquer um deles superá-la por mais de 0,01 de AUC foi ≤ 6%."
- **Modelo de árvore de referência para o XAI (Fase 3): CatBoost.** Tem o 2º melhor posto médio (3,22) e Brier equivalente ao da LR. A RF foi descartada como referência por ter Brier pior; isso será reavaliado após a calibração da 2.4.
- **Para a Discussão:** a ausência de ganho dos modelos complexos é coerente com:
  - o sinal quase aditivo (configurações rasas escolhidas na 2.2);
  - o n pequeno;
  - Kuhn p. 79 ("considerar o modelo mais simples que aproxima razoavelmente o desempenho dos complexos").
  - Contrasta com a literatura que relata boosting > LR sem laço externo (Ahmadian) ou com outra população e SMOTE antes do split (Alsabhan).

### 2.12 Sobreajuste, calibração e limiar (Etapa 2.4)
Notebook `04a_tab_overfitting_calibracao.ipynb`; código em `src/tcc_diag/tabular/evaluation.py`; resumo em `reports/metrics/04a_overfitting_calibracao_resumo.json`; tabelas `reports/tables/04a_calibracao_recalibracao.csv` e `04a_limiares_aninhados.csv`.
- **Texto para Métodos (rascunho):** "Limiares de decisão e recalibração foram derivados sem acesso aos dados de avaliação (Kuhn & Johnson 2013, p. 425). Em cada fold externo, o modelo com os hiperparâmetros selecionados gerou predições fora-da-amostra por validação cruzada interna de 5 folds no conjunto de treino. Nessas predições foram ajustados um recalibrador logístico com intercepto por sexo (Platt 2000) e os limiares, que então foram aplicados, congelados, ao fold externo. A calibração foi avaliada pela inclinação e pela calibração-na-média (Van Calster et al. 2019), no geral e por sexo."
- **Sobreajuste:**
  - O gap treino − validação da LR é de 0,018; nos boostings, de 0,03 a 0,06.
  - **Curvas de aprendizado em platô:** a AUC de validação sobe ≤ 0,006 de 60% para 100% do treino, ficando em ~0,91–0,92 para todos.
  - O teto é a informação das 13 variáveis, não o n. **Frase para a Discussão:** ganhar desempenho exigiria variáveis novas (por exemplo, imagem), e não modelos mais flexíveis nem mais pacientes da mesma população.
- **Achado principal (calibração por sexo):**
  - Todos os modelos superestimavam o risco feminino (CITL das mulheres de −0,33 a −0,64).
  - **Diagnóstico:** a penalização L2 escolhida pela busca (C ≈ 0,17) encolhe o coeficiente de `sex` (0,55 contra 1,57 sem penalização) e puxa as mulheres (26%) para a prevalência geral (46%).
  - Sem penalização, a superestimação some (CITL −0,03), mas a inclinação geral cai para 0,76 (sobreajuste).
  - **A recalibração Platt + sexo resolve os dois:** na LR, a CITL das mulheres vai de −0,53 para 0,04, a inclinação fica em 0,94 e o Brier cai de 0,122 para 0,117, com a AUC preservada (0,915).
  - **Mensagem:** a calibração geral da LR parecia perfeita (CITL −0,06) e escondia o erro no subgrupo. Avaliar a calibração por subgrupo é necessário (TRIPOD+AI; justiça algorítmica).
- **RF:** muito "tímida" sem recalibração (inclinação 2,53; Brier 0,149). Com Platt, fica com Brier 0,121, equivalente aos demais. O Brier ruim da 2.2/2.3 era um problema de calibração, não de discriminação.
- **Limiar:**
  - Youden não melhora o 0,5 na probabilidade calibrada (MCC 0,678 × 0,695), o que confirma o alerta de Kuhn p. 425 / Ewald 2006.
  - **Desempenho de referência da LR no limiar 0,5 (calibrado):** sensibilidade 0,805, especificidade 0,880, VPP 0,857, VPN 0,849, acurácia 0,846, MCC 0,695 (IC corrigido 0,599–0,792).
  - A regra sensibilidade ≥ 0,90 dá 0,895 de sensibilidade, mas só 0,719 de especificidade (MCC 0,623).
- **Zona equívoca (Kuhn p. 254), com limiares aninhados:**
  - baixo risco (p < ~0,19; VPN 0,93; 6,4% dos doentes);
  - indeterminado (23%);
  - alto risco (p ≥ ~0,55; VPP 0,88; 9,6% dos sadios).
  - Com o limiar único 0,5, ~20% dos doentes seriam "negativos". **Desenho proposto para a interface.**
- **Metas do plano (§5) atingidas:** AUC 0,913 ≥ 0,88; acurácia 0,846; MCC 0,695 ≥ 0,65; gap 0,018 < 0,05; nenhuma AUC > 0,95.

### 2.13 Modelo final, artefato e teste de estresse (Etapa 2.5)
Notebook `04c_tab_modelo_final.ipynb`; código em `src/tcc_diag/tabular/final_model.py`; script `scripts/train_heart_final.py`; artefatos em `models/heart/` (`manifest.json`, `golden_predictions.csv`, `model_card.md` versionados; `.joblib` regenerável).
- **Texto para Métodos (rascunho):** "O modelo final foi obtido aplicando aos 303 pacientes o mesmo procedimento avaliado pela validação cruzada aninhada: busca de hiperparâmetros, ajuste, recalibração logística com intercepto por sexo e derivação dos limiares, estes dois últimos em predições fora-da-amostra de uma validação cruzada 5-fold repetida 10 vezes. O desempenho esperado do modelo é o estimado pela validação aninhada (Varma & Simon 2006)."
- **Modelo final:**
  - LR com C = 0,183, L2 e Yeo-Johnson; C no percentil 53 dos 30 folds.
  - Recalibração: logit p' = −0,441 + 1,145·logit(p) + 0,584·sexo.
  - Faixas: baixo risco p < 0,180; alto risco p ≥ 0,540, próximos das medianas aninhadas (0,19 e 0,55).
- **Reprodutibilidade:** o retreino do zero reproduz parâmetros, limiares e cada probabilidade (≤ 1e-12, testado). O artefato é conferido por SHA-256 antes de carregar.
- **Coeficientes** (IC bootstrap, 500 reamostras):
  - Efeitos estáveis: `ca` (+0,86/dp; OR 2,4), `cp` = 4 (+0,71), sexo masculino (+0,58), `thal` = 7 (+0,52), `exang` (+0,51), `oldpeak` (+0,27); `thal` = 3 (−0,69), `cp` = 3 (−0,53), `slope` = 1 (−0,46), `thalach` (−0,36), `restecg` = 0 (−0,34).
  - Instáveis: idade, colesterol, pressão, `fbs`.
  - Todas as direções são clinicamente plausíveis (teste automático).
- **Achado do teste de estresse (importante para a interface e a Discussão):**
  - Sem `ca` e `thal` no próprio Cleveland, a AUC cai de 0,913 para 0,867, mas, **pior, o risco é subestimado**: risco médio previsto de 0,28 contra 0,46 (CITL +1,18), e os doentes em "baixo risco" vão de 5% para 20%.
  - Causa: a imputação pela moda usa os valores de um paciente saudável.
  - **Mensagem:** imputação "neutra" não é neutra quando a moda é o valor normal. A ferramenta exige esses exames ou usa um modelo próprio sem eles (etapa 2.5b).
- **Outros centros** (modelo sem ajuste; `ca`/`thal` quase sempre ausentes):
  - Hungria: AUC 0,893 (0,853–0,931), com risco subestimado (0,28 contra 0,36).
  - VA: 0,705. Suíça: 0,729 (IC 0,55–0,89; só 8 sadios).
  - Coerente com Detrano 1989 (p. 307). Tratado como **teste de estresse**, não como validação externa.
- **Model card** com os 9 grupos da Tabela 1 de Abgrall et al. 2024 (p. 5), gerado a partir do manifesto para que os números não divirjam. **Correção (6.2, §2.39):** a tabela tem 10 itens (o 10º, retorno e notificação, foi acrescentado), e o hash do card ficou desatualizado depois do novo export da 2.5b (D6.5).
- **Citação para a Discussão (Abgrall et al. 2024, p. 6):** "em IA médica, quando os modelos se baseiam em dados estruturados e fundamentados na fisiopatologia, a diferença de desempenho entre modelos interpretáveis e complexos costuma ser mínima." Sustenta diretamente o resultado das etapas 2.2–2.3.

### 2.14 Viés × variância, treino/validação/teste e otimização (análise complementar 2.5c)
Notebook `04e_tab_vies_variancia.ipynb`; resumo em `reports/metrics/04e_vies_variancia_resumo.json`; tabela `reports/tables/04e_curvas_validacao.csv`. Pedido do discente após a 2.5.
- **Curvas de validação (Brier, CV 5 × 3):** LR, SVM, XGBoost, LightGBM e CatBoost estão no vale da curva; o excesso de Brier no ponto escolhido é ≤ 0,0035. Na LR, o C escolhido (0,17) cai no vale (mínimo em 0,32), entre a região de viés (C < 0,03) e a de variância (C > 3).
- **Achado — o ótimo de viés-variância depende da métrica:**
  - Na RF, aumentar a folha mínima de 1 para 10 **sobe** a AUC (0,909 → 0,919) e **piora** o Brier (0,127 → 0,162).
  - A busca por AUC escolheu folhas grandes, que preservam a ordenação, mas achatam as probabilidades.
  - Isso explica a inclinação de calibração de 2,53 da RF (2.4), corrigida pela recalibração.
  - **Frase para a Discussão:** otimizar hiperparâmetros por AUC pode descalibrar as probabilidades; por isso a calibração é avaliada e corrigida separadamente.
- **Decomposição viés² + variância (CV 5 × 20; cada paciente com 20 predições):**
  - Brier = viés² + ruído + variância. LR: 0,1175 = 0,1165 + 0,0010; a variância é só 0,8% do erro.
  - SVM e boostings têm ~2× a variância da LR (1,5–1,6% do erro); a RF tem variância mínima, mas o maior viés (0,163).
  - O erro de todos é dominado por viés² + ruído irredutível (~0,116): o **limite de informação das 13 variáveis**, coerente com o platô das curvas de aprendizado.
  - Na LR ao longo de C aparece a curva clássica: viés domina com C ≤ 0,008; a variância triplica com C ≥ 3; o mínimo fica em C 0,15–0,66, onde estão o C dos folds (0,166) e o do modelo final (0,183).
- **Holdout único × CV aninhada:**
  - Em 200 divisões 80/20 (61 pacientes de teste), a AUC da LR vai de **0,812 a 0,986** (90% entre 0,853 e 0,957) e a acurácia de 0,74 a 0,97.
  - A CV aninhada dá 0,913 (IC 0,874–0,951) usando os 303 pacientes.
  - **Argumento para Métodos** (Kuhn p. 67; Hawkins et al. 2003): com n pequeno, um teste fixo é impreciso; a CV aninhada é o esquema treino/validação/teste repetido.
  - Também explica a dispersão da literatura (Ahmadian: 93,3% em holdout de 60 contra 86,2% em CV).
- **Otimização:**
  - A LR (`liblinear`, problema convexo) convergiu em 5–6 iterações, sem avisos.
  - No boosting, o learning rate escolhido é pequeno (0,010–0,021, *shrinkage* forte; Kuhn p. 206) e tem correlação negativa com o nº de árvores (ρ −0,27 a −0,52): a busca respeitou o compromisso teórico.
- **Número de parâmetros (eventos por variável):**
  - A LR tem 22 coeficientes + intercepto para 139 eventos: EPV ≈ 6,3, abaixo da regra clássica de 10 (Peduzzi et al. 1996, externo).
  - Justifica a penalização L2, que controla a variância.
  - A inclinação de calibração ≈ 0,94–1,0 após recalibração confirma ausência de sobreajuste.
  - Referência externa sugerida: Riley et al. 2020 (BMJ), tamanho de amostra para modelos de predição.

### 2.15 Modelo reduzido sem fluoroscopia e cintilografia (Etapa 2.5b)
Notebook `04d_tab_modelo_reduzido.ipynb`; artefatos `models/heart/{manifest_reduzido.json, golden_predictions_reduzido.csv, model_card_reduzido.md}`; resumo em `reports/metrics/04d_modelo_reduzido_resumo.json`.
- **Variáveis:**
  - Excluídas: `ca` (fluoroscopia) e `thal` (cintilografia com tálio).
  - `slope` fica: vem do mesmo teste ergométrico que `oldpeak`, `exang` e `thalach` (Detrano et al. 1989, p. 305; `heart-disease.names`, atributo 41).
  - O plano previa excluir `slope`, mas a falta dela na Hungria é qualidade do banco, não indisponibilidade do exame.
- **Valor dos exames:** `ca` + `thal` valem +0,035 de AUC na LR (IC corrigido 0,006–0,065; p = 0,02; P(> 0,01) = 0,96) e +0,043 na CatBoost. **Frase para a Discussão:** fluoroscopia e cintilografia agregam valor diagnóstico mensurável sobre a clínica e o teste ergométrico.
- **Sem os exames, a não linearidade também não ajuda:** CatBoost reduzida − LR reduzida = −0,012 (IC −0,039 a 0,015). A receita continua sendo a LR.
- **LR reduzida (CV aninhada):**
  - AUC 0,877 (IC 0,832–0,923).
  - Recalibrada com Platt + sexo: inclinação 0,99; CITL geral 0,00, mulheres 0,06, homens −0,02. Antes da recalibração, as mulheres voltavam a ser superestimadas (CITL −0,35).
  - No limiar 0,5: sensibilidade 0,762, especificidade 0,841, MCC 0,613.
  - Três faixas: 35% indeterminados (23% no completo), VPN do baixo risco 0,923, 6% dos doentes em baixo risco.
- **Reduzido × completo imputado (proibido):**
  - AUC 0,880 × 0,867.
  - Risco médio previsto 0,458 × 0,281 (prevalência 0,459).
  - Doentes em "baixo risco": 6% × 20%.
  - VPN: 0,923 × 0,818.
- **Modelo final reduzido:** C = 0,549 (menos regularização: 17 colunas), sem Yeo-Johnson; recalibração b = 0,97, c = 0,54; faixas: p < 0,175 e p ≥ 0,627.
- **Outros centros** (o reduzido é o modelo certo onde `ca`/`thal` faltam):
  - Hungria: AUC 0,887; doentes em baixo risco 17% → 6,6%. A calibração passa de subestimar (CITL +0,61) a superestimar levemente (−0,43), o lado seguro para triagem.
  - VA: AUC 0,705 → 0,729; doentes em baixo risco 16% → 1,3%.
  - Suíça: AUC 0,729 → 0,772; 16,5% → 4,3%.
- **Regra da interface:** `ca` e `thal` presentes → modelo completo; qualquer um ausente → reduzido, com aviso do desempenho menor.
- **Detalhe de engenharia:**
  - O objeto `HeartRiskModel` passou a guardar as variáveis exigidas (`features`).
  - O artefato do completo foi regenerado com um SHA-256 novo, mas predições, hiperparâmetros e limiares ficaram idênticos (as predições de referência versionadas não mudaram).

### 2.16 Replicação do vazamento (Etapa 2.6)
Notebook `04b_tab_replicacao_vazamento.ipynb`; código em `src/tcc_diag/tabular/leakage.py`; script `scripts/run_tab_leakage.py` (~30 min, com cache); resumo em `reports/metrics/04b_replicacao_vazamento_resumo.json`; síntese em `reports/tables/04b_sintese_vazamento.csv`; **figura central** `reports/figures/04b_vazamento_protocolos.png`.
- **Desenho (texto para Métodos):** "Para quantificar o efeito do protocolo de avaliação, os mesmos modelos (regressão logística, random forest e XGBoost, com hiperparâmetros padrão) foram avaliados nos mesmos dados e sementes sob cinco protocolos encontrados na literatura e sob o protocolo correto correspondente, alterando apenas o passo com vazamento. Relatamos a diferença pareada por semente (30 sementes; 200 no split único) com intervalo de 95% entre sementes."
- **Resultados (acurácia; Δ = vazamento − correto):**

  | mecanismo | LR | RF | XGBoost |
  |---|---|---|---|
  | (d) `heart.csv` do Kaggle com duplicatas × deduplicado | 0,859 × 0,861 (−0,2 p.p.) | **0,997 × 0,827 (+17,0)** | **0,996 × 0,802 (+19,4)** |
  | (e) melhor de 200 splits únicos × mediana | 0,934 × 0,852 (+8,2) | 0,951 × 0,820 (+13,1) | 0,918 × 0,803 (+11,5) |
  | (b) SMOTE antes do split × só no treino | +1,5 | +2,4 | +2,5 |
  | (c) seleção ANOVA fora da CV × dentro (aninhada) | +1,0 | +1,4 | +1,7 |
  | (a) CV não aninhada × aninhada (AUC) | +0,003 | +0,006 (20 tentativas) | +0,010 |

- **Mensagens para o artigo:**
  1. As acurácias de 0,97–1,00 da literatura com o `heart.csv` do Kaggle são reproduzidas **com os nossos próprios RF/XGBoost** só pelo split aleatório de um arquivo duplicado: 96% das linhas de teste têm cópia no treino. Upadhyayula 2025 (p. 11–12) relata RF/XGBoost com 0,97 e AUC 0,99.
  2. Um único split 80/20 pode relatar de 0,67 a 0,95 de acurácia com os mesmos modelos e pacientes; acurácias ≥ 0,90 aparecem por sorte em 12% dos splits da LR.
  3. **Todos os mecanismos favorecem os modelos flexíveis em relação à LR.** As duplicatas invertem a ordem (RF/XGBoost +14 pontos sobre a LR com elas; −3 a −6 sem elas); a CV não aninhada faz o XGBoost empatar com a LR (0,9156 × 0,9154), quando na aninhada ele perde (0,906 × 0,913). **Isso explica por que a literatura relata boosting > LR, e o protocolo limpo não.**
  4. SMOTE antes do split e seleção fora da CV têm efeito moderado no Cleveland (classes quase equilibradas; 13 variáveis todas informativas); com desequilíbrio forte ou muitas variáveis de ruído, o efeito cresce (controle positivo da etapa 1.2: 0,49 → 0,71).
- **Achado de auditoria — o `heart.csv` do Kaggle é o Cleveland duplicado:**
  - As 302 linhas únicas das 1.025 coincidem com 302 dos 303 pacientes do `processed.cleveland.data` (teste automático).
  - As codificações estão embaralhadas (`cp`, `slope`, `restecg`, `thal`) e o **alvo está invertido**: `target` = 1 significa **sem** doença.
  - A descrição do Kaggle ("junção de 4 centros") é incorreta: a junção real tem 920 pacientes.
  - Estudos que leiam `target` = 1 como doença teriam as direções de risco invertidas nas explicações. É uma hipótese a verificar caso a caso.
- **Ressalvas:**
  - Os protocolos replicam o que os artigos **descrevem**.
  - Em (a), a RF usou 20 tentativas (custo), o que torna o vazamento medido conservador.
  - (b) e (c) foram medidos numa base onde esses mecanismos têm efeito moderado.

### 2.17 SHAP: explicação global (Etapa 3.1)
Notebook `05_tab_xai_shap.ipynb`; código em `src/tcc_diag/tabular/explain.py`; resumo em `reports/metrics/05_shap_resumo.json`; tabela `reports/tables/05_shap_importancia.csv`.
- **Texto para Métodos (rascunho):** "As predições foram explicadas com valores SHAP exatos na escala de log-odds. Para a regressão logística usamos o Linear SHAP (Lundberg & Lee 2017, Corolário 1), aplicado à saída recalibrada que a ferramenta exibe, que permanece linear nas variáveis. Para a CatBoost usamos o TreeSHAP *interventional* com o conjunto de treino como referência (Lundberg et al. 2020). As contribuições das variáveis indicadoras do one-hot foram somadas por variável clínica. Verificamos a acurácia local (soma das contribuições = saída do modelo) e a estabilidade do ranking de importância entre os 30 folds externos (ρ de Spearman e W de Kendall)."
- **Exatidão:** erro máximo de aditividade de 1–4 × 10⁻¹⁵ (meta < 10⁻⁶), também nos 60 modelos de fold. A probabilidade exibida pela ferramenta é reconstruída a partir do SHAP com erro de 2 × 10⁻¹⁶.
- **Importância global** (média de |SHAP|, log-odds; LR recalibrada / CatBoost): `ca` 0,83 / 0,60; `thal` 0,64 / 0,57; `cp` 0,62 / 0,55; depois sexo, `slope`, FC máxima, `oldpeak`, `exang`; no fim colesterol, idade, `fbs`.
  - **O top-3 (`ca`, `thal`, `cp`) é idêntico na LR, na CatBoost e no XGBoost de Ahmadian et al. 2025 (p. 12–13).** ρ entre os rankings da LR e da CatBoost = 0,90. Coerente com a EDA (associações univariadas mais fortes).
- **Sexo:** na saída recalibrada, a contribuição do sexo dobra (0,25 → 0,54), porque inclui o termo de recalibração c = +0,58, que devolve o efeito encolhido pela regularização (etapa 2.4). As demais contribuições só são multiplicadas por b = 1,145. Na LR crua o sexo seria o 6º. **Explicar isso na interface.**
- **Interações (CatBoost):** só 11,7% da atribuição está em interações; os pares mais fortes (idade × `thal`, `cp` × `thal`, `cp` × `ca`) são pequenos (≤ 0,034 log-odds). **O sinal é quase aditivo, o que explica pelo lado da explicação por que a CatBoost não supera a LR.**
- **Estabilidade entre os 30 folds:** LR com ρ mediano 0,91 e W 0,89; CatBoost com ρ 0,92 e W 0,91 (meta ≥ 0,8). O top-3 fica no topo em quase todos os folds; as intermediárias trocam de posição (pior par ρ = 0,64–0,67). Interpretar o topo, não a ordem fina.
- **Direções clínicas coerentes nos dois modelos:** `ca`, `thal` = 7, `cp` = 4, sexo masculino, `oldpeak`, `exang` e `slope` plano ou descendente aumentam o risco; FC máxima alta, `thal` normal e dor não anginosa reduzem. A maior contribuição individual é `ca` = 3 (~ +2,5 log-odds).
- **Idade, um exemplo para a Discussão sobre causalidade:**
  - Contribuição levemente negativa na LR e positiva na CatBoost, embora a associação univariada seja positiva (AUC 0,64).
  - O efeito da idade é carregado por variáveis correlacionadas (`ca`, `thalach`), e o resíduo condicional é pequeno e instável.
  - Ilustra que SHAP descreve o modelo e não causas (Carriero et al. 2025, p. 2–3: "descrições, não explicações"; Cinà et al. 2022, p. 7).
- **A importância depende do modelo:** a LR dá peso linear forte à FC máxima (±1 log-odds); a CatBoost (árvores rasas) quase não a usa (±0,2) e concentra o crédito nas categóricas. A discriminação é a mesma, mas a repartição do crédito entre variáveis correlacionadas difere.
- **Viés de espectro na leitura:** colesterol, PA, glicemia e idade pesam pouco porque, numa população já encaminhada para angiografia, seu efeito já está refletido nos exames funcionais (T15).
- **Correção de páginas do plano original:** Carriero 2025 → p. 2–3 (não p. 6); Cinà 2022 → p. 7 (não p. 5).
- **Detalhe técnico:** a CatBoost exige rótulos nos `Pool`s mesmo para o SHAP interventional, mas eles não entram no cálculo (verificado: rótulos diferentes dão valores idênticos; teste automático).

### 2.18 Concordância das explicações entre os seis modelos (Etapa 3.2)
Notebook `05b_tab_xai_shap_modelos.ipynb`; resumo em `reports/metrics/05b_shap_modelos_resumo.json`; tabela `reports/tables/05b_shap_importancia_modelos.csv`.
- **Desenho:**
  - Os 6 modelos são explicados na mesma escala (log-odds, sem recalibração) e com o mesmo conjunto de referência (100 pacientes).
  - Hiperparâmetros: as medianas dos folds.
  - Métodos: LR exato, XGBoost/LightGBM/CatBoost com TreeSHAP *interventional*, SVM e RF por permutação.
  - A soma das contribuições fecha em < 10⁻⁶ em todos (XGBoost em float32: 2 × 10⁻⁶).
- **Concordância global:**
  - W de Kendall = 0,92; ρ entre pares de 0,84 a 0,98.
  - **`ca`, `thal` e `cp` formam o top-3 em 5 dos 6 modelos** e respondem por 45–63% da importância.
  - As famílias se agrupam: LR × SVM com ρ = 0,98 (a SVM com γ pequeno é quase linear); XGBoost × LightGBM com ρ = 0,98.
- **Achado — a importância depende da codificação (RF):**
  - Na RF, `ca` cai para 4º (10% da importância, contra ~20%) e `slope` sobe.
  - Hipótese plausível: com `mtry` = 1, cada divisão sorteia **uma** das 22 colunas do one-hot. Variáveis com mais dummies (`cp` 4, `thal`/`slope`/`restecg` 3) são sorteadas mais vezes que as de uma coluna (`ca`, `oldpeak`, `thalach`), que de fato perdem peso.
  - Mensagem: a importância de um modelo reflete escolhas de codificação e de hiperparâmetros, não só os dados.
- **Concordância local (por paciente, contra a LR):**
  - SVM quase idêntica: Jaccard do top-3 de 0,91; mesmo top-1 em 91% dos pacientes.
  - Boostings: Jaccard de 0,70–0,74; top-3 idêntico em 43–49% dos pacientes; mesmo top-1 em 63–73%.
  - RF: Jaccard de 0,49; mesmo top-1 em 38%.
  - O ρ mediano entre os vetores de contribuição fica em 0,90–0,92 em todos: o padrão é parecido, mas a **ordem** das 2–3 principais varia.
- **Direção:** em `ca`, `thal`, `cp`, `exang` e `slope`, o sinal concorda com a LR em 93–100% dos pacientes, em todos os modelos. As menores concordâncias são `oldpeak` (90%) e FC máxima (85%) no XGBoost (degraus das árvores perto da média).
- **Mensagem para o artigo/Discussão:**
  - Modelos igualmente precisos concordam sobre **quais** variáveis importam e **em que direção** (robusto), mas discordam sobre **quanto** e sobre a **ordem fina**, sobretudo paciente a paciente.
  - Uma explicação é fiel ao modelo que a produz, não "a verdade sobre o paciente". Ligação com o efeito Rashomon (Breiman 2001b, externo).
  - **Decisão de interface (D3.8):** mostrar as 3 maiores contribuições com valor e sinal, sem eleger um único "fator principal".
- **Detalhe técnico (reprodutibilidade):**
  - O TreeSHAP *interventional* do `shap` 0.54 não fecha a soma na RF do scikit-learn 1.9: o erro cresce quando há menos árvores (6 × 10⁻³ com 10 árvores), o que aponta para uma incompatibilidade no formato dos valores das folhas.
  - O método de permutação fecha a soma exatamente e reproduz o SHAP exato na LR (diferença de 10⁻¹⁵; teste automático).

### 2.19 Explicações locais: estudos de caso (Etapa 3.3)
Notebook `05c_tab_xai_casos.ipynb`; resumo em `reports/metrics/05c_casos_resumo.json`; tabela `reports/tables/05c_casos.csv`; figuras `05c_casos_waterfall.png` e `05c_completo_vs_reduzido.png`.
- **Desenho (texto para Métodos):** "Os estudos de caso foram selecionados por regras definidas a priori sobre as predições aninhadas (repetição 1). Cada caso foi explicado com o modelo do fold em que o paciente era de teste, incluindo a recalibração e os limiares daquele fold, de modo que a probabilidade explicada coincide com a usada nas métricas."
- **Os cinco casos** (probabilidade recalibrada; contribuições em log-odds):
  - **VP:** homem, 61 anos, dor assintomática, 93%. Evidência convergente: cintilografia reversível +0,69, dor +0,57, sexo +0,42, angina +0,36, ST +0,33.
  - **VN:** mulher, 65 anos, com PA 160 e colesterol 360, 5%. Os fatores de risco (+0,36, +0,29) são superados por sexo (−0,83), dor não anginosa (−0,77), 0 vaso (−0,71) e cintilografia normal (−0,56). O viés de espectro aparece num paciente.
  - **FN mais grave:** homem, 47 anos, 3%, doença de **1 vaso**. Todos os exames normais; só o sexo masculino aumenta o risco. **O erro vem do limite de informação, não de um defeito do modelo.**
  - **FP mais grave:** homem, 62 anos, 97%, angiografia negativa. Dominado por **3 vasos na fluoroscopia** (+2,55) e defeito reversível. Hipótese: a fluoroscopia mede **cálcio** (Detrano p. 305) e o desfecho exige estenose > 50%; o "erro" pode estar na fronteira do padrão de referência.
  - **Indeterminado:** homem, 57 anos, 29%, com doença. Evidência conflitante (cintilografia +0,79 × 0 vaso −0,70); a faixa indeterminada devolve a decisão ao clínico em vez de dizer "baixo risco".
- **Achado — o perfil dos falsos-negativos é sistemático:**
  - Os 8 doentes em "baixo risco" (5,8% dos doentes) têm **100%** doença de **1 vaso** (contra 40% de todos os doentes) e **100%** cintilografia normal (contra 27%).
  - Também têm 88% sem vasos na fluoroscopia, 12% de angina no esforço (contra 55%) e **50% de mulheres** (contra 18%).
  - **Mensagem:** o modelo perde a doença leve com exames funcionais normais, a que as 13 variáveis não veem. Liga-se ao platô das curvas de aprendizado e a T16. Discutir com literatura cardiológica sobre doença uniarterial e apresentação atípica em mulheres.
- **Completo × reduzido (mesmo paciente VP, artefatos finais):** 94% contra 90%, ambos alto risco. Sem `thal`/`ca`, sobem dor assintomática (+0,80), sexo (+0,60) e ST (+0,44). A conclusão é robusta quando a evidência converge. Quando a cintilografia é a evidência decisiva (caso IND), o reduzido perde informação.
- **Decisões de interface:**
  - D3.10: o texto do baixo risco diz que **não exclui doença leve de 1 vaso**.
  - D3.12: com o modelo reduzido, avisar a troca e sugerir os exames quando a explicação depender deles.
  - D3.11: os rótulos clínicos em português ficam em `src/` para a Fase 7.

### 2.20 LIME: estabilidade, kernel, fidelidade e concordância com o SHAP (Etapa 3.4)
Notebook `06_tab_xai_lime_concordancia.ipynb`; módulo `src/tcc_diag/tabular/lime_explain.py`; resumo em `reports/metrics/06_lime_resumo.json`; tabelas `06_lime_estabilidade.csv`, `06_lime_kernel_fidelidade.csv`, `06_lime_shap_concordancia.csv`; figuras `06_lime_exemplo.png`, `06_lime_estabilidade.png`, `06_lime_shap_concordancia.png`.
- **Desenho (texto para Métodos):** "O LIME (Ribeiro et al. 2016; biblioteca `lime` 0.2.0.1, configuração padrão: discretização em quartis, kernel exponencial de largura 0,75·√p, regressão Ridge, N = 5000) foi aplicado ao modelo final, explicando a probabilidade recalibrada dos 303 pacientes. Variaram-se a largura (c ∈ {0,25; 0,5; 0,75; 1; 2}·√p) e o número de amostras (N ∈ {1000; 5000; 20000}), com 10 sementes por configuração e paciente. Mediram-se a estabilidade entre sementes (Jaccard do top-5), o tamanho efetivo da amostra do kernel (Kish), a fidelidade local (R² ponderado e erro da predição local) e a concordância com o SHAP exato (τ-b de Kendall, Jaccard do top-3, sinal)."
- **Verdade plantada (teste automático):** num modelo que só usa `thal`, o LIME atribui todo o peso a `thal` (demais < 0,02; R² > 0,99). A implementação está correta; as diferenças abaixo são do método.
- **Estabilidade (meta atingida):**
  - Na configuração padrão, o Jaccard do top-5 entre seeds é 0,94 (mediana 1,0); 99,7% dos pacientes ficam ≥ 0,7.
  - A mesma variável principal aparece em 96% dos pares; nenhuma troca de sinal no top-3.
  - Com N: 0,86 (1000) → 0,94 (5000) → 0,96 (20000). É a variância de Monte Carlo, que cai com N.
- **Achado — o LIME padrão é praticamente global neste problema:**
  - Tamanho efetivo da amostra (Kish) com a largura padrão: **98,8% de N**. Por largura: c = 0,25 → 28%; 0,5 → 94%; 1 → 99,6%; 2 → 100%.
  - Causa: na representação binária (13 variáveis discretizadas), as distâncias ao paciente se concentram numa faixa estreita (90% entre 2,2 e 3,2 no paciente 270), da mesma ordem da largura padrão (2,7).
  - Consequência: mudar a largura de 0,5 para 2 **não muda** a explicação (Jaccard ≥ 0,996, nenhuma inversão de sinal). A inversão de Molnar (lime.qmd l. 389) é um exemplo contínuo de 1 dimensão; com discretização, a largura não tem espaço para agir.
  - Isso explica por que o LIME é tão estável aqui, ao contrário do que Molnar adverte (l. 626–629): **estável não quer dizer local nem fiel**.
- **Fidelidade moderada:**
  - R² local mediano 0,65 (IIQ 0,56–0,73).
  - A predição local erra a probabilidade do paciente em 6 pp (mediana) e 18 pp (p90).
  - O kernel estreito (c = 0,25) melhora a fidelidade (4,7 pp; p90 11 pp) e perde estabilidade (0,92): é o compromisso viés–variância da vizinhança.
- **Concordância LIME × SHAP:**
  - **Robusto:** direção (sinal igual em 100% dos casos com |φ| > 0,1 e no top-3 de todos os pacientes) e importância global (ρ = 0,94; mesmos dois primeiros, `ca` e `thal`; mesmo conjunto de cinco).
  - **Frágil:** a ordem por paciente. τ = 0,75; Jaccard do top-3 0,66; **mesma variável principal em só 42%**.
  - O LIME aponta `ca` como principal em **79%** dos pacientes, contra 31% no SHAP (onde sexo e `thal` têm 26% cada).
  - Nenhuma largura ou média de repetições melhora a concordância: os métodos respondem a perguntas diferentes.
  - Causas: (1, medida) o LIME padrão é um efeito quase global; (2, hipótese) o contraste é "categoria do paciente × qualquer outra", em probabilidade, enquanto o SHAP compara com a média, em log-odds. Em `ca` (0–3, efeito grande nos níveis altos), o contraste é grande para quase todos.
- **Mensagem para Discussão:**
  - Duas explicações *post hoc* populares, aplicadas ao mesmo modelo **linear**, concordam no "o quê" e no "para que lado", mas não em "qual o fator principal deste paciente".
  - Num modelo linear, o SHAP é exato; logo, a discordância é do LIME, e vem da escolha da vizinhança, apontada como problema em aberto (Molnar l. 614–617).
  - Recomendação prática: relatar o tamanho efetivo e a fidelidade de qualquer explicação LIME. A fazer na redação: verificar, na auditoria da §4, quais trabalhos exibem LIME sem medir estabilidade ou fidelidade.
- **Decisões:**
  - D3.13: LIME avaliado no artefato final, 7 configurações × 10 seeds × 303 pacientes, configuração documentada.
  - D3.14: **o LIME não aparece na tela do paciente**; o SHAP é a única explicação local (desvio do plano).
  - D3.15: o LIME fica como validação cruzada (artigo e página "Sobre os Modelos").
  - D3.16: todo LIME relatado traz versão, discretização, largura, N, seeds e fidelidade; N ≥ 5000.

### 2.21 Interpretação clínica: direções, ALE e limites da leitura causal (Etapa 3.5)
Notebook `06b_tab_interpretacao_clinica.ipynb`; módulo `src/tcc_diag/tabular/effects.py` (ALE/PDP, testado contra modelo aditivo conhecido); resumo em `reports/metrics/06b_interpretacao_resumo.json`; tabelas `06b_efeitos_por_categoria.csv`, `06b_efeitos_continuos.csv`, `06b_calibracao_por_categoria.csv`; figuras `06b_efeitos_categorias.png`, `06b_ale_continuas.png`, `06b_idade_ajuste.png`.
- **Desenho (texto para Métodos):** "A plausibilidade clínica foi avaliada comparando a direção do efeito de cada variável na LR final e numa CatBoost de referência: contribuição SHAP média por categoria nas variáveis categóricas e efeitos locais acumulados (ALE; Apley & Zhu 2020) nas contínuas, com a PDP como comparação. O efeito resumido é a variação do ALE entre os percentis 5 e 95. A calibração por categoria foi verificada nas predições aninhadas, com IC de Wilson."
- **Concordante com o esperado nos dois modelos:** sexo masculino, angina no esforço, ST plano, defeito reversível, número de vasos, HVE, FC máxima (↓), depressão do ST, PA e colesterol (↑).
- **Achado 1 — paradoxo da dor torácica (seleção por encaminhamento):**
  - "Assintomática" tem a maior prevalência (73%) e a maior contribuição; angina típica (30%) reduz o risco.
  - É o inverso da probabilidade pré-teste de Diamond & Forrester (1979; externo, citado por Detrano p. 304).
  - Num paciente sem dor que foi encaminhado, o encaminhamento veio de outros achados. É viés de encaminhamento (Detrano p. 309; T15), não biologia.
- **Achado 2 — a idade inverte de sinal no modelo multivariável:**
  - Sozinha: +0,47 por dp. Com sexo e dor: +0,60. Com FC máxima: +0,18. Com vasos: +0,14. Com os dois: −0,18. Modelo final: −0,10 (IC −0,33 a 0,16; mesmo sinal em 80% do bootstrap). A CatBoost dá +0,10.
  - FC máxima (ρ −0,39) e cálcio coronário (ρ +0,38) carregam a informação da idade: são marcadores no caminho idade → doença.
  - Exemplo direto de Carriero et al. (2025, p. 3): modelo com bom desempenho e associação com sinal oposto ao causal. **Forte para a Discussão** (figura `06b_idade_ajuste.png`).
  - Na interface, a idade nunca aparece no top-3 (0% dos pacientes); a nota vai para a vista detalhada e o model card (D3.18).
- **Achado 3 — códigos não são escalas:** em `cp`, a prevalência por código é 2 (18%) < 3 (21%) < 1 (30%) < 4 (73%). A leitura "valores maiores aumentam o risco" (Ahmadian p. 12) vale para `ca` e, por coincidência, para `thal`, mas não para `cp`.
- **Achado 4 — a forma do efeito depende do modelo (Rashomon):**
  - Efeito P5 → P95, LR × CatBoost: FC máxima −1,34 × −0,25; PA +0,89 × +0,10; colesterol +0,50 × +0,10; depressão do ST +0,84 × +0,75 (a única com magnitude igual).
  - Os dois modelos discriminam igualmente; os dados não decidem a magnitude de PA e colesterol.
  - ALE ≈ PDP na CatBoost (diferença máx. 0,017): as correlações moderadas (|ρ| ≤ 0,43) não distorcem a PDP aqui (Molnar `ale.qmd` l. 660–662).
- **Achado 5 — `ca` linear na LR:**
  - A prevalência satura (26% → 68% → 82% → 85%); a CatBoost acompanha; a LR segue subindo. Com 3 vasos, a contribuição da LR é 3× a da CatBoost, o que explica o +2,55 do falso-positivo da 3.3.
  - A probabilidade aninhada fica dentro do IC de Wilson nas 11 categorias de `ca`, `cp` e `thal` (3 vasos: 92% previsto × 85% observado, IC 64–95%).
  - A suposição linear distorce mais a **explicação** que a **probabilidade**. Mantida (D3.20; T21).
- **Sem associação:** glicemia > 120 (49% × 45%). Ausência de associação numa amostra encaminhada não é ausência de causa.
- **Comparação com Ahmadian et al. 2025:**
  - top-3 confirmado (p. 12–13);
  - a "consistência completa" entre SHAP, Pearson e ANOVA (p. 13) é esperada, porque as três medem associação, e não valida o significado clínico (a idade é o contraexemplo);
  - o trabalho futuro sugerido na p. 17 (comparar técnicas e validar com conhecimento clínico) é o que as etapas 3.2, 3.4 e 3.5 fazem.
- **Texto para a Discussão (ressalvas de não causalidade):** o notebook, §6, traz quatro parágrafos prontos.
  1. Descrição, não explicação (Carriero p. 2–3), com três exemplos dos nossos dados.
  2. O desfecho é diagnóstico: estenose já presente. Reduzir PA não muda a anatomia, por isso não há simulação "e se".
  3. As associações são condicionais à população encaminhada (Detrano p. 309).
  4. As explicações serviram para auditar o modelo (Cinà et al. 2022, p. 7 e 11).
- **Decisões:**
  - D3.17: sem simulação "e se"; contribuições rotuladas como descrição do modelo.
  - D3.18: nota sobre a idade no model card e na vista detalhada.
  - D3.19: categóricas sempre por categoria, nunca por código.
  - D3.20: `ca` mantida numérica; limitação registrada.
- **Referências externas a confirmar na redação:**
  - Diamond & Forrester 1979 (NEJM 300:1350; ref. 2 de Detrano).
  - Apley & Zhu 2020 (ALE).
  - Uma diretriz para as direções clínicas esperadas do teste ergométrico e da cintilografia (ACC/AHA ou ESC).
- **Correção de paginação (Detrano et al. 1989, Am J Cardiol 64:304–310):** conferida com o PDF nesta etapa.
  - Descrição dos exames e da fluoroscopia para cálcio: p. 305 (antes citada como 304).
  - Tabela I: p. 306 (antes 305).
  - Resultados nos centros externos: p. 307 (antes 306).
  - Figuras 1–2: p. 308.
  - Limitações (viés de encaminhamento): p. 309, já correta.
  - Os 22 trechos foram corrigidos em notas, plano, notebooks, resumos e código.

### 2.22 Dados de imagem: atalhos, divisões, pré-processamento e DataLoader (Fase 4)
Notebooks `07_img_inspecao_datasets`, `07b_img_divisoes`, `08_img_preprocessamento_contraste`, `08b_img_dataloader`; módulos `src/tcc_diag/vision/{io,splits,preprocess,data}.py`; scripts `build_xray_splits.py` e `build_xray_cache.py`; resumos `reports/metrics/07*_resumo.json`, `08*_resumo.json`, `xray_splits_resumo.json`, `xray_cache_resumo.json`.

#### 4.1 Inspeção: os atalhos do Kermany (achado principal da fase)
- **A compressão JPEG difere entre as classes no treino, mas não no teste:**

  | parte | classe | quantização média (luminância) | bits por pixel | EXIF / ICC |
  |---|---|---|---|---|
  | treino | normal (1.341) | **5,2** (qualidade ~95) | 2,03 | 100% / 100% |
  | treino | pneumonia (3.875) | 29,0 (qualidade ~75) | 0,64 | 3% / 0% |
  | teste | normal (234) | **29,0** | 0,66 | 0% / 0% |
  | teste | pneumonia (390) | 29,0 | 0,63 | 10% / 0% |

  - No treino, "alta qualidade" ⇔ normal. Uma CNN pode aprender esse atalho, que no teste empurra as normais para pneumonia, gerando falsos-positivos.
  - **Hipótese** para a especificidade baixa no teste do Kermany relatada na literatura (Sebastian 2025, Tab. 6: 65,4%).
  - Não encontrado na literatura da pasta; **verificar na redação** se já foi descrito.
- **O tamanho também é atalho, e existe nas duas partes:** pneumonias com ~0,8–0,9 MP, normais com ~2,2 MP. A largura sozinha dá AUC 0,88 no treino e **0,95 no teste**; isso infla o desempenho interno e não transfere para o RSNA (1024×1024).
- **Sonda só de metadados** (tamanho, proporção, compressão, intensidade global; sem anatomia):
  - AUC **1,000** em CV agrupada no treino;
  - no teste: 0,76 (regressão logística) e **0,38** (*gradient boosting*), isto é, **pior que o acaso**: a regra aprendida no treino se inverte.
  - **Figura forte para a Discussão** (`07_kermany_compressao.png` + tabela `07_sonda_metadados.csv`): perfeição na validação interna e falha no teste pelo mesmo motivo.
- **Atalhos visuais:**
  - as 283 RGB são cinza com 3 canais iguais (conversão exata; o atalho de cor é eliminado: D4.1);
  - letras de lateralidade em todas as classes; fios e eletrodos mais comuns nas pneumonias;
  - "AP PORTABLE" escrito em AP do RSNA;
  - uma "criança" do Kermany parece um tórax adulto (cautela).
- **RSNA:**
  - na tarefa principal (opacidade × normal), 74% das AP e 16% das PA são positivas; a incidência sozinha dá AUC **0,795** (0,706 no alvo oficial);
  - o contraste revela a incidência (PA com mais contraste; AUC 0,76);
  - a intensidade não separa as classes dentro de cada incidência;
  - caixas com área mediana de 6,2%; 53,5% no lado esquerdo da imagem (pulmão **direito** do paciente).
- **Domínio:** Kermany = crianças de 1–5 anos, JPEG de tamanho variável (proporção mediana 1,42); RSNA = adultos (idade mediana 49), DICOM 1024², 8 bits.

#### 4.2 Divisões
- **Kermany:**
  - teste oficial intocado (234 N / 390 P);
  - desenvolvimento (treino + 16 "val" do Kaggle) redividido por `StratifiedGroupKFold(7)`, com a parte 0 como validação: treino 4.485 (1.156 N / 3.329 P), validação 747 (193 / 554);
  - grupos = união de paciente, SHA-256 e pHash idêntico; 3.287 grupos (o maior é P23, com 30 imagens);
  - 0 pacientes em comum treino × validação; subtipos com proporções idênticas;
  - teste deduplicado: 618 imagens (análise de sensibilidade).
- **Vazamento medido:** na divisão por imagem (literatura), **56% do teste tem o paciente no treino** (71% das pneumonias, 17% das normais). O vazamento infla sobretudo a sensibilidade. A divisão foi gerada agora para a replicação da etapa 5.7.
- **A validação herda o atalho de compressão** (quantização: AUC 1,000 na validação × 0,55 no teste). A seleção por validação não o detecta (D4.10).
- **RSNA:**
  - 60/10/30 por classe × incidência (ft_train 16.008, ft_val 2.669, teste 8.007; tarefa principal no teste: 1.803 opacidades e 2.656 normais);
  - **subconjunto de ajuste fino equilibrado por incidência:** AP 981 + 981, PA 810 + 810; validação 164 + 164 e 135 + 135. A AUC da incidência cai de 0,795 para **0,500**: desconfundimento por desenho.

#### 4.3 Pré-processamento
- **Cache:** original → cinza → 256×256 por **interpolação de área** → PNG sem perdas (32.540 imagens, 1,2 GB, ~6 min). Regenerado bit a bit a partir dos originais (hash agregado no resumo).
- **Atalho residual** (sondas de textura fina):

  | sonda | original | cache 256 px | modos de contraste |
  |---|---|---|---|
  | normais: desenvolvimento × teste | 0,985 | **0,667** | 0,65–0,68 |
  | desenvolvimento × teste, sem rótulos | 0,710 | 0,603 | 0,58–0,61 |
  | classe dentro do desenvolvimento | 0,992 | 0,932 | 0,92–0,93 |

  - A redução por área apaga quase todo o ruído de quantização.
  - A **recompressão JPEG** (qualidade 75 para todas) não reduz mais (0,60 → 0,595) e não foi adotada.
  - O contraste (HE/CLAHE) não reintroduz a assinatura.
  - O sinal de textura que sobra persiste dentro de faixas de tamanho original e pode ser genuíno (a consolidação apaga a trama). As sondas são um limite inferior; a verificação definitiva fica para a Fase 5 (D4.14).
- **Modos de contraste:**
  - HE dá o maior contraste global (desvio 57 → 76), mas dobra a saturação (5,6% → 9,9%);
  - o CLAHE aumenta a textura fina de forma monótona com o *clip* (2,2 → 3,3 / 4,2 / 4,9) e realça também marcadores e texto;
  - Kermany × RSNA continuam quase perfeitamente distinguíveis (AUC 0,98–0,99); só pelo histograma, a HE aproxima mais (0,87 × 0,94 sem realce). É hipótese para a 5.6, e não critério de escolha.
- **Engenharia:** `cv2.imwrite`/`cv2.imread` falham em silêncio no Windows com caminhos não-ASCII ("MECATRÔNICA"). Solução: `imencode`/`imdecode` com bytes do Python, com teste automático em pasta acentuada. Vale uma nota de reprodutibilidade.

#### 4.4 DataLoader
- **Entrada:** 224×224 sem recorte (anti-serrilhado a partir de 256), cinza em 3 canais, normalização ImageNet. Média normalizada ≈ −0,10 e desvio ≈ 1,11, compatíveis com os pesos pré-treinados.
- **Augmentation (treino):** rotação ±10°, translação ≤ 5%, escala 0,9–1,1, brilho e contraste ±10%; **sem espelhamento** (lateralidade; Shorten p. 7). Teste automático: a assimetria esquerda/direita nunca se inverte em 40 sorteios.
- **Pesos de classe:** normal 1,940, pneumonia 0,674 (razão 2,88:1 no treino); com eles, cada classe responde por 50% da perda.
- **Velocidade (Windows):** 0 workers ~260–280 img/s (gargalo: abaixo das 322 img/s da GPU); 4 workers ~800–950 sem realce e ~700 com CLAHE. Escolha: 4 workers.
- **Reprodutibilidade:** lote idêntico com a mesma semente, também com processos paralelos.

#### Decisões da Fase 4
- D4.1–D4.4 (inspeção): cinza; atalhos tratados no pré-processamento; tarefa principal do RSNA e estratificação por incidência; auditoria pelo Grad-CAM.
- D4.5–D4.10 (divisões): divisão por paciente; teste deduplicado; divisão com vazamento só na 5.7; RSNA 60/10/30; ajuste fino equilibrado; validação contaminada pelo atalho.
- D4.11–D4.14 (pré-processamento): cache por área; sem recompressão; 5 modos na ablação, com escolha pela validação; diagnósticos de atalho na Fase 5.
- D4.15–D4.18 (DataLoader): augmentation; entrada; pesos; 4 workers.

**Texto para Métodos (rascunho):** "As radiografias foram convertidas para tons de cinza, redimensionadas para 256×256 pixels por interpolação de área e armazenadas sem perdas; o realce de contraste (equalização global ou CLAHE com 8×8 regiões e *clip limit* de 1 a 3) foi aplicado na leitura. O conjunto de desenvolvimento do Kermany foi dividido por paciente (validação de 14%), mantendo intocado o teste oficial. O RSNA foi dividido em 60/10/30% estratificado por classe e incidência, e o ajuste fino usou um subconjunto em que cada incidência tem o mesmo número de imagens com e sem opacidade."

### 2.23 Loop de treino e testes de sanidade (Etapa 5.1)
Notebook `09_img_treino_loop`; módulos `src/tcc_diag/vision/{models,train}.py`; testes `tests/test_vision_train.py` (15); resumo `reports/metrics/09_treino_loop_resumo.json`; tabelas `09_overfit_lote.csv`, `09_tempo_epoca.csv`; figura `09_overfit_lote.png`.

- **Protocolo de treino** (texto para Métodos; todas as fontes estão em `explore/`, salvo indicação):

  | item | valor | fonte |
  |---|---|---|
  | cabeça | Dropout 0,3 → Linear(d, 2), pesos e viés **zerados** | Ennab 2025, p. 5; Kolesnikov 2020 (BiT, externa) |
  | estágio 1 | 3 épocas, backbone congelado (BatchNorm em modo de avaliação), taxa 1e-3 | Kermany 2018, p. 13; Ennab 2025, p. 4 |
  | estágio 2 | rede inteira; AdamW, backbone 1e-4 e cabeça 1e-3; aquecimento de 1 época + cosseno até 0 no teto | Kundu 2021, Tab. 2 (p. 12) e p. 15; Sebastian 2025, p. 14 |
  | regularização | *weight decay* 1e-4 (não em vieses/BN), dropout 0,3, augmentation (4.4), early stopping | He 2016, p. 4; Huang 2017, p. 5 |
  | parada | AUC de validação (empate → perda de validação), paciência 7, teto 30; só no estágio 2; pesos da melhor época | Goodfellow 2016, §7.8, Alg. 7.1; Ennab 2025, p. 4 |
  | lote, perda, precisão | 32; entropia cruzada com pesos de classe 1,94/0,67; AMP fp16 + `GradScaler`; cuDNN determinístico | Sebastian 2025, p. 14; etapas 0.6 e 4.4 |

  - As páginas exatas do livro de Goodfellow, Bengio & Courville (2016) não foram conferidas: a pasta tem só os links. **Citar por seção** (§7.8 early stopping, Alg. 7.1; §11.5 "fit a tiny dataset") ou conferir na redação.
- **Testes de sanidade (todos aprovados):**
  1. **Perda inicial = ln 2** (0,6931) nas três redes, com p = 0,5 para toda imagem.
  2. **Decorar um lote de 32 imagens:** a rede inteira chega a perda < 0,1 em 7–10 passos e a ~1e-5 ao fim, com acurácia de 100% também em modo de avaliação. Com o backbone congelado, leva 27–43 passos até perda ~0,02.
  3. **Rótulos sorteados também são decorados** (9–15 passos). É a observação de Zhang et al. 2017 em miniatura: a capacidade excede o necessário, o risco é de **variância**, e acertar o treino não informa a generalização. Gancho para a seção de fundamentos (viés × variância).
  4. **Execução curta do protocolo** (4 épocas): estágios e taxas corretos; checkpoint recarregado reproduz os logits salvos (2,5e-7); 3 passos pulados pelo `GradScaler`, só no descongelamento.
  5. **Reprodutibilidade bit a bit na GPU:** mesma semente → perdas e todos os pesos idênticos (Δ = 0,0), mesmo com AMP e 4 processos de leitura. Outra semente → pesos diferem em até 0,027. **Vale uma frase de reprodutibilidade no artigo** (é uma garantia mais forte que a usual).
- **Achado de engenharia (nota curta ou suplementar):** a inicialização "pequena" N(0; 0,01²) da cabeça **não** é neutra.
  - A norma média das características que chegam à cabeça é ≈ 14 (ResNet-50), 18 (EfficientNet-B0) e 31 (DenseNet-121).
  - Com esses pesos, as probabilidades iniciais variaram de 0,31 a 0,56; na EfficientNet-B0, todas ficaram abaixo de 0,5.
  - Zerar a cabeça elimina a dependência da escala.
- **BatchNorm com backbone congelado:** congelar só os pesos (`requires_grad=False`) deixa a média e a variância acumuladas da BN mudarem com as radiografias. No estágio 1 e no *linear probe*, o backbone fica em modo de avaliação; há teste automático. Detalhe que costuma faltar nos métodos de trabalhos de transfer learning.
- **Primeiros números (execução curta de 4 épocas; não são resultados):**
  - EfficientNet-B0: AUC de validação 0,997, sensibilidade 0,96 e especificidade 0,995 no limiar provisório.
  - ResNet-50: 0,995; DenseNet-121: 0,997.
  - A validação herda o atalho de compressão (T24), então esses números **não** estimam o teste. A diferença validação × teste é diagnóstico obrigatório na 5.4 (D4.14).
- **Distância treino × validação** (subconjunto fixo de 1.000 imagens do treino, avaliado sem augmentation nem dropout a cada época): AUC 0,999 × 0,997 após 4 épocas. Fica registrada em todas as execuções (`trainsub_*` no histórico).
- **Custo real:**
  - em regime, 96–97% da velocidade do benchmark sintético (EfficientNet-B0 311, ResNet-50 190, DenseNet-121 172 img/s);
  - estágio de cabeça 3–4× mais rápido;
  - partida de 43–54 s por execução (criação de processos no Windows);
  - **limite superior da 5.2 + 5.3: 4,7 h de GPU** (29 execuções, 30 épocas sempre).

**Texto para Métodos (rascunho):** "As redes foram inicializadas com os pesos do ImageNet, com a camada de classificação substituída por *dropout* (0,3) e uma camada linear inicializada com zeros. O treino teve dois estágios: três épocas apenas da cabeça, com o extrator congelado (inclusive as estatísticas da normalização em lote), e depois a rede inteira, com AdamW (taxa de 10⁻⁴ no extrator e 10⁻³ na cabeça, *weight decay* de 10⁻⁴), aquecimento linear de uma época e decaimento em cosseno, lote de 32, precisão mista e entropia cruzada ponderada pelo inverso da frequência das classes. O treino foi interrompido quando a AUC de validação não melhorou por sete épocas (máximo de 30), mantendo-se os pesos da melhor época. O conjunto de teste não foi usado em nenhuma decisão de treino."

### 2.24 Ablação: contraste × estratégia de ajuste (Etapa 5.2)
- **Onde está:**
  - notebook `09b_img_ablacao`;
  - código: `src/tcc_diag/vision/ablation.py`, `scripts/run_xray_ablation.py`;
  - testes: `tests/test_vision_ablation.py` (8);
  - resumo: `reports/metrics/09b_ablacao_resumo.json`;
  - tabelas: `09b_ablacao_execucoes.csv`, `09b_ablacao_historicos.csv`, `09b_ablacao_escolha.csv`;
  - figuras: `09b_ablacao_validacao.png`, `09b_curvas_treino_val.png`, `09b_rsna_descritivo.png`.

- **Desenho:**
  - EfficientNet-B0; 5 modos de contraste (sem realce, HE, CLAHE com *clip* 1, 2 e 3) × 2 estratégias (*linear probe* × rede inteira em dois estágios) × 2 sementes = 20 treinos completos;
  - custo: 2,14 h de GPU.
- **Regra de escolha, fixada antes dos resultados (texto para Métodos):**
  - pontuação = média, nas 2 sementes, da AUC de validação do melhor checkpoint;
  - equivalentes = configurações a menos de 1 EP da melhor, com o EP da melhor estimado por *bootstrap* estratificado da validação (2.000 reamostragens): regra de 1 EP, Kuhn & Johnson 2013, p. 75;
  - entre as equivalentes, vence a mais simples: *linear probe* < rede inteira; sem realce < HE < CLAHE 1 < 2 < 3.
  - **Nota metodológica (vale uma frase):** a primeira versão usava o IC 95% pareado da diferença. No teste a seco com dados sintéticos, ela se mostrou **não monotônica**: uma configuração pior saiu "equivalente" e uma melhor, "diferente". Foi trocada pela regra de 1 EP antes de qualquer resultado real.
- **Resultados (validação do Kermany; AUC média de 2 sementes):**

  | | sem realce | HE | CLAHE 1 | CLAHE 2 | CLAHE 3 |
  |---|---|---|---|---|---|
  | linear probe | 0,9930 | 0,9911 | 0,9930 | 0,9913 | 0,9918 |
  | rede inteira | **0,9991** | 0,9985 | 0,9990 | 0,9986 | 0,9990 |

  - **Escolhida: rede inteira, sem realce.** É a melhor e a mais simples das três equivalentes (limiar 0,9986).
  - Rede inteira × linear probe: ΔAUC 0,006 (IC pareado 0,003–0,010), cerca de 30× o ruído entre sementes. A perda de validação cai pela metade (0,046 × 0,110).
  - **Contraste:** amplitude de 0,0006 na rede inteira, só 2,4× a diferença entre sementes. Sem ganho mensurável.
- **Literatura:**
  - Confirma Kundu 2021 (p. 15): todas as camadas treináveis dão o melhor resultado.
  - Contraria a estratégia de Kermany 2018 (p. 13), com camadas congeladas.
  - **Não reproduz o ganho de CLAHE** de Buriboev 2025.
  - **Ressalva obrigatória (T26):** a validação está no teto (AUC ≈ 0,999) e herda o atalho de compressão, então o poder para detectar diferenças de contraste é baixo. Escrever "sem ganho mensurável", e não "inútil".
- **Viés × variância (ótimo exemplo para a seção de fundamentos; figura `09b_curvas_treino_val.png`):**
  - **linear probe = viés alto:** perda de treino ~0,09 e distância treino × validação pequena (0,02);
  - **rede inteira = variância alta:** perda de treino ~10⁻³–10⁻⁴, AUC de treino 1,0000 e distância de 0,05;
  - mesmo assim, a perda de validação da rede inteira é metade da do linear probe. O modelo flexível vence **porque** é regularizado (early stopping, cosseno, *weight decay*, augmentation).
- **RSNA (descritivo, fora da escolha; validação equilibrada por incidência, 598 imagens):**
  - rede inteira 0,749–0,759 × linear probe 0,581–0,656;
  - dentro da rede inteira, os contrastes ficam a ±0,005 entre si, dentro do ruído entre sementes;
  - **a HE é a pior** nas duas estratégias, o que refuta a hipótese da etapa 4.3.
- **Achado central para a Discussão: dependência da incidência (T25).**
  - Na configuração escolhida, uma **AP normal** recebe margem mediana **maior** (5–8) que uma **PA com opacidade** (0,2–1,3).
  - A incidência sozinha ordena as margens com AUC de 0,89–0,92.
  - AUC dentro de cada incidência: 0,87 (AP) e 0,86 (PA); nas duas juntas: 0,76.
  - Especificidade no limiar 0,5: 0,48–0,57 (linear probe: 0,22–0,30).
  - Hipótese: o modelo, treinado só em crianças, associou à pneumonia características do exame AP no leito em adultos (coração ampliado, decúbito, "AP PORTABLE", fios). Verificar no Grad-CAM (5.5) e no RSNA (5.6). É uma demonstração concreta de **aprendizado por atalho** (Geirhos et al. 2020, referência externa) e um argumento para validação externa equilibrada por desenho.
- **Engenharia:**
  - na rede inteira, 24–47% das imagens de validação têm |margem| > 17, com máximo de 53;
  - com a sigmoide em float32, elas empatariam em p = 1, distorcendo a AUC e o early stopping;
  - a AUC passou a ser calculada sobre a margem, e a probabilidade, em float64.
  - Nota curta de reprodutibilidade: AUC a partir de probabilidades saturadas é um erro silencioso.
- **Otimismo da seleção** (Cawley & Talbot 2010): a AUC do melhor checkpoint é um máximo ao longo das épocas, e a da vencedora, um máximo entre 10 configurações. Nenhuma das duas é relatada como desempenho; o teste fica para a 5.4.

**Texto para Métodos (rascunho):** "O pré-processamento e a estratégia de ajuste foram escolhidos numa ablação com a EfficientNet-B0: cinco modos de realce de contraste (nenhum, equalização global e CLAHE com *clip limit* 1, 2 e 3) × duas estratégias (apenas a camada de classificação, com o extrator congelado, ou a rede inteira) × duas sementes. A escolha usou exclusivamente a AUC de validação, com a regra de um erro-padrão (erro-padrão por *bootstrap* estratificado, 2.000 reamostragens) e a preferência, entre as configurações equivalentes, pela mais simples, numa ordem definida antes da execução. O conjunto de teste não foi consultado."

### 2.25 Experimento principal: 3 arquiteturas × 3 sementes (Etapa 5.3)
- **Artefatos:**
  - notebook `10_img_transfer_learning_principal`;
  - código: `src/tcc_diag/vision/experiment.py`, `scripts/run_xray_main.py`, `tests/test_vision_experiment.py`;
  - resumo: `reports/metrics/10_principal_resumo.json`;
  - tabelas: `10_principal_execucoes.csv`, `10_principal_historicos.csv`, `10_escolha_arquitetura.csv`, `10_rsna_descritivo.csv`;
  - figuras: `10_validacao_arquiteturas.png`, `10_curvas_treino_val.png`, `10_rsna_incidencia.png`.
- **Desenho:**
  - ResNet-50 (He 2016), DenseNet-121 (Huang 2017) e EfficientNet-B0 (Tan & Le 2019), sementes 42, 43 e 44, todas com o protocolo vencedor da 5.2 (rede inteira em dois estágios, sem realce).
  - Mesmos hiperparâmetros para as três (D5.21): comparação justa e sem ajuste por rede numa validação no teto.
  - As execuções da EfficientNet-B0 com sementes 42 e 43 foram **copiadas** da ablação: a configuração foi conferida campo a campo e o treino é reprodutível bit a bit. 7 treinos novos, 1,22 h de GPU.
- **Regra de escolha (fixada antes dos resultados):**
  - a mesma regra de 1 EP da 5.2, com a simplicidade dada pelo número de parâmetros: EfficientNet-B0 4,0 M < DenseNet-121 7,0 M < ResNet-50 23,5 M;
  - a função `ablation.one_se_rule` passou a ser genérica e reproduz exatamente a escolha da 5.2.
- **Resultados (validação do Kermany, 747 imagens; média de 3 sementes):**

  | rede | AUC | dp | perda | sens. (0,5) | esp. (0,5) | Brier | min/execução |
  |---|---|---|---|---|---|---|---|
  | EfficientNet-B0 | 0,9991 | 0,0002 | 0,047 | 0,981 | 0,988 | 0,0137 | 7,8 |
  | DenseNet-121 | 0,9991 | 0,0002 | 0,045 | 0,981 | 0,986 | 0,0137 | 9,9 |
  | ResNet-50 | 0,9984 | 0,0006 | 0,085 | 0,983 | 0,974 | 0,0154 | 11,9 |

  - Limiar de equivalência: 0,9987. Equivalentes: EfficientNet-B0 e DenseNet-121. ResNet-50: Δ 0,0007 (IC 0,0001–0,0017).
  - **Arquitetura de referência: EfficientNet-B0 (D5.17)**, estável à semente do bootstrap.
  - **Redação:** "a ResNet-50 não trouxe ganho e ficou ligeiramente abaixo"; não "é pior". Uma execução dela (0,9989) supera execuções das outras.
  - A melhor época varia muito entre sementes (6–17 na DenseNet-121; 15–25 na EfficientNet-B0): é o efeito do teto (T26).
- **Viés × variância (figura `10_curvas_treino_val.png`):**
  - as três decoram o treino (AUC ≈ 1,000; perda 0,003–0,011), então o **viés é baixo**;
  - o erro é de **variância**, e cresce com a capacidade (gap de perda: DenseNet-121 0,034; EfficientNet-B0 0,044; ResNet-50 0,082);
  - depois do mínimo, a perda de validação **sobe** com a AUC parada (EfficientNet-B0 0,046 → 0,058; ResNet-50 0,066 → 0,091). É o padrão de **excesso de confiança**: as predições continuam ordenadas, mas as probabilidades ficam extremas. Motiva o temperature scaling na 5.4 (Guo et al. 2017).
  - Literatura: mais parâmetros não ajudam com poucos dados (He et al. 2016, p. 8: a rede de 1202 camadas sobreajusta no CIFAR-10); DenseNet e EfficientNet são eficientes em parâmetros (Huang et al. 2017, p. 6–7; Tan & Le 2019, p. 6, Tab. 2).
- **Instabilidade entre sementes (achado para a Discussão e a interface; T28):**
  - dp da AUC entre sementes de 0,0002–0,0006; amplitude entre redes só 2× esse ruído;
  - **0,9% (EfficientNet-B0) a 1,7% (DenseNet-121, ResNet-50)** das imagens de validação trocam de classe entre duas sementes; 10, 19 e 19 imagens com algum desacordo; **34 imagens (4,6%)** com desacordo entre as 9 redes, quase todas de pneumonia;
  - em várias, uma das sementes tinha margem de 5 a 11 (p > 0,99). Ou seja, uma probabilidade extrema de um único modelo não garante concordância com um "irmão" treinado com a mesma receita;
  - a média das margens das 3 sementes dá AUC 0,9993 (EfficientNet-B0) e 0,9994 (DenseNet-121); fica descritiva para a 5.4;
  - literatura externa: *prediction churn* (Milani Fard et al. 2016); instabilidade de redes neurais à aleatoriedade do treino (Summers & Dinneen 2021). Conferir antes de citar.
- **RSNA descritivo (598 imagens equilibradas por incidência; não entra na escolha):**

  | rede | AUC conjunta | AUC só AP | AUC só PA | incidência → margem | esp. (0,5) |
  |---|---|---|---|---|---|
  | EfficientNet-B0 | 0,745 (0,724–0,769) | 0,855 | 0,842 | 0,90 | 0,50 |
  | DenseNet-121 | 0,783 (0,773–0,803) | 0,893 | 0,850 | 0,87 | 0,63 |
  | ResNet-50 | 0,785 (0,764–0,803) | 0,896 | 0,866 | 0,87 | 0,50 |

  - **A dependência da incidência (T25) aparece nas três redes**: vem do treino no Kermany, não da arquitetura.
  - **A ordem se inverte fora do domínio:** a arquitetura de referência é a pior no RSNA (T27). A escolha não muda (D5.19), porque a regra foi fixada antes, o `ft_val` é a validação da 5.6, e a 5.6 reavalia as três antes e depois do ajuste fino.
  - Mensagem para o artigo: uma validação interna no teto não separa a capacidade de generalizar (Zech et al. 2018; Geirhos et al. 2020). É um argumento a favor de relatar validação externa sempre.
- **Custo:** a EfficientNet-B0 é a mais rápida e leve (16 s por época, VRAM 1,5 GB), contra 30 s da DenseNet-121 e 27 s da ResNet-50. A DenseNet é lenta apesar de menor, pelo custo das concatenações. Menor latência na interface.

**Texto para Métodos (rascunho):** "As três arquiteturas (ResNet-50, DenseNet-121 e EfficientNet-B0, pesos ImageNet do torchvision) foram treinadas com o mesmo protocolo, escolhido na ablação, e três sementes cada. A arquitetura usada na ferramenta foi escolhida exclusivamente pela AUC média de validação, com a regra de um erro-padrão e a preferência, entre as equivalentes, pela de menor número de parâmetros, numa ordem definida antes da execução. As três arquiteturas foram avaliadas no conjunto de teste uma única vez, após essa escolha."

**Texto para Resultados (rascunho):** "Na validação, a EfficientNet-B0 e a DenseNet-121 empataram (AUC média 0,9991), e a ResNet-50 ficou ligeiramente abaixo (0,9984). Embora a AUC variasse pouco entre sementes (desvio-padrão ≤ 0,0006), 0,9–1,7% das predições individuais mudaram de classe entre sementes da mesma arquitetura."

### 2.26 Avaliação clínica única no teste oficial do Kermany (Etapa 5.4)
- **Artefatos:**
  - notebook `11_img_avaliacao_clinica`;
  - código: `src/tcc_diag/vision/evaluation.py`, `scripts/run_xray_test.py`, `tests/test_vision_evaluation.py` (17 testes);
  - arquivos congelados: `reports/metrics/11_pontos_operacao.json`, `11_teste_manifesto.json`;
  - resumo: `11_avaliacao_resumo.json`;
  - tabelas: `11_teste_predicoes.csv` (margens dos 9 modelos nas 624 imagens), `11_teste_modelos.csv`, `11_teste_ic.csv`, `11_comparacoes.csv`, `11_calibracao.csv`, `11_limiares.csv`, `11_diagnostico_area.csv`, `11_diagnostico_proporcao.csv`, `11_contrafactual_validacao.csv`, `11_contrafactual_resumo.csv`, `11_literatura.csv`;
  - figuras: `11_roc_pr_teste.png`, `11_confusao_calibracao.png`, `11_atalho_geometria.png`, `11_contrafactual_exemplo.png`.
- **Pré-registro (para Métodos):**
  - temperatura (Guo et al. 2017) e limiar de Youden ajustados **só na validação** para os 9 modelos e os 3 ensembles;
  - o protocolo inteiro (modelo principal, limiar principal, métricas, IC, comparações, diagnósticos) foi gravado com data e hora em `11_pontos_operacao.json`; o script **só então** leu o teste (18:29:18 → 18:33:41), e o manifesto guarda os hashes;
  - o notebook não gera predições do teste: confere horários e hashes e recalcula os pontos de operação.
- **Escolhas pré-registradas:**
  - modelo principal = média das margens das 3 sementes da EfficientNet-B0;
  - limiar principal = margem 0 (p calibrada 0,5): os pesos de classe tornam a margem 0 a fronteira de "classes igualmente prováveis"; mesmo critério do módulo tabular (etapa 2.4); Youden só secundário (instável: −2,3 a +1,9 entre sementes);
  - IC 95% por **bootstrap de pacientes** (2.000; 426 grupos; 624 imagens): imagens do mesmo paciente não são independentes;
  - DeLong com Holm e McNemar exato entre os ensembles das arquiteturas.
- **Resultado principal (D5.22):**

  | métrica | teste (IC 95%) | meta |
  |---|---|---|
  | AUC | 0,974 (0,960–0,985) | ≥ 0,95 ✅ |
  | PR-AUC | 0,980 (0,965–0,991) | — |
  | sensibilidade | 0,992 (0,982–1,000) | ≥ 0,95 ✅ |
  | especificidade | 0,714 (0,651–0,766) | ≥ 0,80 ❌ |
  | acurácia | 0,888 (0,859–0,913) | ≥ 0,90 ❌ |
  | VPP / VPN | 0,852 / 0,982 | — |
  | MCC / F1 | 0,768 / 0,917 | — |

  - Matriz de confusão: VP 387, FN 3, VN 167, FP 67. Quase todos os erros são falsos-positivos.
- **Todos os modelos:**
  - 9 execuções com AUC 0,964–0,981 e sensibilidade 0,987–1,000;
  - especificidade de **0,645 a 0,821**, variando com a semente (dp 0,04–0,09): T28 no teste;
  - ensembles: EfficientNet-B0 0,974 / 0,714; DenseNet-121 0,976 / 0,718; ResNet-50 0,982 / 0,731 (AUC / especificidade).
- **Comparações (D5.23):**
  - a ResNet-50 tem AUC maior que a EfficientNet-B0 (Δ 0,008; IC por paciente 0,003–0,014; DeLong-Holm p = 0,014) e que a DenseNet-121 (Δ 0,006; Holm p = 0,026);
  - as decisões no limiar 0 não diferem (McNemar-Holm p ≥ 0,79);
  - a validação, no teto, não antecipou a ordem (ResNet-50 ligeiramente abaixo na 5.3). Junto com o RSNA (T27), é a segunda evidência de que a validação interna no teto não ordena a generalização;
  - a escolha de referência é mantida: trocar agora seria escolher pelo teste.
- **Calibração (D5.26):**
  - T entre 1,16 e 2,57 (todos confiantes demais; ResNet-50 a mais);
  - no teste, a log-loss cai de 0,69 para 0,48 com a temperatura, mas o ECE fica em ≈ 0,105, porque a probabilidade média (0,73) supera a prevalência (0,625);
  - a calibração não se transfere sob mudança de distribuição.
- **Limiar:**
  - Youden piora a especificidade da EfficientNet-B0 (0,714 → 0,671), o que confirma a etapa 2.4 e Kuhn p. 425;
  - o limiar oráculo (só diagnóstico) daria especificidade de 0,88–0,93 com sensibilidade de 0,95: a rede **ordena** bem, mas as normais do teste se deslocaram (margem mediana −10,7 na validação × −4,5 no teste);
  - o ponto de Kermany 2018 (0,932 / 0,901) cai sobre a nossa curva ROC: a diferença é de limiar, que eles escolheram no teste.
- **Diagnósticos de atalho (D4.14, pré-registrados):**
  - especificidade validação → teste de 0,99 → 0,71, com a sensibilidade estável;
  - a área original sozinha dá AUC 0,939 no teste (menor = pneumonia). Tercis de área: 98% / 76% / 13% de pneumonias; AUC dentro dos tercis de 0,72 / 0,93 / 0,96, menor que a geral; no tercil das maiores (180 normais), especificidade 0,85;
  - sem duplicatas (618), métricas iguais; sensibilidade de 0,996 nas bacterianas e de 0,986 nas virais.
- **Achado central: o atalho geométrico (D5.24, T29).**
  - **Proporção:** só ela separa as classes com AUC de 0,87 no desenvolvimento (pneumonias mais largas: mediana 1,49 × 1,22). As normais do teste são mais largas que as do desenvolvimento (1,35 × 1,22).
  - **Especificidade nas normais do teste por tercil de proporção:** 0,92 / 0,79 / 0,42; correlação margem × proporção r = 0,60. No terço mais estreito, a meta é atingida.
  - **Intervenções contrafactuais na validação** (193 normais; 9 modelos; nenhum dado do teste):

    | variante | especificidade (EfficientNet-B0 / DenseNet-121 / ResNet-50) | margem mediana das normais (EfficientNet-B0) |
    |---|---|---|
    | original | 0,99 / 0,99 / 0,98 | −10,7 |
    | JPEG 75 (compressão do teste) | 0,99 / 0,98 / 0,98 | −10,6 |
    | resolução das pneumonias | 0,99 / 0,99 / 0,98 | −10,7 |
    | **proporção das pneumonias (recorte vertical)** | **0,55 / 0,54 / 0,61** | **−1,0** |
    | controle: mesmas faixas em preto, sem mudar a geometria | 0,85 / 0,79 / 0,89 | −4,5 |
    | proporção inversa (tórax alargado) | 1,00 / 1,00 / 1,00 | −13,0 (pneumonias: 16,7 → 6,9; sens 0,86) |

  - **Conclusões:**
    - o atalho de compressão (hipótese da Fase 4, D4.10) foi **neutralizado** pelo cache por área;
    - a rede responde à **geometria** do tórax no quadrado de 256 px, que codifica a proporção da imagem original;
    - parte do efeito do recorte é perda de conteúdo (controle de faixas), mas a maior parte é geometria;
    - as três arquiteturas reagem igual: o problema é dos dados e do pré-processamento.
  - **Para a Discussão:** é um caso concreto e **intervencional** de aprendizado por atalho (Geirhos et al. 2020), escondido por uma validação no teto. Redimensionar sem preservar a proporção é a prática comum (Buriboev 2025, p. 5), então o atalho provavelmente atua em outros trabalhos. A literatura costuma atribuir a especificidade baixa no teste do Kermany ao desbalanceamento.
  - **Ressalvas:** a análise foi desenhada depois do teste, embora use só a validação; o correlato clínico da proporção (idade, posicionamento, protocolo do aparelho) é desconhecido.
- **Desacordo entre sementes (D5.27):**
  - EfficientNet-B0: 34 imagens (5,4%), 30 normais; erro de 47% com desacordo × 9,2% com acordo; cobre 23% dos erros (ResNet-50: 41%);
  - sinal de incerteza útil, mas incompleto, porque os falsos-positivos do atalho são confiantes e unânimes.
- **Literatura (tabela `11_literatura.csv`):** só Kermany 2018 e este trabalho usam o teste oficial. Os 96–99% de acurácia vêm de divisões por imagem. Correção de citação: Sebastian 2025, Tab. 6, p. 14 — os 65,4% são da ResNet-50 padrão **com** tratamento do desbalanceamento (D5.28).

**Texto para Métodos (rascunho):** "A avaliação no conjunto de teste oficial foi realizada uma única vez, segundo um protocolo registrado antes do acesso aos dados de teste. A temperatura de calibração (Guo et al., 2017) e os limiares de decisão foram ajustados exclusivamente nas predições de validação e gravados, com o protocolo de análise, num arquivo com data e hora; somente então o conjunto de teste foi processado. O modelo principal foi a média das margens de três sementes da arquitetura de referência; o limiar principal foi a probabilidade calibrada de 0,5. Os intervalos de confiança de 95% foram obtidos por *bootstrap* reamostrando pacientes (2.000 reamostragens), porque o teste contém várias imagens por paciente. As AUCs foram comparadas pelo teste de DeLong com correção de Holm, e as decisões, pelo teste exato de McNemar."

**Texto para Resultados (rascunho):** "No teste oficial, o modelo principal obteve AUC de 0,974 (IC 95% 0,960–0,985), sensibilidade de 0,992 (0,982–1,000) e especificidade de 0,714 (0,651–0,766). Intervenções na validação mostraram que a recompressão JPEG e a redução de resolução não alteraram as predições, ao passo que recortar as radiografias normais até a proporção típica das pneumonias reduziu a especificidade de 0,99 para 0,55. No teste, a especificidade caiu de 0,92 para 0,42 entre o terço mais estreito e o mais largo das radiografias normais."

### 2.27 Remediação do atalho geométrico: resultado negativo pré-registrado (Etapa 5.4b)
- **Artefatos:**
  - notebook `11b_img_remediacao_proporcao.ipynb` (11 verificações);
  - código: `src/tcc_diag/vision/remediation.py`, `data.stretch_aspect` / `AspectSampler`, `evaluation.band_variant` / `flat_border_runs`;
  - script `scripts/run_xray_remediation.py`; testes em `tests/test_vision_aspect.py` (20 testes);
  - pré-registro e aceitação: `11b_criterios.json` (2026-11-29T20:18:25, antes do primeiro treino) e `11b_aceitacao.json`;
  - tabelas: `11b_execucoes.csv`, `11b_contrafactual_validacao.csv`, `11b_contrafactual_resumo.csv`, `11b_correlacao_natural.csv`, `11b_aceitacao.csv`, `11b_faixas_diagnostico.csv`, `11b_faixas_resumo.csv`, `11b_bordas_lisas.csv`, `11b_bordas_lisas_resumo.csv`;
  - figuras: `11b_augmentation_exemplos.png`, `11b_forma_aparente.png`, `11b_curvas.png`, `11b_contrafactual.png`, `11b_faixas.png`;
  - resumo: `11b_remediacao_resumo.json`.
- **Método:**
  - transformação: **estiramento anisotrópico com área preservada** no cache de 256 px (x × √s, y × 1/√s; recorte ou preenchimento preto), com s limitado a [1/1,6; 1,6], faixa contida na variação natural das proporções (0,99–2,22 entre os percentis 1 e 99), e portanto "segura" no sentido de Shorten & Khoshgoftaar 2019, p. 7;
  - dois braços: `aleatoria` (log s uniforme, independente da imagem) e `reamostra` (classe sorteada com p = 1/2, proporção a′ sorteada entre as imagens de treino dessa classe, s = a/a′);
  - EfficientNet-B0 com o protocolo da 5.3 e sementes 42–44 (6 treinos, ~54 min de GPU);
  - base teórica: o augmentation codifica uma invariância conhecida a priori (Goodfellow et al. 2016, §7.4).
- **Critérios pré-registrados** (conjunto das 3 sementes; validação do Kermany e RSNA `ft_val`):
  - C1: especificidade ≥ 0,90 com as normais recortadas até a proporção das pneumonias;
  - C2: sensibilidade ≥ 0,95 com as pneumonias recortadas até 1,0;
  - C3: AUC de validação com queda ≤ 0,005;
  - C4: sensibilidade e especificidade de validação ≥ 0,95;
  - C5: AUC no RSNA com queda ≤ 0,02;
  - escolha pela regra de 1 EP (aleatório < reamostra); nenhum aprovado → fica a 5.3 e o teste não é relido.
- **Resultados (validação; conjunto de 3 sementes):**

| medida | referência (5.3) | estiramento aleatório | proporção reamostrada |
|---|---|---|---|
| KS da forma aparente entre as classes (treino) | 0,59 | 0,23 | 0,03 |
| AUC de validação | 0,9993 | 0,9983 | 0,9986 |
| sens / esp de validação | 0,978 / 0,990 | 0,964 / 0,979 | 0,971 / 0,984 |
| **C1:** esp. com recorte de proporção | 0,554 | 0,870 | 0,881 |
| **C2:** sens. com recorte inverso | 0,863 | 0,969 | 0,968 |
| controle `faixas` (preto) | 0,850 | 0,518 | 0,466 |
| ρ margem × proporção, normais | 0,18 (0,04–0,32) | −0,13 (−0,27–0,01) | −0,14 (−0,28–0,01) |
| ρ margem × proporção, pneumonias | 0,30 (0,20–0,40) | 0,18 (0,09–0,28) | 0,20 (0,11–0,30) |
| RSNA `ft_val`: AUC (AP / PA) | 0,750 (0,870 / 0,849) | 0,793 (0,898 / 0,886) | 0,796 (0,886 / 0,887) |
| aprovado | não (C1, C2) | **não (C1)** | **não (C1)** |

- **Desfecho (D5.30):**
  - nenhum braço aprovado;
  - o modelo de referência continua sendo o da 5.3;
  - o teste do Kermany **não foi relido** (não existem arquivos de teste da 5.4b);
  - o resultado oficial continua o da 5.4.
- **Efeito parcial (D5.31):**
  - o deslocamento da margem causado pelo recorte cai cerca de 60% (9,7 → ~3,8);
  - o recorte inverso deixa de importar;
  - o RSNA melhora (descritivo; imagens quadradas, que a rede original lia como "normais largas");
  - custo: AUC de validação −0,001;
  - **o braço aleatório não parou antes do teto de 30 épocas** em nenhuma semente.
- **Diagnóstico pós-aceitação (D5.32):** a mesma área removida das normais da validação, de quatro formas:

| variante | referência | aleatório | reamostra |
|---|---|---|---|
| borda repetida (perde conteúdo, sem região lisa) | 0,969 | 0,933 | 0,948 |
| preto em cima e embaixo (= controle `faixas`) | 0,850 | 0,518 | 0,466 |
| cinza médio em cima e embaixo | **0,249** | 0,332 | 0,285 |
| preto nas laterais (mesma área) | 0,984 | 1,000 | 0,995 |

  - **Bordas lisas nos dados de desenvolvimento** (colunas/linhas com desvio padrão < 3 a partir da borda, cache de 256 px):
    - laterais lisas em **40,0% das normais** e **7,6% das pneumonias** do treino; na validação, 43,5% e 7,8%;
    - cima/baixo lisos ≤ 1% nas duas classes;
    - a presença de colunas laterais lisas, sozinha, tem AUC 0,66 no treino.
  - **Interpretação:**
    - as redes aprenderam "região lisa nas laterais = normal" e tratam uma região lisa em cima e embaixo como sinal contrário (nova ameaça T30);
    - o defeito já existia na referência, mas só apareceu com o controle cinza;
    - o preenchimento preto do estiramento reforçou o efeito; na reamostragem, a posição da faixa acompanha a classe (s mediano 1,12 nas pneumonias × 0,91 nas normais);
    - sem região lisa, a perda de conteúdo sozinha custa só 3–5 pontos de especificidade;
    - portanto, o C1 não atingido (0,87–0,88) mistura um resíduo geométrico com a perda de conteúdo.
  - **Lição de método:** o preenchimento de um augmentation é uma escolha de projeto (Shorten & Khoshgoftaar 2019, p. 8: constante ou ruído). No *random erasing*, preencher com valores aleatórios funcionou melhor (p. 15), mas a transformação nem sempre preserva o rótulo (p. 16). Um augmentation que corrige um atalho pode criar outro, se o artefato que introduz acompanhar a classe.
- **Proposta para o gate (D5.33): etapa 5.4c**
  - estiramento sem faixas pretas (recorte em vez de preenchimento);
  - faixas lisas aleatórias em qualquer borda, com tom aleatório e independentes da classe;
  - mesmos C1–C5 e um novo C6 (especificidade ≥ 0,90 com as faixas preta, cinza e lateral), pré-registrados de novo;
  - ressalva: uma segunda iteração na validação aumenta o otimismo de seleção, e a evidência independente continua sendo o RSNA (5.6).
- **Para a Discussão:**
  - **contribuição metodológica:** um resultado negativo pré-registrado e diagnosticado por intervenções;
  - o atalho geométrico é parcialmente removível;
  - remover um atalho revela outro do mesmo processo de aquisição (o enquadramento);
  - a validação interna **piora** quando o atalho é removido, porque compartilha o atalho com o treino, enquanto a transferência para outro hospital **melhora**;
  - é um argumento direto contra selecionar modelos só pela validação interna (Geirhos et al. 2020; Zech et al. 2018).
- **Ressalvas:**
  - o diagnóstico das faixas foi desenhado depois da aceitação, sem mudar a decisão;
  - a correlação residual nas pneumonias pode ser em parte genuína (idade, extensão da doença);
  - só a arquitetura de referência foi retreinada.

**Texto para Métodos (rascunho):** "Para remover a dependência da proporção da imagem, a rede de referência foi retreinada com um aumento de dados que estica a imagem anisotropicamente, preservando a área (fator s ∈ [1/1,6; 1,6]), em duas variantes: fator aleatório e reamostragem da proporção aparente com distribuição igual entre as classes. Critérios de aceitação baseados em intervenções na validação, na não inferioridade na validação e no desempenho em outro hospital (RSNA) foram registrados antes dos treinos."

**Texto para Resultados (rascunho):** "Nenhuma variante atingiu o critério pré-registrado de invariância (especificidade sob recorte de proporção de 0,870 e 0,881, para um mínimo de 0,90), embora ambas tenham reduzido a dependência da proporção (de 0,554) e melhorado a AUC no RSNA (de 0,750 para 0,793–0,796). O conjunto de teste não foi reavaliado. Um diagnóstico posterior mostrou que as redes interpretam regiões uniformes nas bordas superior e inferior como sinal de pneumonia (especificidade de 0,25 a 0,85, conforme o preenchimento), padrão relacionado à presença de bordas laterais uniformes em 40% das radiografias normais do treino, contra 8% das pneumonias."

### 2.28 Segunda remediação: estiramento sem preenchimento + faixas lisas aleatórias (Etapa 5.4c)
- **Artefatos:**
  - notebook `11c_img_remediacao_faixas.ipynb` (9 verificações);
  - código: `data.stretch_aspect_cover`, `data.flat_bands` / `BandAug`, e `remediation.Stage`, um objeto por etapa (`R.B`, `R.C`);
  - script `scripts/run_xray_remediation.py --etapa 5.4c`; testes em `tests/test_vision_aspect.py` (25 testes);
  - pré-registro e aceitação: `11c_criterios.json` (2026-11-29T22:25:03, antes do primeiro treino) e `11c_aceitacao.json`;
  - tabelas: `11c_execucoes.csv`, `11c_contrafactual_validacao.csv`, `11c_faixas_diagnostico.csv`, `11c_invariancia_resumo.csv`, `11c_deslocamento_recorte.csv`, `11c_correlacao_natural.csv`, `11c_aceitacao.csv`;
  - figuras: `11c_augmentation_exemplos.png`, `11c_curvas.png`, `11c_invariancia.png`;
  - resumo: `11c_remediacao_resumo.json`.
- **Método:**
  - os mesmos dois braços da 5.4b, com o estiramento **sem preenchimento**: o eixo encolhido volta ao tamanho original e o excesso do outro é recortado no centro;
  - **faixas lisas aleatórias** nas bordas: p = 0,5; uma de 6 configurações; largura de 2% a 20%; tom U(0, 1). É um *random erasing* restrito às bordas, com valores aleatórios (Shorten & Khoshgoftaar 2019, p. 15; Zhong et al. 2020);
  - critérios: C1–C5 idênticos aos da 5.4b, mais **C6** (especificidade ≥ 0,90 nas quatro variantes de faixas);
  - regra fixa: sem aprovados, fica a 5.3 e **não há nova tentativa**;
  - a ressalva de circularidade (C1, C2 e C6 são checagens de manipulação) foi gravada no próprio pré-registro.
- **Resultados (validação; conjunto de 3 sementes):**

| medida | referência | 5.4b aleat. | 5.4b reamostra | **5.4c aleat.** | **5.4c reamostra** |
|---|---|---|---|---|---|
| AUC de validação | 0,9993 | 0,9983 | 0,9986 | 0,9982 | 0,9985 |
| sens / esp de validação | 0,978 / 0,990 | 0,964 / 0,979 | 0,971 / 0,984 | 0,991 / 0,979 | 0,995 / 0,964 |
| **C1:** esp. com recorte de proporção | 0,554 | 0,870 | 0,881 | **0,725** | **0,679** |
| C2: sens. com recorte inverso | 0,863 | 0,969 | 0,968 | 0,975 | 0,978 |
| **C6:** menor esp. nas 4 faixas | 0,249 | 0,285 | 0,332 | **0,948** | **0,948** |
| deslocamento relativo da margem sob recorte | 0,36 | 0,18 | 0,18 | 0,21 | 0,21 |
| margem mediana das normais (original) | −10,7 | −9,7 | −9,3 | −6,3 | −6,8 |
| ρ margem × proporção, normais | 0,18 | −0,13 | −0,14 | **0,03** | **−0,04** |
| ρ margem × proporção, pneumonias | 0,30 | 0,18 | 0,20 | 0,25 | 0,19 |
| RSNA `ft_val` AUC | 0,750 | 0,793 | 0,796 | 0,794 | 0,776 |
| aprovado | — | não (C1) | não (C1) | **não (C1)** | **não (C1)** |

  - Sob o recorte, as sementes isoladas variam de 0,51 a 0,93.
- **Desfecho (D5.35):**
  - nenhum braço aprovado;
  - a EfficientNet-B0 da 5.3 continua como referência da interface e das etapas 5.5 e 5.6;
  - o teste do Kermany não foi relido em nenhuma das duas tentativas;
  - fim das tentativas de remediação.
- **Diagnóstico pós-aceitação (D5.36):**
  - nas duas etapas, a correção corta **pela metade** a dependência da geometria (deslocamento relativo de 0,36 para ~0,2), sem eliminá-la;
  - C1 piorou na 5.4c porque as normais ficaram **menos confiantes** (−9,5 → −6,5), provavelmente por perderem o sinal das bordas lisas que inflava a confiança;
  - a especificidade sob intervenção mistura invariância e confiança;
  - o deslocamento pareado relativo seria o critério mais direto; fica como lição para trabalhos futuros, sem aplicação retroativa.
- **Evidência descritiva a favor (D5.37):**
  - a correlação natural margem × proporção nas normais vai a ~0 (observacional, fora da família do treino);
  - o RSNA melhora em todas as remediações (0,78–0,80 × 0,75), também na 5.4b, que reforçava o atalho das bordas. O ganho de transferência vem, portanto, da parte geométrica.
- **Consequências:**
  - **5.5 (Grad-CAM):** conferir a atenção às bordas e ao contorno do tórax na referência;
  - **5.6 (RSNA):** os modelos remediados podem entrar como comparação **secundária pré-registrada**;
  - **interface (Fase 7; D5.38):** avisar quando a proporção ou a presença de bordas lisas fugir da faixa das normais do treino.
- **Para a Discussão:**
  - duas tentativas pré-registradas, com desfecho negativo honesto, mostram que **atalhos de aquisição são encadeados**: corrigir a geometria expôs as bordas, e corrigir as bordas expôs a dependência da confiança;
  - um augmentation reduz um atalho, mas não o elimina, quando o sinal espúrio está misturado ao enquadramento real;
  - a validação interna não discrimina essas versões (AUC 0,998–0,999 em todas). O RSNA e as intervenções são os instrumentos que discriminam.
- **Ressalvas:**
  - segunda iteração sobre a mesma validação (otimismo de seleção), contida pela regra de "sem nova tentativa";
  - o diagnóstico de deslocamento foi feito depois da aceitação;
  - só a arquitetura de referência foi retreinada.

**Texto para Resultados (rascunho):** "Uma segunda tentativa, com o estiramento sem preenchimento e faixas uniformes aleatórias nas bordas, eliminou a sensibilidade às faixas (especificidade mínima de 0,948 nas quatro variantes) e anulou a correlação entre a margem e a proporção original nas radiografias normais (ρ = 0,03 e −0,04), mas também não atingiu o critério de invariância geométrica (especificidade sob recorte de 0,725 e 0,679). Nas duas tentativas, o deslocamento da margem induzido pelo recorte caiu à metade (0,36 → 0,18–0,21 da separação entre as classes), sem desaparecer. Conforme a regra registrada, o modelo original foi mantido e o conjunto de teste não foi reavaliado."

### 2.29 Grad-CAM: sanidade aprovada, mapas plausíveis e enganosos (Etapa 5.5)
- **Artefatos:**
  - notebook `12_img_gradcam.ipynb` (11 verificações);
  - código: `src/tcc_diag/vision/gradcam.py` (Grad-CAM funcional, cascata, oclusão, medidas de mapa) e `gradcam_study.py` (estudo);
  - script `scripts/run_xray_gradcam.py`; testes em `tests/test_vision_gradcam.py` (13 testes);
  - pré-registro `12_criterios_gradcam.json` (2026-11-29T23:53:17, antes de qualquer mapa);
  - tabelas: `12_sanidade_cascata.csv`, `12_bordas_grupos.csv`, `12_bordas_tercis.csv`, `12_intervencoes.csv`, `12_oclusao.csv`, `12_concordancia_arquiteturas.csv`, `12_literatura.csv`;
  - figuras: `12_sanidade_cascata.png`, `12_galeria_teste.png`, `12_mapas_medios.png`, `12_intervencoes.png`, `12_gradcam_oclusao.png`;
  - resumo: `12_gradcam_resumo.json`; mapas em `data/processed/gradcam/` (regeneráveis pelo script).
- **Método:**
  - Grad-CAM (Selvaraju et al. 2017; receita em Molnar, *Pixel Attribution*) sobre a **margem** (logit₁ − logit₀): evidência a favor de pneumonia;
  - camadas: EfficientNet-B0 `features`, DenseNet-121 `features`/norm5, ResNet-50 `layer4`; mapa nativo 7 × 7;
  - implementação funcional, sem *hooks* (a DenseNet do torchvision tem um ReLU *in-place* depois de norm5), conferida contra a `pytorch-grad-cam` (r > 0,999). Com média global seguida de camada linear, vale a identidade exata Σ(L₊ − L₋) = margem − viés (teste);
  - conjunto das 3 sementes = média das massas (mapa normalizado para somar 1) das sementes com mapa **não nulo**;
  - **segundo método:** oclusão por **borramento** (janela de 32 px, passo 16; Zeiler & Fergus 2014; Kermany 2018, p. 13, só em OCT). Borrar em vez de pintar de cinza evita criar a região lisa, que é um sinal para estas redes (T30). Atende à recomendação de Molnar de comparar métodos (*Limitations*: Ghorbani 2019; Kindermans 2019);
  - o teste do Kermany foi usado **só de forma descritiva**, para explicar os erros da 5.4.
- **S1, teste de sanidade (bloqueante; Adebayo et al. 2018): aprovado.**
  - Randomização em cascata, do topo para a base, 64 imagens da validação (semente 42).
  - Spearman mediano final: 0,000 (EfficientNet-B0), 0,000 (DenseNet-121) e 0,003 (ResNet-50), contra o limite de 0,3; SSIM de 0,1–0,4.
  - O mapa muda já ao randomizar só a cabeça.
  - Robusto sem as imagens de mapa treinado nulo: 0,07, −0,14 e 0,003.
- **Mapas nulos (nenhuma evidência de pneumonia):**
  - só em imagens chamadas de normais: no teste, 49 das 167 VN têm ao menos uma semente nula, e 5 têm as três;
  - na validação, 32 das 193 normais têm as três sementes nulas;
  - a convenção "nulo → massa uniforme" foi trocada por exclusão, porque contaminava as frações de borda.
- **Resultados (teste; referência EfficientNet-B0, 3 sementes):**

| grupo | n | cima/baixo | laterais | centro | pico num canto |
|---|---|---|---|---|---|
| VP | 387 | 0,111 | 0,217 | 0,671 | 3,4% |
| FP | 67 | 0,152 | 0,158 | 0,671 | 7,5% |
| VN (com mapa) | 162 | 0,240 | 0,298 | 0,415 | 29,6% |
| FN | 3 | 0,127 | 0,182 | 0,717 | 0% |
| massa uniforme | — | 0,250 | 0,188 | 0,563 | 8,2% |

  - **Mapas médios:** FP e VP são parecidos (Spearman 0,84) e concentram a massa nos campos pulmonares médios e inferiores. O FP tem um pouco mais no canto superior esquerdo, onde fica o marcador "R" (1,7 × 1,0 vezes o uniforme).
  - **A6 (análise posterior ao pré-registro):** a regressão logística sobre o mapa separa FP de VP com AUC 0,79, pior que a margem (0,92). O mapa não traz sinal confiável de erro.
  - **Normais do teste por tercil de proporção:** a massa nas laterais vai de 0,37 (estreitas) a 0,17 (largas), enquanto a especificidade vai de 0,92 a 0,42. Nas normais largas, a evidência migra para dentro dos pulmões.
- **A3, intervenções nas normais da validação (o achado central):**

| variante | margem mediana | especificidade | cima/baixo | centro | Spearman com o original |
|---|---|---|---|---|---|
| original | −10,7 | 0,990 | 0,361 | 0,195 | 1 |
| recorte de proporção | −1,0 | 0,554 | 0,189 | 0,651 | 0,37 |
| **faixas cinza em cima/embaixo** | **+5,2** | **0,249** | **0,137** | **0,685** | **0,06** |
| controle (borda repetida) | −8,3 | 0,969 | 0,373 | 0,340 | 0,57 |

  - Uma intervenção **fora dos pulmões** vira a decisão, e o mapa passa a mostrar evidência **dentro dos pulmões**, não nas faixas.
  - O Grad-CAM mostraria a um médico um mapa anatomicamente plausível para uma decisão causada pelo enquadramento (D5.41; nova ameaça T31).
- **A1, oclusão:**
  - concordância moderada com o Grad-CAM: Spearman 0,29–0,31 por grupo, contra 0,54 entre as oclusões de duas sementes;
  - os dois métodos põem a evidência de VP e FP nos pulmões;
  - nenhum revela o atalho, porque os dois medem efeitos locais e o atalho é global.
- **A4, concordância entre arquiteturas:** 0,45–0,48 (0,25–0,31 nas normais), contra 0,53–0,73 entre sementes da mesma rede. O mapa explica o **modelo**, não a doença.
- **Decisões D5.39–D5.43:**
  - S1 aprovado: o Grad-CAM vai para a interface;
  - legenda fixa na interface ("onde a rede encontrou evidência; não confirma o diagnóstico nem o motivo; pode parecer plausível mesmo quando a rede erra");
  - mapa nulo exibido como "nenhuma evidência localizada";
  - oclusão só em "Sobre os Modelos";
  - localização quantitativa (IoU, *pointing game*, energia na caixa) contra as caixas do RSNA na 5.6.
- **Para a Discussão:**
  - **contribuição:** um caso medido de "explicação plausível, decisão por atalho". O mapa passa no teste de sanidade (é fiel ao modelo), mas o modelo usa o enquadramento, e o enquadramento aparece no mapa como evidência pulmonar;
  - teste de sanidade, segundo método e intervenções são complementares; só as intervenções revelam o atalho;
  - na literatura de pneumonia revisada, ninguém aplica sanidade nem intervenção ao mapa (Kermany: oclusão só em OCT; Ennab: IoU e radiologistas, sem sanidade).
- **Ressalvas:**
  - mapa grosseiro (7 × 7);
  - sem máscara de pulmão: "centro" e "bordas" são proxies geométricos;
  - a A6 foi feita depois do pré-registro;
  - a hipótese do marcador "R" é qualitativa e não foi testada por intervenção.

**Texto para Métodos (rascunho):** "As decisões foram explicadas por Grad-CAM (Selvaraju et al., 2017) aplicado à margem entre os logits, na última camada convolucional de cada arquitetura. Antes de qualquer análise, registrou-se um teste de sanidade por randomização em cascata dos pesos (Adebayo et al., 2018), com critério de aprovação definido previamente. Como segundo método, usou-se a oclusão por borramento local. Os mapas foram analisados por grupo de decisão no conjunto de teste e sob intervenções de efeito conhecido nas radiografias normais da validação."

**Texto para Resultados (rascunho):** "O Grad-CAM passou no teste de sanidade nas três arquiteturas (correlação mediana de Spearman com a rede randomizada ≤ 0,003). Nos verdadeiros e falsos positivos, a evidência concentrou-se nos campos pulmonares médios e inferiores, com mapas médios semelhantes (ρ = 0,84). A inserção de faixas uniformes nas bordas superior e inferior de radiografias normais, sem alterar a anatomia, reduziu a especificidade de 0,99 para 0,25 e deslocou a evidência do mapa para dentro dos pulmões (fração central de 0,20 para 0,69), produzindo explicações anatomicamente plausíveis para decisões induzidas pelo enquadramento."

### 2.30 Validação externa no RSNA: zero-shot, ajuste fino e Grad-CAM × caixas (Etapa 5.6)
- **Artefatos:**
  - notebook `13_img_validacao_externa_rsna.ipynb` (7 verificações);
  - código `src/tcc_diag/vision/external.py`; script `scripts/run_xray_external.py`; testes em `tests/test_vision_external.py` (6);
  - pré-registro `13_criterios_rsna.json` (2026-11-30T00:30:18, antes dos treinos); pontos de operação `13_pontos_operacao.json` (01:59:53); teste lido uma vez (01:59:53–02:05:57; `13_teste_manifesto.json`);
  - tabelas: `13_ajuste_fino_execucoes.csv`, `13_rsna_resultados.csv`, `13_rsna_comparacoes.csv`, `13_pontos_operacao_teste.csv`, `13_incidencia.csv`, `13_idade.csv`, `13_gradcam_caixas.csv`, `13_gradcam_caixas_ic.csv`, `13_auditoria_marcadores.csv`, `13_literatura.csv`, `13_rsna_teste_predicoes.csv`;
  - figuras: `13_ajuste_fino_curvas.png`, `13_rsna_auc.png`, `13_incidencia.png`, `13_gradcam_caixas.png`;
  - resumo: `13_rsna_resumo.json`.
- **Método:**
  - teste do RSNA: fold de teste da 4.2 (8.007 imagens; tarefa principal opacidade × normal: 4.459 imagens, 1.803 × 2.656; AP 74% e PA 16% de opacidades);
  - **zero-shot:** 9 redes da 5.3 e 12 remediadas (5.4b/5.4c), com o ponto de operação do Kermany;
  - **ajuste fino:** protocolo da 5.3 no `ft_train` equilibrado por incidência (3.582), escolha no `ft_val` equilibrado (598). São 3 arquiteturas × 3 sementes a partir do checkpoint do Kermany e EfficientNet-B0 × 3 a partir só do ImageNet (controle do pré-treino pediátrico);
  - AUC sobre a margem, geral e **dentro de AP e de PA**; IC por bootstrap de **imagens** (2.000, as mesmas reamostras para todos os modelos; sem ID de paciente, T11); DeLong com Holm;
  - **Grad-CAM × caixas:** *pointing game*, energia na caixa e IoU do mapa ≥ 0,5 × máximo (Ennab 2025, p. 8), contra o mapa uniforme e o mapa médio das caixas do `ft_train`. Caixas de Shih et al. 2019: 18 radiologistas, só 4.527 de 30.000 com leitura tripla (p. 2–4).
- **Resultados (teste do RSNA; conjuntos de 3 sementes):**

| modelo | AUC geral (IC 95%) | AUC em AP | AUC em PA | alvo oficial |
|---|---|---|---|---|
| **EfficientNet-B0, referência, zero-shot** | **0,922 (0,914–0,930)** | **0,858** | **0,854** | 0,801 |
| DenseNet-121, zero-shot | 0,939 | 0,918 | 0,880 | 0,812 |
| ResNet-50, zero-shot | 0,941 | 0,927 | 0,882 | 0,823 |
| 5.4b aleatório / reamostra, zero-shot | 0,936 / 0,936 | 0,893 / 0,886 | 0,883 / 0,883 | 0,808 / 0,804 |
| 5.4c aleatório + faixas / reamostra + faixas, zero-shot | 0,939 / 0,931 | 0,903 / 0,874 | 0,891 / 0,880 | 0,815 / 0,803 |
| **EfficientNet-B0, ajuste fino (de Kermany)** | **0,980 (0,976–0,983)** | **0,984** | **0,965** | 0,842 |
| DenseNet-121 / ResNet-50, ajuste fino | 0,981 / 0,979 | 0,985 / 0,984 | 0,968 / 0,966 | 0,838 / 0,845 |
| EfficientNet-B0, ajuste fino (só ImageNet) | 0,979 | 0,983 | 0,967 | 0,843 |

- **Achados:**
  1. **Queda de domínio:** 0,974 (Kermany) → 0,922 no RSNA, e **0,86 dentro de cada incidência**. A diferença de ~0,06 entre a AUC geral e a AUC dentro das incidências vem do confundidor (T12).
  2. **Detector de incidência (T25 confirmada no teste):**
     - entre as normais, a margem separa AP de PA com AUC de 0,96;
     - margem mediana de uma normal AP: +7,4 (lado "pneumonia");
     - no limiar do Kermany: especificidade de **0,148** em AP e sensibilidade de **0,591** em PA;
     - recalibrar só o limiar (Youden no `ft_val`) troca sensibilidade por especificidade (0,678 / 0,942), mas não resolve a ordenação;
     - ECE de 0,136.
  3. **T27 confirmada num teste independente:** sem ajuste, a referência é a **pior** das três arquiteturas (−0,017 e −0,020; p Holm < 0,001), e as outras duas empatam (p = 0,09). A validação interna (0,999 nas três) não anteviu a ordem (D5.46).
  4. **Remediações (D5.37/D5.47):**
     - as 4 superam a referência (+0,009 a +0,018; p Holm < 0,001), também dentro de AP e de PA;
     - é **evidência independente** de que remover o atalho geométrico melhora a generalização, apesar de C1 reprovado;
     - a melhor (5.4c aleatório + faixas, 0,939) alcança DenseNet-121 e ResNet-50.
  5. **Ajuste fino:**
     - AUC de 0,980, equilibrado por incidência (AP × PA nas normais: 0,44), calibrado (ECE 0,030), sensibilidade/especificidade de 0,907 / 0,945;
     - as três arquiteturas empatam;
     - **o pré-treino pediátrico não ajuda:** Kermany × ImageNet, Δ de 0,0008 (IC −0,0008 a 0,0024; p = 0,33). Na época 1, só com a cabeça, 0,886 × 0,896 no `ft_val`.
     - Limite superior otimista (T11).
  6. **Localização (D5.49):**

| mapa | *pointing game* | energia na caixa | IoU |
|---|---|---|---|
| zero-shot (Kermany) | 0,29 | 0,19 | 0,17 |
| ajuste fino (de Kermany) | **0,76** | 0,34 | 0,33 |
| ajuste fino (só ImageNet) | 0,74 | 0,36 | 0,33 |
| referência: média das caixas (não olha a imagem) | 0,58 | 0,29 | 0,29 |
| referência: uniforme | 0,12 | 0,12 | 0,12 |

     - Sem ajuste, o mapa localiza **pior que o mapa médio das caixas**. É a confirmação quantitativa de T31 com anotação independente.
     - Em PA, a localização é pior que em AP (0,65 × 0,79).
  7. **Marcadores (D4.4):**
     - sem ajuste, a massa na faixa superior das normais AP (onde fica "AP PORTABLE") é pequena (0,06 × 0,14 nas PA);
     - o efeito da incidência aparece como evidência pulmonar, e não como leitura do texto.
  8. **Idade (descritivo):** nos menores de 18 do RSNA (n = 229), a AUC sem ajuste é **menor**: 0,868 (0,814–0,914), contra 0,924 e 0,938 nos adultos. Não são crianças de 1 a 5 anos; não autoriza uso pediátrico fora do perfil do Kermany.
- **Decisões D5.44–D5.50:**
  - referência e ferramenta mantidas (pré-registro);
  - módulo de raio-X com **uso pretendido pediátrico**, com avisos para adultos e AP na interface;
  - modelo ajustado no RSNA **não** vai para a ferramenta (T11; outra população). Trabalho futuro: um módulo adulto com dados que tenham ID de paciente;
  - recomendação para versões futuras: treinar com o augmentation da 5.4c;
  - auditoria de Kundu 2021.
- **Para a Discussão:**
  - **a validação externa é o único instrumento que expôs três coisas que a validação interna escondia:** a ordem real das arquiteturas, o ganho das remediações e a rede como detector de incidência;
  - a AUC geral no RSNA superestima a capacidade (0,922 × 0,86 dentro das incidências): relatar sempre estratificado;
  - o pré-treino pediátrico não transfere valor para adultos;
  - com dados do domínio e um desenho equilibrado por incidência, a AUC chega a 0,98 e a localização passa a fazer sentido.
- **Ressalvas:**
  - IC por imagem (sem ID de paciente);
  - ajuste fino otimista (T11);
  - caixas de leitura única na maior parte;
  - "não normais" fora da tarefa principal;
  - remediações e arquiteturas comparadas no mesmo teste (Holm por família).

**Texto para Métodos (rascunho):** "A validação externa usou o conjunto do RSNA Pneumonia Detection Challenge (Shih et al., 2019), em uma partição de teste (30% por classe e incidência) não utilizada em nenhuma decisão anterior. Os modelos treinados no conjunto pediátrico foram aplicados sem ajuste (*zero-shot*) e, em seguida, ajustados por um protocolo idêntico ao original em um subconjunto equilibrado por incidência (AP/PA), para remover o confundimento entre incidência e diagnóstico. Os pontos de operação dos modelos ajustados foram definidos na validação e registrados antes da leitura do teste. A discriminação foi relatada no total e dentro de cada incidência, e a localização do Grad-CAM foi comparada com as caixas delimitadas por radiologistas e com mapas de referência."

**Texto para Resultados (rascunho):** "Aplicado sem ajuste a adultos, o modelo de referência obteve AUC de 0,922 (IC 95% 0,914–0,930), mas apenas 0,858 e 0,854 dentro das incidências AP e PA; entre as radiografias normais, sua saída separou AP de PA com AUC de 0,96, e, com o limiar original, a especificidade em AP foi de 0,15. As redes treinadas com os aumentos de dados remediadores superaram a referência (+0,009 a +0,018; p < 0,001). Após ajuste fino em 3.582 imagens equilibradas por incidência, a AUC foi de 0,980 (0,976–0,983), sem diferença entre partir do modelo pediátrico ou só do ImageNet, e o Grad-CAM passou a apontar para dentro das caixas dos radiologistas em 76% das opacidades, contra 29% sem ajuste e 58% de um mapa que apenas codifica a localização média das opacidades."

### 2.31 Replicação do vazamento nas imagens e controle das coortes (Etapas 5.7 e 5.7b)
- **Artefatos:**
  - notebook `13b_img_replicacao_vazamento.ipynb` (10 verificações);
  - código `src/tcc_diag/vision/leakage.py`; script `scripts/run_xray_leakage.py` (`--controle` para a 5.7b); testes em `tests/test_vision_leakage.py` (5);
  - pré-registros: `13b_criterios_vazamento.json` (2026-11-30T02:17:22, antes dos 9 treinos) e `13b_criterios_controle.json` (03:36:45, antes dos 3 treinos do controle);
  - tabelas: `13b_interno.csv`, `13b_coortes.csv`, `13b_rsna.csv`, `13b_rsna_delong.csv`, `13b_literatura.csv`, `13b_controle_interno.csv`, `13b_controle_rsna.csv`; predições `13b_predicoes.csv`, `13b_rsna_predicoes.csv`, `13b_controle_predicoes.csv`, `13b_controle_rsna_predicoes.csv`;
  - figuras: `13b_vazamento.png`, `13b_controle.png`; resumo: `13b_vazamento_resumo.json`.
- **Método:** EfficientNet-B0, protocolo da 5.3, sementes 42–44 (12 treinos, ~1,5 h de GPU).
  - **`por_imagem`:** divisão aleatória por imagem (`leaky_split` da 4.2; 56% do teste com paciente no treino; Salehi 2021, Sebastian 2025, Kundu 2021);
  - **`selecao_teste`:** divisão correta; época e checkpoint escolhidos pela AUC do teste oficial (Kermany 2018, p. 13). O treino é determinístico: a perda de treino é idêntica à da 5.3 em todas as épocas (conferido);
  - **`aug_antes`:** 2 cópias aumentadas fixas de cada normal antes da divisão (Salehi 2021); 50% do teste tem a mesma radiografia no treino e 86% o paciente;
  - **controle `misturado_paciente` (5.7b):** todas as 5.856 imagens, divisão **agrupada** por paciente e duplicata (0% de sobreposição), com a mesma mistura de coortes da `por_imagem` (484 imagens do teste oficial no treino; 78 no teste);
  - medidas: próprio teste (como a literatura), subconjunto **limpo** (sem paciente nem cópia no treino), **coorte de origem** (desenvolvimento × teste oficial) e teste do RSNA (as 4.459 imagens e as reamostras da 5.6; DeLong com Holm).
- **Resultados (conjunto de 3 sementes, margem 0):**

| protocolo | acurácia no próprio teste | AUC no próprio teste | AUC no RSNA (IC 95%) | AP / PA |
|---|---|---|---|---|
| **correto (5.3/5.4)** | **0,888** | 0,974 | **0,922 (0,914–0,930)** | 0,858 / 0,854 |
| divisão por imagem | 0,976 | 0,998 | 0,938 (0,931–0,945) | 0,904 / 0,883 |
| seleção pelo teste | 0,905 (0,936 com limiar no teste) | 0,979 | 0,914 (0,906–0,923) | 0,822 / 0,845 |
| augmentation antes da divisão | 0,975 | 0,999 | 0,924 (0,916–0,932) | 0,846 / 0,870 |
| **controle: misturado sem vazamento** | **0,972** | 0,997 | **0,940 (0,934–0,947)** | 0,898 / 0,892 |

- **Achados:**
  1. **H1 confirmada:** com a mesma rede, as práticas da literatura reproduzem os números publicados (0,975–0,976 × 0,961–0,988 de Sebastian, Kundu e Buriboev). Só escolher o limiar pelo teste leva o protocolo correto de 0,888 a 0,926; com a época também escolhida pelo teste, 0,936 (Kermany 2018 relatou 0,928).
  2. **O vazamento de paciente explica pouco:** o subconjunto limpo do teste da `por_imagem` tem 0,971 de acurácia (AUC 0,996), quase igual ao com vazamento (0,980). O controle sem vazamento mantém **96%** do ganho (H3 confirmada): o vazamento de paciente vale ≈ +0,4 p.p.
  3. **O que explica é a coorte:** na coorte de desenvolvimento, o protocolo correto já tem 0,981 de acurácia (validação da 5.3); na coorte do teste oficial, 0,888. A redivisão aleatória tira essa coorte do teste (só 10–12% do novo teste vem dela) e põe ~480 imagens dela no treino. **Os 96–99% medem o desempenho dentro da coorte de desenvolvimento.**
  4. **A coorte do teste oficial é aprendível:** com parte dela no treino, as imagens dela que ficaram no teste do controle (outros pacientes) têm 0,949 de acurácia. A especificidade baixa da 5.4 vem da mudança de coorte (T29), não de imagens intrinsecamente difíceis.
  5. **No RSNA (H2):**
     - seleção pelo teste **piora** (−0,008; p Holm < 0,001; AP 0,822): otimismo da seleção que não transfere;
     - augmentation antes empata (+0,002; p 0,19);
     - divisão por imagem **melhora** (+0,016; p Holm < 0,001), contrariando H2. O controle mostra que o ganho é da **mistura das coortes**: +0,019 sobre o correto (p < 10⁻³⁰), e **+0,003 sobre a `por_imagem`** (p 0,005). H4 ("não difere da `por_imagem`") fica formalmente refutada, na direção de "sem vazamento generaliza igual ou melhor".
  6. **Treinar com as duas coortes** transfere para adultos tanto quanto as remediações da 5.4c (0,940 × 0,939): diversidade de aquisição reduz a dependência dos atalhos de enquadramento.
  7. **Viés-variância:** o vazamento muda o viés da **estimativa**, não a variância do modelo. O desvio-padrão da acurácia entre sementes é 0,003–0,010 nas variantes e 0,015 no protocolo correto: as diferenças entre sementes aparecem na coorte nova (T28).
- **Decisões D5.51–D5.56:**
  - resultado relatado continua o do protocolo correto (0,888; AUC 0,974);
  - 5.7b criada para separar vazamento e mistura de coortes;
  - referência e ferramenta não mudam;
  - recomendação para versão futura: treinar com as duas coortes e com o augmentation da 5.4c, avaliando num conjunto externo novo (T32);
  - mensagem da contribuição 6 (imagens) revista.
- **Para a Discussão:**
  - a diferença entre este trabalho e a literatura do Kermany é, em sua maior parte, uma diferença de **pergunta**: desempenho dentro da coorte de desenvolvimento (redivisão) × desempenho numa coorte nova (teste oficial);
  - o vazamento de paciente, foco habitual das críticas, contribui pouco neste conjunto. O mecanismo é diferente do tabular, onde as duplicatas inflavam 17–19 p.p. (§2.16);
  - "vazamento não generaliza" vale para a seleção pelo teste, não para toda redivisão: misturar coortes no treino ajuda a generalizar, mas destrói o teste independente.
- **Ressalvas:**
  - uma arquitetura (EfficientNet-B0);
  - o teste do RSNA já foi consultado na 5.6; aqui ele só compara protocolos, sem escolher modelo (T32);
  - o subconjunto do teste oficial no teste do controle é pequeno (n = 78);
  - "coorte" é inferida pela origem dos arquivos (numeração de pacientes independente no teste; T7).

**Texto para Métodos (rascunho):** "Para medir o efeito dos protocolos de avaliação usados na literatura, o mesmo modelo foi treinado sob três práticas com vazamento — divisão aleatória por imagem, escolha da época pelo conjunto de teste e aumento de dados antes da divisão — e avaliado no próprio teste de cada variante, no subconjunto sem paciente compartilhado com o treino, por coorte de origem e no conjunto externo do RSNA. Um controle adicional, pré-registrado, combinou as coortes como a divisão aleatória, mas agrupou a divisão por paciente, para separar o efeito do vazamento de paciente do efeito da mistura de coortes."

**Texto para Resultados (rascunho):** "Sob as práticas da literatura, a acurácia no próprio teste subiu de 0,888 para 0,975–0,976, na faixa dos valores publicados. O controle sem vazamento de paciente manteve 96% desse aumento (0,972), e o protocolo correto atingiu 0,981 na coorte de desenvolvimento: a diferença em relação à literatura decorre principalmente de avaliar em uma coorte nova, e não da sobreposição de pacientes. No RSNA, a escolha da época pelo teste reduziu a AUC (−0,008; p < 0,001), enquanto o treino com as duas coortes a aumentou (+0,019; p < 0,001), com ou sem vazamento."

### 2.32 Síntese da Fase 5 (visão) para o artigo (Etapa 5.8)
Consolidação sem treinos novos: o que a Fase 5 estabeleceu, em ordem de importância para o artigo.

- **Protocolo:**
  - divisão por paciente (grupos = paciente ∪ SHA-256 ∪ pHash idêntico); teste oficial do Kermany lido **uma vez** (5.4);
  - escolhas só na validação: rede inteira em dois estágios, sem realce de contraste (5.2); EfficientNet-B0 pela regra de 1 EP (5.3);
  - temperatura, limiares e análises congelados antes do teste; IC por bootstrap de pacientes;
  - **todos** os experimentos posteriores (5.4b, 5.4c, 5.5, 5.6, 5.7, 5.7b) com critérios ou hipóteses gravados com data e hora antes dos treinos.
  - Custo: 65 execuções de treino (63 novas) numa RTX 3050 de 4 GB.
- **Números principais (EfficientNet-B0, conjunto de 3 sementes):**

| avaliação | AUC | sens. | esp. | acurácia | observação |
|---|---|---|---|---|---|
| validação do Kermany (coorte de desenvolvimento) | 0,999 | 0,978 | 0,990 | 0,981 | no teto: não ordena arquiteturas nem remediações |
| **teste oficial do Kermany (coorte nova)** | **0,974** | **0,992** | **0,714** | **0,888** | avaliação única pré-registrada |
| RSNA, zero-shot (adultos) | 0,922 | — | — | — | 0,86 dentro de AP e de PA |
| RSNA, ajuste fino equilibrado (5.6) | 0,980 | 0,907 | 0,945 | — | com vazamento de paciente (T11); 0,967 nas imagens limpas (5.9a) |
| **módulo adulto, teste novo do RSNA (5.9c)** | **0,976** | **0,902** | **0,952** | — | pacientes reais, teste nunca lido; aprovado e na ferramenta |
| metade B do teste oficial, com adaptação local (5.9b) | 0,988 | 0,985 | 0,855 | 0,936 | metas atingidas; módulo pediátrico da ferramenta |
| redivisão do Kermany (prática da literatura) | 0,998 | 0,974 | 0,982 | 0,976 | 96% do ganho sem vazamento de paciente (5.7b) |

- **Cinco mensagens:**
  1. **Os números menores que os da literatura respondem a outra pergunta.** Redividir o Kermany mede o desempenho dentro da coorte de desenvolvimento (0,98 também no protocolo correto); o teste oficial mede uma coorte nova (0,888). O vazamento de paciente vale ≈ 0,4 p.p.; escolher época e limiar pelo teste, ≈ 5 p.p. (§2.31).
  2. **A validação interna é cega aos problemas que importam.** AUC 0,998–0,999 em todas as arquiteturas e remediações. Só intervenções (5.4–5.4c) e validação externa (5.6) revelaram a ordem real das arquiteturas (T27), o valor das remediações e a dependência da incidência (T25).
  3. **Os atalhos vêm encadeados e foram demonstrados por intervenção:** compressão JPEG (neutralizada pelo cache por área), proporção da imagem (T29: especificidade 0,99 → 0,55 sob recorte), bordas lisas (T30: 0,25 com faixas cinza) e incidência AP em adultos (T25: especificidade 0,148 em AP). As remediações cortaram a dependência geométrica pela metade, removeram a das bordas e melhoraram o RSNA (+0,009 a +0,018), sem passar no critério pré-registrado.
  4. **Explicação plausível não é decisão correta.** O Grad-CAM passa no teste de sanidade, mas mostra evidência pulmonar também quando a decisão foi causada por faixas fora dos pulmões (T31) e, sem ajuste ao domínio, localiza opacidades pior que um mapa que só sabe onde elas costumam estar (0,29 × 0,58; 0,76 após o ajuste).
  5. **Resultados negativos pré-registrados foram relatados como estão:** 5.4b e 5.4c reprovadas em C1; H2 refutada para a redivisão; H4 formalmente refutada. Nenhuma regra foi rediscutida depois do resultado.
- **Metas do plano (teste oficial):**
  - AUC 0,974 (meta ≥ 0,95) ✓; sensibilidade 0,992 (≥ 0,95) ✓;
  - acurácia 0,888 (≥ 0,90) ✗ e especificidade 0,714 (mínimo 0,80) ✗, explicadas pelo atalho geométrico e pela mudança de coorte (T29, T33);
  - Grad-CAM: teste de randomização aprovado ✓.
- **Consequências para a ferramenta (Fase 7):**
  - **[revisto na 5.9]** dois módulos com roteamento pela idade: pediátrico (`coorte_54c`, 5.9b) e adulto (5.9c); 6–17 anos fora do uso validado; aviso de incidência AP só no pediátrico (T25);
  - conjunto das 3 sementes com o desacordo entre elas como aviso de incerteza (erro de 47% com desacordo × 9% com acordo);
  - aviso de fora da distribuição para proporção e bordas lisas fora da faixa das normais do treino (T29/T30);
  - Grad-CAM com legenda fixa ("onde a rede encontrou evidência; não confirma diagnóstico nem motivo") e mapa nulo explicado (T31);
  - probabilidade calibrada pela temperatura da validação, válida para a população de validação.
- **Trabalho futuro registrado:**
  - ~~treinar com as duas coortes do Kermany e o augmentation da 5.4c~~ **feito na 5.9b** (metade A + augmentation da 5.4c); teste pediátrico externo novo: VinDr-PCXR (§2.35);
  - ~~módulo adulto com dados que tenham ID de paciente~~ **feito na 5.9c** (mapeamento RSNA → NIH ChestX-ray14);
  - máscara de pulmão para auditar marcadores e dispositivos.
- **Subetapas criadas durante a fase:** 5.4b e 5.4c (remediações do atalho geométrico e das bordas), 5.7b (controle das coortes), 5.8 (esta consolidação) e, a pedido do discente, 5.9a–5.9c (pacientes reais do RSNA, adaptação à coorte e módulo adulto; §2.33–2.35).

### 2.33 Integração RSNA ↔ NIH: pacientes reais e um teste adulto nunca lido (Etapa 5.9a)
- **Origem:** pedido do discente depois da 5.8 ("é possível atingir as metas?"; "por que só pediátrico?"; "como corrigir o teste do RSNA consultado?"). Material baixado pelo discente da página do desafio da RSNA (2026-11-30): mapeamento RSNA → NIH ChestX-ray14, anotações completas e adjudicadas das 30.000 imagens, DICOMs.
- **Artefatos:** notebook `13c_img_rsna_nih_integracao.ipynb` (7 verificações); `src/tcc_diag/vision/rsna_nih.py`; `scripts/ingest_rsna_nih.py`; `data/interim/rsna_nih.csv`, `data/interim/splits/rsna_v2_splits.csv`; tabela `13c_t11_auditoria.csv`; figura `13c_rsna_nih.png`; `13c_rsna_nih_ingestao.json` (SHA-256 dos arquivos), `13c_rsna_nih_resumo.json`.
- **Conferências:** o rótulo do grupo `Calculated` reproduz 100% das classes e do nº de caixas do Kaggle nas 26.684 imagens; 200/200 imagens com pixels idênticos; 3.000 imagens novas rotuladas, todas legíveis; 316 sem rótulo final (excluídas pelos organizadores).
- **Pacientes reais:** 30.000 imagens de **12.274 pacientes** (2,4 imagens/paciente; até 75). Pacientes com mais de 5 imagens têm 40% de opacidades; com 1 imagem, 7,6%.
- **T11 medida:** **36,5%** do teste antigo tinha o paciente no `ft_train` equilibrado (65% no `ft_train` inteiro). Nas imagens limpas, o ajuste fino da 5.6 fica em **0,967** (AP 0,976; PA 0,952), contra 0,987 nas com vazamento; o controle sem ajuste também muda entre os subconjuntos (0,895 × 0,910), então parte da diferença é perfil de casos.
- **Divisão v2:** `teste_novo` = 3.000 imagens nunca lidas (2.356 pacientes; adultos: 1.003 opacidades e 894 normais); 9.281 imagens antigas dos mesmos pacientes excluídas; treino/validação por paciente (`StratifiedGroupKFold`, 7 partes); subconjuntos equilibrados por incidência, só adultos (treino 3.420; validação 560). O teste antigo da 4.2 vira dado de seleção.
- **Decisões D5.57–D5.59.**

### 2.34 Adaptação à coorte do teste oficial do Kermany (Etapa 5.9b)
- **Artefatos:** notebook `13d_img_adaptacao_coorte.ipynb` (7 verificações); `src/tcc_diag/vision/adaptation.py`; `scripts/run_xray_59.py --etapa 5.9b`; pré-registro `13d_criterios_adaptacao.json` (09:54:58, antes dos treinos); pontos de operação e escolha `13d_pontos_operacao.json` (10:39:40); leitura única `13d_teste_manifesto.json` (10:39:40–10:43:27); tabelas `13d_b_resultados.csv`, `13d_b_resultados_limiar_secundario.csv`, `13d_b_comparacoes.csv`, `13d_rsna_teste_novo.csv`, predições `13d_*_predicoes.csv`; figura `13d_adaptacao.png`.
- **Método:** teste oficial dividido por paciente em A (234 + 78 de validação) e B (312 imagens, 213 pacientes em 212 grupos de paciente; o agrupamento junta pacientes com imagens duplicadas. A tabela do notebook 13d chama de "pacientes" a contagem de grupos). Braços: referência; referência + limiar de A (maior limiar com sensibilidade ≥ 0,95); remediação 5.4c (nunca adaptada); `coorte` (desenvolvimento + A); `coorte_54c` (+ augmentation da 5.4c), 3 sementes. Escolha para a ferramenta pelo **RSNA de seleção** (v2 treino + validação, adultos), não pelo teste.
- **Resultados em B (conjunto de 3 sementes, IC por paciente):**

| braço | limiar | AUC | sens | esp | acurácia | metas |
|---|---|---|---|---|---|---|
| referência (5.3) | margem 0 | 0,965 | 0,995 | 0,667 | 0,872 | ✗ |
| referência + limiar de A | 5,46 | 0,965 | 0,969 | 0,838 | 0,920 | ✓ |
| remediação 5.4c | margem 0 / limiar de A | 0,978 | 0,995 / 0,959 | 0,709 / 0,940 | 0,888 / 0,952 | ✗ / ✓ |
| adaptação (coorte) | margem 0 | 0,984 | 0,990 | 0,795 | 0,917 | ✗ |
| **adaptação + aug. 5.4c (escolhido)** | **margem 0** | **0,988** | **0,985** | **0,855 (0,788–0,916)** | **0,936** | **✓** |

- **Achados:**
  1. **A especificidade baixa é viés de domínio corrigível com dados locais:** só o limiar escolhido em A já atinge as metas; retreinar com A e com o augmentation de enquadramento atinge com margem maior e melhor calibração (ECE 0,124 → 0,066).
  2. A remediação 5.4c, lida pela primeira vez, ordena melhor que a referência (AUC 0,978 × 0,965; p Holm 0,02), mas precisa do limiar local.
  3. Escolhido × referência: ΔAUC +0,023 (p Holm 0,006); McNemar 22 × 2 (p Holm < 0,001).
  4. **Teste novo do RSNA (resolve T32 para as comparações):** remediação 5.4c 0,941 e `coorte_54c` 0,940 > referência 0,920, também dentro de AP e PA; a adaptação pediátrica sozinha não ajuda adultos (0,925); **todos continuam detectores de incidência** (AP × PA nas normais 0,93–0,96).
- **Decisões D5.60–D5.64:** o módulo pediátrico da ferramenta passa a usar `coorte_54c` (margem 0, T 1,575); **o resultado principal do artigo continua o da 5.4** (sem adaptação); B é relatado como "com adaptação local"; o *model card* declara que A (metade do teste oficial) está no treino.
- **Ressalvas:** B tem 312 imagens e fez parte do teste lido na 5.4 (releitura para a referência); IC da especificidade do escolhido toca 0,80.

### 2.35 Módulo adulto com pacientes reais (Etapa 5.9c)
- **Artefatos:** notebook `13e_img_modulo_adulto.ipynb` (6 verificações); `src/tcc_diag/vision/adult.py`; `scripts/run_xray_59.py --etapa 5.9c`; pré-registro `13e_criterios_adulto.json` (10:53:50); ponto de operação `13e_ponto_operacao.json` (11:08:14; T 1,601); leitura única `13e_teste_manifesto.json` (11:08:14–11:09:11); tabelas `13e_teste_novo_resultados.csv`, `13e_criterios_resultado.csv`, `13e_gradcam_caixas.csv`, `13e_teste_novo_predicoes.csv`; figura `13e_modulo_adulto.png`.
- **Método:** divisão v2 por paciente; adultos; treino (3.420) e validação (560) equilibrados por incidência; EfficientNet-B0 do ImageNet, protocolo da 5.3, 3 sementes; margem 0; teste novo (1.897 imagens adultas da tarefa principal) lido uma vez; IC por bootstrap de pacientes. Critérios C1–C5 fixados antes.
- **Resultados (aprovado em C1–C5):**

| medida | valor (IC 95%) | critério |
|---|---|---|
| AUC geral | **0,976 (0,970–0,981)** | ≥ 0,93 ✓ |
| AUC em AP / em PA | 0,976 / 0,974 | ≥ 0,90 ✓ |
| sensibilidade / especificidade (margem 0) | 0,902 (0,882–0,920) / 0,952 (0,937–0,966) | ≥ 0,85 ✓ |
| ECE | 0,019 | ≤ 0,05 ✓ |
| AP × PA nas normais | 0,41 (0,36–0,46) | 0,35–0,65 ✓ |

- **Achados:** validação = teste (0,976), sem otimismo; o pediátrico sem ajuste fica em 0,920 no mesmo teste; melhor que a 5.6 limpa (0,967), sobretudo em PA (0,974 × 0,952); **"não normais": 61% acima do limiar** (alvo oficial AUC 0,870) → o módulo detecta "anormal", não só pneumonia; menores de 18 do RSNA (n = 135): 0,958, sem autorizar uso pediátrico; Grad-CAM: *pointing game* 0,65 × 0,47 do mapa médio das caixas (uniforme 0,09), pior em PA.
- **Decisões D5.65–D5.69:** o módulo adulto entra na ferramenta; roteamento pela **idade** (< 18 → pediátrico; ≥ 18 → adulto; 6–17 anos fora do uso validado, com aviso); aviso de "opacidade compatível com pneumonia ou outra anormalidade"; Grad-CAM com a legenda fixa.
- **Trabalho futuro (datasets avaliados, não baixados):**
  - **VinDr-PCXR** (PhysioNet; crianças < 10 anos; 9.125 exames; acesso restrito, só termo de uso): o teste pediátrico independente que falta ao módulo pediátrico. Recomendado pedir acesso; conferir a lista de rótulos antes de baixar;
  - **VinDr-CXR** (PhysioNet; adultos; rótulo "Pneumonia" por radiologistas; acesso credenciado com CITI): validação externa adulta de outro país, opcional. A versão da competição do Kaggle (206 GB, https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection/) **não** tem rótulo de pneumonia e não serve.
  - **Dois módulos confirmados pelo discente** (2026-11-30, D5.70): nenhum modelo funcionou nas duas populações, e cada módulo só foi validado na própria.

**Roteiro de obtenção (registrado em 2026-11-30, a pedido do discente):**
1. Conta no PhysioNet: https://physionet.org/register/
2. **VinDr-PCXR** (acesso restrito): página https://physionet.org/content/vindr-pcxr/1.0.0/ → seção *Files* → assinar o termo de uso (*data use agreement*); a liberação é imediata após a assinatura.
3. **VinDr-CXR** (acesso credenciado, opcional): página https://physionet.org/content/vindr-cxr/1.0.0/
   - curso CITI *Data or Specimens Only Research* (instruções: https://physionet.org/about/citi-course/; cadastro em https://www.citiprogram.org/, afiliação "Massachusetts Institute of Technology Affiliates");
   - enviar o certificado em https://physionet.org/settings/training/;
   - pedir o credenciamento em https://physionet.org/settings/credentialing/ (informar o orientador como referência; a análise pode levar dias ou semanas);
   - depois, assinar o termo de uso na seção *Files* da página.
4. **Ordem de download:** primeiro só os CSVs de rótulos (`image_labels_*.csv`, `annotations_*.csv`); conferir se existe o rótulo de pneumonia e quantos casos há; só então baixar os DICOMs, começando pelo **teste**.
5. **Destino:** `data/raw/vindr-pcxr/` e `data/raw/vindr-cxr/` (fora do git, como todo `data/`). Os termos de uso proíbem redistribuir os dados e tentar reidentificar pacientes.
6. **Uso planejado:** VinDr-PCXR como **teste pediátrico externo** do módulo pediátrico (lido uma vez, com critérios pré-registrados); VinDr-CXR como validação externa adulta do módulo adulto. Nenhum dos dois entra no treino antes da avaliação externa.

**Acesso ao VinDr-PCXR (2026-11-30):**
- **Termo de uso assinado pelo discente** em 2026-11-30: *PhysioNet Restricted Health Data Use Agreement 1.5.0*, em https://physionet.org/sign-dua/vindr-pcxr/1.0.0/ (página do conjunto: https://physionet.org/content/vindr-pcxr/1.0.0/). Obrigações que afetam o projeto:
  - não tentar identificar pessoas ou instituições, nem divulgar dados que permitam isso (itens 1, 2 e 5; achado suspeito → avisar PHI-report@physionet.org);
  - não compartilhar o acesso com ninguém e manter os dados seguros (itens 3 e 4) → os dados ficam só em `data/` (fora do git);
  - usar os dados só em pesquisa científica lícita (item 6);
  - **item 7: o código associado a publicações que usem estes dados deve ir para um repositório aberto à comunidade.** O repositório do TCC (sem a pasta `data/`) precisa ser público quando o artigo/TCC for publicado;
  - ao publicar, citar o conjunto e o PhysioNet com a citação exata da página (seção *Cite*), além do artigo do conjunto (Pham et al. 2023, *Scientific Data* 10: 240; referência conferida na 8.4, em `REFERENCIAS.md`).
- **Pasta real:** `data/raw/vindr-pcxr/` (nome escolhido pelo discente; substitui `vindr_pcxr` do roteiro). Para o VinDr-CXR, usar `data/raw/vindr-cxr/` pelo mesmo padrão.
- **Arquivos recebidos (só rótulos; nenhuma imagem, nenhuma predição):** `image_labels_train.csv` (SHA-256 4cfdb4ceed98256d…), `image_labels_test.csv` (437a335a34836e2a…), `annotations_train.csv` (0488d0eda18c7a08…), `annotations_test.csv` (404def2a6167185a…). Os hashes completos serão conferidos contra o `SHA256SUMS.txt` oficial na 5.9d.
- **Primeira conferência dos rótulos:**
  - treino 7.728 e teste 1.397 imagens, **0 em comum**; um radiologista por imagem (R1–R6): rótulo de **leitura única**, mais ruidoso que o teste adjudicado do RSNA;
  - 15 diagnósticos por imagem (`image_labels`) + achados com caixas (`annotations`, 36 tipos; "Consolidation" em 39 imagens do teste);
  - **teste:** sem achados ("No finding") 907; **Pneumonia 89; Broncopneumonia 84; qualquer pneumonia 170** (139 só com pneumonia); bronquite 174; bronquiolite 90; outras doenças 77; 10 sem rótulo;
  - treino: sem achados 5.143; qualquer pneumonia 920;
  - pneumonia e "No finding" nunca aparecem juntos;
  - o CSV não traz ID de paciente nem idade: ambos devem ser lidos do cabeçalho DICOM.
- **Implicações para a 5.9d (ainda a pré-registrar):**
  - positivo proposto = Pneumonia ∪ Broncopneumonia ∪ Pleuropneumonia; negativo = só "No finding"; bronquite, bronquiolite e outras doenças analisadas à parte, como os "não normais" do RSNA (a pneumonia viral do Kermany pode se sobrepor à bronquiolite);
  - prevalência de pneumonia no teste ≈ 16% (170 / 1.077 do recorte), contra 62% no teste do Kermany: o VPP vai cair; AUC, sensibilidade e especificidade são as métricas comparáveis;
  - o Kermany é de 1–5 anos e o VinDr-PCXR de < 10 anos: estratificar pela idade do DICOM;
  - **baixar só os DICOMs do teste** (1.397) com `scripts/download_vindr_pcxr.py` (SHA-256 oficial, senha digitada no terminal do discente). O treino fica para uma eventual adaptação, depois da leitura do teste.
- **Descoberta no download (2026-11-30):** o PhysioNet só aceita o login HTTP Basic de clientes no estilo wget (o método documentado na seção *Files*). Com o User-Agent padrão do Python `requests` ou do `curl`, responde 403 sem pedir senha; com `Wget/...`, responde 401 e aceita o login. As duas primeiras tentativas do discente falharam por isso, e o script passou a se identificar como cliente wget e a separar 401 (usuário/senha) de 403 (sem termo assinado).
  - Na terceira tentativa o login funcionou; o servidor devolveu um **502 (Bad Gateway)** passageiro depois de 845 arquivos (~3,3 GB). O script passou a repetir falhas passageiras (429/5xx, conexão) com espera crescente e a retomar pulando os arquivos já baixados com hash correto.
- **Download concluído (2026-11-30):** 1.397 DICOMs do teste (5,65 GB) em `data/raw/vindr-pcxr/test/`, todos conferidos pelo SHA-256 oficial (`SHA256SUMS.txt`: 9.130 entradas = 5 na raiz + 1.397 teste + 7.728 treino); os 4 CSVs batem com os hashes oficiais; 1 DICOM por rótulo, sem sobras.
- **Cabeçalhos DICOM (lidos sem pixels, antes de qualquer predição):**
  - **sem ID de paciente, sem incidência (AP/PA), sem fabricante**: o bootstrap terá de ser por imagem, e a análise por incidência da 5.6/5.9 não é possível;
  - idade presente em 1.338 de 1.397 (59 vazias); sexo M 796, F 585, O 16;
  - **1.337 imagens em MONOCHROME1** (tons invertidos: osso escuro) e 60 em MONOCHROME2; 12 bits na maioria (8, 10 e 14 bits em 25); tamanhos de 619 a 3.072 px; compressão com perdas declarada. **O pré-processamento precisa aplicar a janela do cabeçalho e inverter as MONOCHROME1** antes do mesmo cache da 4.3; sem isso o modelo veria negativos;
  - por faixa de idade (pneumonia / sem achados): < 1 ano 75 / 319; **1–5 anos 71 / 464** (faixa do Kermany); 6–10 anos 3 / 86; > 10 anos 0 / 12 (idade máxima 51, provável erro de cadastro); sem idade 21 / 26.


**Texto para Métodos (rascunho):** "Para o módulo adulto, as imagens do RSNA foram ligadas ao conjunto NIH ChestX-ray14 pelo mapeamento oficial, o que forneceu o identificador real de 12.274 pacientes. As divisões foram refeitas por paciente, e as 3.000 imagens da fase final da competição, lidas por três radiologistas com adjudicação e nunca usadas no desenvolvimento, formaram o teste. Imagens de pacientes do teste foram excluídas do treino. Os critérios de aceitação foram registrados antes do treino e o teste foi lido uma única vez."

**Texto para Resultados (rascunho):** "No teste independente, o módulo adulto obteve AUC de 0,976 (IC 95% 0,970–0,981), com 0,976 e 0,974 dentro das incidências AP e PA, sensibilidade de 0,902, especificidade de 0,952 e erro de calibração de 0,019, sem dependência da incidência entre as radiografias normais. No módulo pediátrico, uma adaptação local com metade do teste oficial elevou a especificidade na outra metade de 0,667 para 0,855 (acurácia 0,936), atingindo as metas do protocolo; o resultado sem adaptação (0,714 e 0,888 no teste inteiro) permanece como a estimativa de generalização para uma coorte nova."

### 2.36 Teste pediátrico externo no VinDr-PCXR (Etapa 5.9d)
- **Pergunta:** o módulo pediátrico (`coorte_54c`) funciona em crianças de outro país e hospital, com rótulos de radiologistas? Até aqui só tinha sido testado no próprio Kermany.
- **Dados:** teste oficial do VinDr-PCXR (1.397 imagens; um radiologista por imagem); positivo = Pneumonia ∪ Broncopneumonia ∪ Pleuropneumonia (170), negativo = "No finding" (903 com idade < 18 ou ausente; 4 imagens ≥ 18 excluídas). Faixas: < 1 ano 75 / 319; 1–5 anos 71 / 464; 6–17 anos 3 / 94; sem idade 21 / 26.
- **Pré-processamento (pré-registrado):** decodificadores `pylibjpeg` (JPEG Lossless e JPEG 2000; 370 arquivos) adicionados ao projeto; LUT de modalidade → janela pelos **percentis 0,5–99,5** (principal) → inversão das MONOCHROME1 → cache 256 px da 4.3. A janela do cabeçalho cobre toda a faixa de bits em 1.389 das 1.397 imagens (imagem "lavada": desvio dos tons 42 × 57 no Kermany) e ficou como análise de sensibilidade. A escolha foi feita numa amostra de 120 imagens **sem rótulos nem predições**.
- **Ordem:** critérios às 20:42:15 → cache → leitura única 20:44:17–20:49:06 (`13f_teste_manifesto.json`, SHA-256 das predições). Nada foi ajustado no VinDr (margem 0, T 1,575 da 5.9b).
- **Termo de uso:** a tabela de predições por imagem (`reports/tables/13f_vindr_predicoes.csv`: ID, rótulo, idade, sexo) fica **fora do git** (`.gitignore`); só resultados agregados e o SHA-256 das predições são versionados. A figura do Grad-CAM mostra 6 radiografias reduzidas e sem identificação; conferir com o orientador se elas podem ir para o artigo.
- **Resultado principal — REPROVADO pela regra pré-registrada:**
  - `coorte_54c`: AUC **0,698** (IC 0,652–0,742); na margem 0, sensibilidade **0,088** (0,048–0,132) e especificidade 0,989; acurácia 0,846 ≈ fração de normais (0,842);
  - referência 5.3 0,681, remediação 5.4c 0,695: nenhuma diferença com o principal (DeLong, p Holm ≥ 0,58);
  - módulo adulto 0,677, com o erro oposto (sensibilidade 0,865, especificidade 0,290);
  - janela do cabeçalho: mesmo quadro (principal 0,657);
  - não é só o limiar: com sensibilidade 0,85 (descritivo), a especificidade seria 0,361;
  - por idade: < 1 ano 0,622; **1–5 anos (faixa do Kermany) 0,668**, sensibilidade 0,042;
  - bronquiolite, bronquite e outras doenças: 0–2,5% acima do limiar (o módulo também não as confunde com pneumonia; ele quase não sinaliza nada).
- **Grad-CAM × caixas dos radiologistas** (162 pneumonias com caixa de consolidação, opacidade ou infiltrado): *pointing game* **0,000** contra 0,053 do acaso e 0,549 do mapa médio das caixas; energia na caixa 0,022. Em **72%** das imagens o pico do mapa está no terço inferior (**abdome**) e em 35% junto à borda; só 4% dos mapas são vazios. O módulo não olha para as lesões neste domínio.
- **Exploratório (não pré-registrado):** a proporção da imagem quase não separa as classes no VinDr (AUC 0,539) e acompanha pouco a margem (Spearman 0,14–0,17): o atalho de proporção (T29) não explica a queda. Hipótese mais provável: mudança de enquadramento e aparência (abdome no campo, outro equipamento e outra exportação).
- **Decisões D5.71–D5.75:** pré-registro e janela; reprovação; aviso na interface e no *model card* (validado só na população do Kermany e reprovado num teste externo); Grad-CAM fora das lesões; nenhuma correção nesta etapa, opções para o gate (adaptação com o treino do VinDr, recorte do campo pulmonar, ou restringir o uso declarado).
- **Mensagem para o artigo:** é o resultado de generalização mais importante do trabalho. Os ganhos obtidos contra os atalhos do Kermany (5.4c) e a adaptação local (5.9b) não transferem: no hospital novo, todos os modelos derivados do Kermany caem para AUC ≈ 0,70 e se apoiam no abdome. Confirma Zech et al. (2018) e Geirhos et al. (2020) num cenário pediátrico e com teste pré-registrado. Também mostra o valor do Grad-CAM como **ferramenta de auditoria** (não de confirmação diagnóstica).
- **Escolha do discente (2026-11-30, D5.76):** opção 1 — adaptação com o treino do VinDr (etapa 5.9e). Desenho a congelar na fase de preparo: divisão do treino oficial por imagem (85/15, estratificada; 5.196 imagens de treino com 788 pneumonias e 867 de validação com 132, antes do filtro de idade); braços `vindr` e `kermany_vindr`; limiar com sensibilidade ≥ 0,90 na validação do VinDr; substituição na ferramenta só se aprovado no VinDr **e** com AUC ≥ 0,95 na metade B do Kermany. O resultado da 5.9d continua sendo o de generalização.

**Texto para Resultados (rascunho):** "No teste externo do VinDr-PCXR (1.073 radiografias pediátricas de um hospital do Vietnã, 170 com pneumonia), lido uma única vez com critérios definidos antes, o módulo pediátrico obteve AUC de 0,698 (IC 95% 0,652–0,742), com sensibilidade de 0,088 e especificidade de 0,989 no limiar fixado no desenvolvimento, sendo reprovado. Os demais modelos treinados no conjunto de Kermany tiveram desempenho semelhante (AUC 0,68–0,70). Nos mapas de Grad-CAM, o ponto de maior evidência não coincidiu com nenhuma das lesões marcadas pelos radiologistas (0 de 162) e estava no abdome em 72% dos casos."

### 2.37 Adaptação do módulo pediátrico ao VinDr-PCXR (Etapa 5.9e)
- **Pergunta:** depois da reprovação no teste externo (5.9d), quanto uma adaptação com dados do próprio hospital recupera? E o modelo adaptado continua funcionando no Kermany?
- **Execução autônoma:** em 2026-12-01, o discente pediu para monitorar o download e executar a 5.9e sem novo gate, criando as subetapas de qualidade necessárias (D5.77).
- **Download do treino:** 7.728 DICOMs (29 GB), concluído às 06:55 (cerca de 10 arquivos/min, com novas tentativas automáticas). SHA-256 conferido de novo depois: 7.728/7.728 íntegros. O script de download ganhou Ctrl+C interrompível no Windows e o modo `--ate-concluir`.
- **Subetapas de qualidade:**
  - **5.9e.0, reforço do pré-registro antes de qualquer treino:**
    - duplicatas pHash também entre as partes treino e validação (a divisão é por imagem, sem ID de paciente);
    - regra: duplicatas em > 5% do teste → a análise sem elas passa a ser a principal;
    - critérios congelados em 2026-12-01T00:11:40.
  - **5.9e.1, teste de fumaça:** código real ponta a ponta com 1.879 imagens do treino já baixadas (2 épocas, 1 semente, os dois braços; teste não lido). Conferidos: alinhamento das predições de validação, margens recalculadas, temperatura, limiar, escolha, Grad-CAM e pHash (`13g_teste_fumaca.json`).
  - **5.9e.2, preparo (06:59:54):**
    - treino 5.187 imagens (788 pneumonias) e validação 863 (132), após o filtro de idade; 13 imagens com 18 anos ou mais excluídas;
    - 7.487 MONOCHROME1; sintaxes iguais às do teste.
  - **5.9e.3, treino:** 6 modelos em 45 min; parada nas épocas 6–12.
    - AUC de validação: 0,817–0,830 (`vindr`) e 0,823–0,839 (`kermany_vindr`);
    - gap treino × validação: 0,07–0,11 no `vindr` e 0,14–0,16 no `kermany_vindr` (a amostra de treino inclui imagens do Kermany, mais fáceis);
    - a perda de validação sobe depois do melhor ponto: a parada antecipada contém o sobreajuste.
  - **5.9e.4, ponto de operação e leitura:**
    - congelados às 07:56:24: escolhido `kermany_vindr` (AUC de validação 0,843 × 0,837), T 0,907, limiar −2,135;
    - leitura única do teste (07:56:24–07:58:31) e da metade B do Kermany; Grad-CAM nas 162 pneumonias com caixa;
    - pausa de 10 min antes, para a GPU esfriar.
  - **5.9e.5:** notebook 13g com 15/15 verificações.
- **Duplicatas (D5.78):**
  - 101 das 1.073 imagens do teste (9,4%) têm par pHash ≤ 4 no treino → **a análise sem duplicatas (972 imagens, 168 pneumonias) é a principal**;
  - 49 das 863 imagens da validação têm par na parte de treino;
  - os pares não parecem a mesma imagem: nenhum idêntico, sexo coincide em 47,5% (acaso), diferença de idade mediana de 2 anos; só 55% dos pares têm correlação de pixels acima do máximo entre pares aleatórios; na inspeção visual, crianças diferentes com enquadramento parecido;
  - o pHash ≤ 4 marca radiografias apenas parecidas num conjunto homogêneo (como já anotado no glossário); remover essas imagens muda o AUC em só 0,009.
- **Resultado principal (sem duplicatas): `kermany_vindr` PARCIAL:**
  - AUC **0,846** (0,813–0,877) × 0,692 sem adaptação (ΔAUC +0,154; DeLong p < 0,001 com Holm);
  - no limiar congelado: sensibilidade **0,917** (0,872–0,956) e especificidade **0,521** (0,488–0,555), abaixo da meta de 0,70; VPP 0,29; ECE 0,050;
  - braço só VinDr igual (0,843; p = 0,74);
  - com todas as imagens: 0,855, sensibilidade 0,912, especificidade 0,546;
  - margem 0: sensibilidade 0,500 e especificidade 0,922 (por isso o limiar foi refeito no domínio novo);
  - a validação previu bem o teste (sensibilidade 0,90 e especificidade 0,52 na validação).
- **Kermany, metade B:**
  - o adaptado mantém AUC **0,987** (0,971–0,998; `coorte_54c` 0,988): não houve esquecimento;
  - no limiar do VinDr, porém, a especificidade no Kermany cai para 0,675: cada população precisaria do seu ponto de operação;
  - o braço só VinDr cai para 0,845 no Kermany: é a mudança de domínio no sentido inverso.
- **Substituição na ferramenta (regra pré-registrada, D5.80):** **não substitui.** O adaptado não foi aprovado no VinDr; o `coorte_54c` continua, com o aviso da D5.73. Adotar o `kermany_vindr` como "parcial", com limiar por população, exigiria nova decisão do discente e pré-registro.
- **Descritivo (D5.81):**
  - idade: < 1 ano 0,813 (antes 0,622); 1–5 anos 0,848 (antes 0,668);
  - outros diagnósticos acima do limiar: 85% das bronquiolites e 70% das bronquites e das outras doenças, contra 45% das sem achados. No limiar escolhido, o modelo é um detector de radiografia anormal, não específico de pneumonia (como o módulo adulto, D5.68);
  - **Grad-CAM:** *pointing game* **0,420** (antes 0,000; acaso 0,053; mapa médio das caixas 0,549); energia na caixa 0,161 (antes 0,022); pico no abdome em 12% (antes 72%). Com dados do domínio, o modelo largou o atalho do abdome.
- **Termo de uso (D5.82):**
  - figuras com radiografias do VinDr, a divisão com rótulos por imagem e a lista de duplicatas ficam fora do git;
  - a saída de imagem do notebook 13f foi retirada, e o 13g não embute a figura do Grad-CAM;
  - a figura `reports/figures/13f_gradcam_vindr.png` tinha sido publicada no repositório público (commit 2a049aa, da 5.9d); **resolvido em 2026-12-01:** o discente reescreveu o histórico com `git-filter-repo` (PNG apagado de todos os commits; as 2 imagens embutidas retiradas só da versão antiga do notebook 13f) e enviou com `push --force`. Conferido: nenhum dos 43 commits tem a figura ou imagens no notebook 13f; o GitHub e a cópia local estão em `5330054`. Os hashes mudaram: 5.9d 2a049aa → **a7609db**; 5.9e 1f63989 → **000d387**. Cópia de segurança local `../backup_antes_limpeza.bundle` (contém as imagens: manter fora de pastas sincronizadas e apagar quando não for mais necessária). Falta só pedir ao suporte do GitHub a limpeza do cache dos commits antigos.
- **Mensagem para o artigo:**
  - a adaptação local recupera boa parte da queda (0,69 → 0,85) e muda onde o modelo olha (do abdome para os pulmões), sem perder o Kermany;
  - ainda não chega ao nível de uso clínico (especificidade 0,52 na sensibilidade 0,92) e reage a outras doenças respiratórias;
  - com rótulos de um único radiologista por imagem, o teto real do VinDr é desconhecido (hipótese, não testada);
  - o resultado da 5.9d continua sendo o de generalização; este é "com adaptação local".

**Texto para Resultados (rascunho):** "Com adaptação ao hospital do VinDr-PCXR (treino conjunto com o Kermany e 5.187 radiografias do VinDr; limiar escolhido na validação local), o AUC no teste externo subiu de 0,692 para 0,846 (IC 95% 0,813–0,877; DeLong p < 0,001), com sensibilidade de 0,917 e especificidade de 0,521. O modelo foi classificado como parcial pelos critérios pré-registrados e manteve AUC de 0,987 no teste do Kermany. O ponto de maior evidência do Grad-CAM passou a cair na lesão marcada pelo radiologista em 42% das pneumonias (antes, 0%)."

### 2.38 Fase 5 encerrada e consolidação em `src/` (Etapa 6.1)
- **Gate da Fase 5 (2026-12-01, D5.83):** o discente manteve o `coorte_54c` como módulo pediátrico. O `kermany_vindr` entra no artigo como resultado (adaptação local parcial), não na ferramenta: trocar agora seria escolher o modelo depois de ver o teste, e o adaptado exigiria um limiar por população.
- **Levantamento:**
  - boa parte da consolidação já tinha sido feita nas Fases 2–5: 10 módulos tabulares e 19 de visão em `src/tcc_diag/`; o modelo cardíaco já tem artefato, manifesto e *model card*;
  - **cobertura de testes de `src/`: 71%** (meta da Fase 6: 80%); os módulos abaixo de 60% são os orquestradores de experimentos (`gradcam_study`, `rsna_nih`, `adult`, `experiment`, `external`, `remediation`, `ablation`) → etapa 6.3;
  - **funções copiadas nos notebooks:** `savefig` e `fmt` em todos os 33 (já com 2 versões de `savefig`), `born` em 7, `median_params` em 4 (2 versões). As demais funções definidas em notebooks são análises de uma etapa só e ficam onde estão.
  - **lacuna principal:** não havia um caminho único do arquivo enviado até a entrada do modelo. O pré-processamento estava espalhado em 4 scripts de cache e no `XrayDataset`. Para a interface (Fase 7), isso é o risco de *training-serving skew* e *glue code* de Sculley et al. (2015, p. 5).
- **Implementado:**
  - `src/tcc_diag/vision/prepare.py`: `read_image` (JPEG/PNG/DICOM, de bytes ou caminho) → `to_cache` (256 px) → `to_tensor` (224, ImageNet) → `prepare`. Devolve os metadados que a interface vai usar: proporção original (aviso da 7.x) e idade, sexo e incidência do DICOM (roteamento da 7.y). Recusa arquivo vazio, ilegível, pequeno demais ou de um único tom (`InvalidImageError`);
  - **regra do DICOM (D6.1):** até 8 bits → leitor do RSNA (módulo adulto); mais de 8 bits → LUT de modalidade + percentis 0,5–99,5 (janela principal da 5.9d);
  - `evaluation.cache_tensor` passou a usar o `prepare`; `src/tcc_diag/report.py` (estilo, `savefig`, `fmt`, `born`); `tabular.evaluation.median_params` (D6.3).
- **Testes de paridade com o treino:**
  - 60 imagens de cada fonte: Kermany (JPEG), RSNA (DICOM 8 bits), RSNA/NIH (5.8) e VinDr (DICOM 12+ bits);
  - a imagem de 256 px do caminho novo tem de ser **idêntica bit a bit** à do cache do treino, e o tensor, idêntico ao do `XrayDataset` de avaliação.
- **Achado (D6.2):** o teste de paridade **falhou no RSNA**.
  - Os DICOMs do RSNA são JPEG Baseline (compressão com perdas). Com o `pylibjpeg`, instalado na 5.9d para ler o VinDr, o pydicom passou a preferi-lo ao Pillow. Os dois arredondam a decodificação de forma diferente: 20/20 imagens iguais ao cache com o Pillow, 0/20 com o `pylibjpeg`.
  - **Impacto:** nenhum resultado publicado foi afetado (o cache do RSNA é anterior à 5.9d e não foi refeito). A interface, porém, leria os DICOMs do RSNA diferente do treino do módulo adulto.
  - **Tamanho da diferença, em 300 imagens:** no máximo ±1 tom de cinza; margem do módulo adulto com Δ mediano 0,05 e máximo 0,33 (amplitude das margens ≈ 36); 0/300 decisões trocadas.
  - **Correção:** `io.read_rsna` fixa o Pillow para o JPEG com perdas de 8 bits. Depois disso, a paridade passou nas quatro fontes.
- **Decisão D6.3:** os 33 notebooks já executados **não** foram reescritos (são o registro dos resultados, com saídas e horários). Os notebooks novos (Fase 8) importam de `report.py`.
- **Verificação:** 16 testes do `prepare` e 4 dos utilitários; suíte completa com **329 testes**; ruff limpo; cobertura 72%.
- **Mensagem para o artigo (Métodos/engenharia):** um teste de paridade entre o caminho de treino e o de uso encontrou uma divergência causada só por uma dependência nova (o decodificador JPEG), sem nenhuma mudança no código do projeto. É um exemplo concreto do risco descrito por Sculley et al. (2015) e um argumento para testes de paridade bit a bit em ferramentas clínicas.

### 2.39 Artefatos dos módulos de raio-X, *model cards* e índice (Etapa 6.2)
- **O que foi feito:** os dois módulos de raio-X da ferramenta foram empacotados no mesmo padrão do cardíaco (2.5), em `models/xray/pediatrico/` (`coorte_54c`, 5.9b) e `models/xray/adulto/` (5.9c), por `scripts/export_xray_modules.py`:
  - **pesos:** só o `state_dict` de cada semente (42–44), lido com `torch.load(weights_only=True)`, que não executa código do arquivo; fora do git (16 MB cada), regeneráveis dos checkpoints de treino;
  - **`manifest.json`:** SHA-256 dos pesos e dos checkpoints de origem, regra de decisão (margem média das 3 sementes; p = σ(margem/T); alerta se margem ≥ 0), T e o SHA-256 do arquivo congelado de onde ela vem, pré-processamento (D6.1), uso pretendido, avisos, desempenho esperado, equidade e versões;
  - **predições de referência:** 48 imagens fixas do teste de cada módulo (24 por classe), em float32 na CPU;
  - ***model card*** **gerado do manifesto** (`vision/model_card.py`) com os **10 itens** da Tabela 1 de Abgrall et al. (2024, p. 5); um teste exige que o arquivo seja igual ao gerado;
  - **índice `models/manifest.json`** com os 4 módulos da ferramenta (cardíaco completo e reduzido; raio-X pediátrico e adulto) e os SHA-256 de manifestos, cards, predições de referência e pesos (D6.6);
  - `XrayModule` (`vision/artifact.py`): carrega conferindo o SHA-256 de cada arquivo, aplica a regra de decisão e liga o arquivo enviado ao modelo pelo `prepare` da 6.1 (`predict_file`).
- **Conferências do export (todas passaram):**
  - a T recalculada das validações salvas das 3 sementes é igual à congelada na Fase 5 (1,575119 e 1,601433): os checkpoints são os avaliados;
  - pesos regravados idênticos, tensor a tensor, aos dos checkpoints;
  - **paridade com o experimento:** com a mesma precisão mista e o mesmo lote da Fase 5, o artefato reproduz **100%** das margens gravadas da metade B (312) e do teste novo do RSNA (3.000), com diferença ≤ 5·10⁻⁷ (arredondamento do CSV);
  - arquivo JPEG original → `predict_file` dá a mesma margem que o cache (diferença ≤ 1,3·10⁻⁵).
- **Achado 1 — precisão numérica (D6.4):**
  - Na primeira tentativa de paridade (lote 32 em vez de 64), a margem diferiu em até **1/32**: em float16, o passo entre números vizinhos (ULP) é 1/32 para logits entre 32 e 64, e **o tamanho do lote** muda o arredondamento. Com o mesmo lote, a reprodução é exata.
  - Por isso a inferência canônica do artefato é **float32**, que dá o mesmo resultado na CPU e na GPU e não depende do lote (≤ 10⁻⁴).
  - **Custo de trocar a precisão em relação aos números publicados:** margem com Δ máximo 0,43 e mediano 0,05 (amplitude ≈ 45); ΔAUC −2·10⁻⁵ (pediátrico) e +1·10⁻⁴ (adulto); decisões trocadas: 0/312 no pediátrico (também no limiar secundário) e **2/1.897 no adulto**, as duas opacidades com margem entre −0,09 e 0 que passam a ser detectadas (sensibilidade 0,902 → 0,904; especificidade igual). Os números publicados continuam os da Fase 5; o card registra a diferença.
- **Achado 2 — card cardíaco desatualizado (D6.5):**
  - O `model_card.md` cardíaco citava o SHA-256 do artefato da 2.5 (`b703b7ed…`), mas o arquivo e o manifesto são os da 2.5b (`0bc6722f…`). Na 2.5b, o script regravou o artefato (mesmas predições, paridade 10⁻¹²) e o manifesto, mas o card tinha sido escrito pelo notebook 04c, que não foi reexecutado.
  - Corrigido, com nota no próprio card. Novo teste: todo prefixo de SHA-256 citado num card tem de pertencer ao manifesto do mesmo módulo. Os cards de raio-X já nascem gerados do manifesto.
  - É o mesmo risco de duas fontes da verdade que motivou a 6.1 (Sculley et al. 2015, p. 5), agora na documentação.
- **Achado 3 — a Tabela 1 de Abgrall et al. (2024, p. 5) tem 10 itens, não 9.** O 10º, *Feedback & Reporting* (canais de retorno e eventos adversos), foi acrescentado aos cards cardíacos (correção da §2.13).
- **Achado 4 — o `torch.save` grava o nome do arquivo** dentro do zip: os mesmos pesos com outro nome geram outro SHA-256. O export usa nomes fixos (`efficientnet_b0_s<semente>.pt`), e os bytes se repetem a cada execução (teste).
- **Equidade (Abgrall item 7; análise descritiva nova, com as predições já gravadas, sem nenhuma decisão):**
  - **adulto (RSNA teste novo, 1.897):** AUC por sexo F 0,977 × M 0,975; por idade 18–39 0,985, 40–59 0,975, ≥ 60 0,967 (especificidade 0,918, a menor); AP 0,976 × PA 0,974 (sensibilidade em PA 0,881);
  - **pediátrico:** o Kermany não tem sexo nem idade por imagem (equidade não auditável na população de validação); no VinDr (externo) o módulo falha em todos os subgrupos (F 0,689; M 0,696; < 1 ano 0,622; 1–5 anos 0,668).
- **Segurança:** os pesos são lidos com `weights_only=True`; um teste confirma que um arquivo com objeto Python embutido é recusado **mesmo com o SHA-256 certo**.
- **Pendência levada ao gate (D6.7):** como distribuir os pesos, que hoje só existem nesta máquina. Clonar o repositório público não basta para rodar a ferramenta. Opções: anexar ao *release* do GitHub (Kermany CC BY 4.0; verificar as regras do RSNA para o módulo adulto) ou documentar a regeneração pelos scripts de treino (horas de GPU).
- **Verificação:** 24 testes novos (`tests/test_vision_artifact.py`); suíte completa com **353 testes**; cobertura 73%; ruff limpo.
- **Mensagem para o artigo (Métodos/engenharia):** o artefato da ferramenta reproduz bit a bit as predições avaliadas quando se repete a precisão do experimento, e a escolha de float32 para uso foi tomada com o custo medido (ΔAUC ≤ 10⁻⁴; 2 decisões em 2.209). Documentação gerada do manifesto evita que a ficha do modelo e o artefato divirjam, o que aconteceu uma vez no próprio projeto.

### 2.40 Suíte de testes: replay da Fase 5, orquestradores e cobertura (Etapa 6.3)
- **Ponto de partida:** 353 testes, cobertura de 72%. A Fase 5 não tinha teste que conferisse os números publicados nem a ordem do pré-registro (as Fases 1–4 já tinham testes dos resumos dos notebooks). A cobertura baixa estava nos orquestradores (laços de treino e de análise).
- **Lista do plano → onde está testado:**
  - integridade dos dados: `test_data_heart`, `test_data_kermany`, `test_data_rsna`, `test_vindr_download`; divisão v2 do RSNA/NIH refeita dos arquivos brutos (`test_phase5_replay`);
  - vazamento: `test_tabular_preprocessing` (escalonador no fold, rótulos embaralhados), `test_leakage_replication`, `test_vision_leakage`, `test_vision_data` (pacientes disjuntos), `test_vision_59`; novos: metade B fora do treino, pacientes do NIH disjuntos entre treino e validação do adulto;
  - pipelines: `test_tabular_preprocessing`, `test_nested_cv`, `test_heart_final_model`;
  - aditividade do SHAP: `test_explain`;
  - transformações: `test_vision_loader`, `test_vision_data`, `test_vision_prepare`;
  - artefatos: `test_heart_final_model`, `test_vision_artifact`;
  - paridade notebook ↔ `src/`: resumos das Fases 1–4 (testes já existentes) e **replay da Fase 5** (novo, abaixo);
  - ruff: limpo.
- **Replay da Fase 5 (`tests/test_phase5_replay.py`, 34 testes).** O código de `src/` refaz, a partir dos arquivos guardados, cada decisão congelada e cada número publicado:
  - **protocolo:** em 8 etapas (5.4, 5.4b, 5.4c, 5.6, 5.9b–5.9e), critérios → (preparo) → pontos de operação → leitura do teste, pelos horários registrados; o SHA-256 das predições e dos pontos de operação gravado no momento da leitura é igual ao dos arquivos versionados hoje; as verificações internas dos 13 notebooks da Fase 5 estão aprovadas;
  - **números publicados** (diferença ≤ 10⁻¹²): as 9 redes e os 3 conjuntos no teste oficial (5.4; todas as 11 métricas), o RSNA sem ajuste com o IC por bootstrap (5.6), a metade B com os dois limiares e as metas (5.9b), o módulo adulto com os critérios C1–C5 (5.9c), o VinDr (5.9d) e a adaptação (5.9e);
  - **decisões** (execuções locais): escolha da ablação (5.2) e da arquitetura (5.3); temperaturas e limiares congelados (5.4, 5.6, 5.9b, inclusive o limiar recalibrado na metade A, 5.9c e 5.9e); SHA-256 das validações usadas; tabelas de aceitação das remediações (5.4b, 5.4c; ≤ 10⁻⁹, o arredondamento do JSON) e a conclusão "nenhum braço aprovado"; escolha entre `coorte` e `coorte_54c` pelo RSNA de seleção;
  - **Grad-CAM (5.5):** veredito S1 e contagem de mapas nulos por grupo;
  - **divisão v2 (5.8):** refeita a partir dos arquivos brutos do NIH/RSNA, **idêntica** à versionada nas 30.000 imagens (parte, equilíbrio, adulto, paciente), com concordância 1,0 com o Kaggle e nenhum paciente compartilhado entre teste, treino e validação.
- **Orquestradores (`tests/test_vision_orchestration.py`, 14 testes):** o treino é trocado por uma versão falsa que só grava os arquivos de saída, sem GPU:
  - **retomada:** execuções completas são puladas, `force` refaz, e a 5.3 copia as execuções equivalentes da ablação; o projeto foi interrompido com Ctrl+C várias vezes e depende disso;
  - **encanamento dos dados**, com as tabelas reais: as predições de validação gravadas ficam alinhadas aos identificadores certos (paciente no RSNA/NIH, imagem no VinDr), a metade B nunca entra no treino e o treino da 5.9e mistura Kermany e VinDr como registrado.
- **Achados:**
  1. **Função copiada em 3 lugares (D6.8):** a média das validações das sementes, base da temperatura e dos limiares congelados da 5.9b, da 5.9c e da 5.9e, existia em `run_xray_59.py`, `run_vindr_59e.py` e no export da 6.2. Agora é `evaluation.val_ensemble`, com uma checagem nova (as sementes precisam ter a mesma validação). O replay prova que as decisões não mudam.
  2. **A suíte quebrava num clone sem dados (D6.11):** sem `data/`, o primeiro teste que lê o Cleveland dava erro, e o repositório é público. Um gancho em `tests/conftest.py` transforma `FileNotFoundError` de arquivos locais fora do git (`data/`, `models/`, tabelas por imagem do VinDr) em "pulado: dado local ausente: <arquivo>"; qualquer outro erro continua sendo falha. O teste de caminhos contradizia o próprio `TCC_DATA_DIR` (dados fora do projeto, como no Kaggle) e foi corrigido.
- **Resultado:**
  - com os dados locais: **405 testes, todos aprovados, 0 pulados, em 4,5–7,5 min**; cobertura **86%** (era 72%); a meta de 80% fica registrada em `pyproject.toml` (`fail_under = 80`);
  - sem a pasta `data/`: **280 aprovados, 125 pulados com o motivo, 0 falhas, em 41 s**. Quem clonar o repositório confere o pré-registro e os números da 5.4, da 5.6, da 5.9b e da 5.9c sem baixar dado nenhum;
  - **abaixo de 80% (D6.10):** só as rotinas que executam experimentos na GPU (calcular mapas de Grad-CAM, oclusão, contrafactuais, leitura do teste, experimentos de vazamento). Executá-las nos testes exigiria GPU e horas; os **resultados** delas são conferidos pelo replay.
- **Mensagem para o artigo (Métodos/reprodutibilidade):** todas as decisões pré-registradas e todos os números de teste da Fase 5 são refeitos por testes automatizados, a partir dos arquivos versionados e das predições guardadas. A ordem "critérios → pontos de operação → leitura do teste" e a integridade das predições lidas (SHA-256) são conferidas por qualquer pessoa com o repositório, sem os dados. É uma forma verificável de pré-registro, mais forte que a declaração no texto (Sculley et al. 2015, p. 8).

### 2.41 Fase 6 encerrada e camada de serviço (Etapa 7.1)
- **Gate da Fase 6 (2026-12-01):** aprovado pelo discente. **D6.7 decidida** pela recomendação: os pesos vão para um *release* do GitHub no momento da publicação (6 arquivos, ≈ 98 MB, com os manifestos), porque retreinar não reproduz os mesmos pesos e os números publicados só valem para estes arquivos; os termos do RSNA são lidos antes de anexar o módulo adulto.
- **O que foi feito** (`src/tcc_diag/inference/`):
  - `HeartRiskService`: entrada validada → modelo completo ou reduzido (regra da 2.5b) → probabilidade calibrada e faixa → SHAP exato (top-3 + todas as contribuições, com valor legível e sinal) → avisos;
  - `XRayService`: arquivo + idade → módulo pela idade (D5.67) → `prepare` (6.1) → conjunto de 3 redes com o ponto de operação congelado (6.2) → Grad-CAM → avisos;
  - esquemas Pydantic (`schemas.py`), exceções próprias (`errors.py`: entrada inválida, imagem inválida, modelo indisponível) e **textos fixos** num só módulo (`texts.py`), usados pelos serviços e pelos *model cards*.
- **Decisões:**
  - **D7.1 — textos fixos em `inference/texts.py`.** Ao escrever o serviço, encontrei a legenda do Grad-CAM dos *model cards* da 6.2 diferente da decidida na 5.5 (D5.43). Os cards foram regerados com a legenda do módulo de textos, e um teste exige que card e interface tenham o mesmo texto. Outro teste garante que nenhum código interno (D5.43, T31...) aparece no texto para o usuário.
  - **D7.2 — faixa de entrada de cada módulo, medida nas normais do próprio treino** (aviso de fora da distribuição, D5.38):
    - regra: proporção fora dos percentis 1–99 ou, em algum lado, faixa lisa maior que o percentil 99 desse lado (na imagem de 256 px);
    - **pediátrico (`coorte_54c`):** proporção 0,93–1,65; faixas lisas em cima e embaixo nunca vistas nas normais (limite 0), laterais até 6–7%. O PLANO citava 0,93–1,53, que é a faixa do modelo de referência da 5.3; o módulo da ferramenta treinou também com a metade A e com o estiramento de proporção. Usar 1,53 avisaria em imagens que o próprio módulo viu no treino;
    - **adulto:** proporção 1,00–1,00 (o RSNA só tem imagens de 1024 × 1024); bordas até 4–7%;
    - **taxa de aviso na validação de cada módulo:** pediátrico 3,6% das normais e **22% das pneumonias**; adulto 1,8% e 3,6%. Quase todo o aviso nas pneumonias vem da proporção: 21,6% delas são mais largas que 99% das normais do treino, que é o próprio atalho geométrico (T29). Nessas imagens, o positivo pode ter vindo do enquadramento, então o aviso está correto. Mas, por aparecer em 1 de cada 5 positivos, o destaque dele na tela é levado ao gate da 7.2 (Abgrall et al. 2024, p. 4: excesso de alerta gera confiança indevida ou fadiga).
  - **D7.3 — dois níveis de checagem dos dados clínicos** (*action limits*, Sculley et al. 2015, p. 7): valor implausível (por exemplo, PA de 20 mmHg) → erro com mensagem em português, sem estimativa; valor plausível, mas fora do mínimo–máximo do Cleveland (por exemplo, 85 anos) → estimativa com aviso de extrapolação. As categóricas só aceitam os códigos do `heart-disease.names`; a interface mostra os nomes (D3.19).
  - **D7.4 — referência do SHAP em JSON versionado.** O SHAP linear usa da referência só a média de cada coluna pré-processada e a fração de homens. Gravar isso (`models/heart/shap_referencia*.json`, com o SHA-256 do artefato) permite explicar sem os dados de treino, que ficam fora do git. Resultado idêntico ao da Fase 3 (≤ 10⁻¹²); `explain.lr_shap` passou a usar o mesmo código.
  - **D7.5 — Grad-CAM do serviço:** média das massas das redes com mapa não nulo; se as três forem nulas, "nenhuma evidência localizada" (mesma regra da análise da 5.5). O serviço confere que a margem do Grad-CAM é a do artefato (tolerância 0,05) e recusa se não for.
  - **D7.6 — correção da D6.4:** a 6.2 afirmou que o float32 dá "o mesmo resultado na CPU e na GPU". Medido nas 96 predições de referência: diferença de até **0,024 de margem** (mediana 0,006; probabilidade ≤ 0,0012), sem decisão trocada. A escolha do float32 continua válida (18 vezes menos que o float16, que chega a 0,43, e sem depender do lote), mas a frase foi corrigida. As predições de referência valem para a CPU.
  - **D7.7 — sem aviso de incidência AP (T25):** o T25 era o modelo pediátrico aplicado a adultos; com o roteamento pela idade, essa combinação não acontece, e o módulo adulto foi aprovado no critério de incidência (AP × PA nas normais 0,41). Novo aviso: **idade informada diferente da do cabeçalho DICOM** (diferença ≥ 1 ano).
- **Verificação:**
  - o serviço cardíaco reproduz as predições de referência dos 303 pacientes nos dois modelos (≤ 10⁻¹²) e a soma das contribuições é igual ao logit da probabilidade mostrada (≤ 10⁻⁹);
  - o serviço de raio-X reproduz as predições de referência a partir do JPEG original (≤ 10⁻⁴), em **0,17 s por imagem na CPU com o Grad-CAM** (meta do plano: < 5 s);
  - 28 testes novos (`test_inference_heart.py`, `test_inference_xray.py`): erros de entrada com mensagens em português, artefatos ausentes ou adulterados, roteamento, cada aviso, desacordo entre redes, mapa nulo, idade do DICOM;
  - suíte completa: **433 testes**, cobertura 87%; ruff limpo.
- **Mensagem para o artigo (Métodos/ferramenta):** os avisos da interface não são genéricos. Cada um vem de um achado medido (atalho geométrico, bordas lisas, desacordo entre sementes, população validada, reprovação externa) e tem a regra e a taxa de disparo documentadas. O caso do aviso de proporção mostra o limite dessa estratégia: ele dispara em 22% das pneumonias, porque o atalho e a doença estão correlacionados nos dados de treino.

### 2.42 Interface Streamlit (Etapa 7.2)
- **Gate da 7.1 (2026-12-01):** aprovado; sobre o aviso de proporção, o discente pediu a melhor opção pela evidência ("pode seguir suas recomendações").
- **O app** (`app/streamlit_app.py` + `app/pages/`; `streamlit run app/streamlit_app.py`) tem quatro páginas e só exibe. Validação, modelos, explicações e avisos vêm dos serviços da 7.1:
  - **Início:** uso pretendido dos dois módulos (sem fusão), supervisão humana, população validada, privacidade (nada é gravado) e links (Abgrall et al. 2024, Tab. 1);
  - **Raio-X:** arquivo (JPEG/PNG/DICOM) + idade obrigatória (anos e meses) → módulo pela idade, resultado em texto, probabilidade calibrada, concordância das 3 redes, radiografia e mapa de evidência lado a lado com a legenda fixa, alertas em destaque, notas discretas e detalhes técnicos recolhidos;
  - **Risco cardíaco:** formulário em blocos (paciente, repouso, teste ergométrico, exames de imagem opcionais) com as categorias pelo nome (D3.19) e campos em branco no início; resultado com probabilidade, faixa, as 3 maiores contribuições com seta e sentido (D3.8), legenda das contribuições (D3.17) e, recolhido, o gráfico e a tabela de todas as contribuições com as notas da idade e da dor torácica (D3.18);
  - **Sobre os modelos:** as quatro fichas (os `model_card.md` versionados), a validação cruzada do SHAP pelo LIME e as auditorias do Grad-CAM (D3.15, D5.43), com os números lidos dos resumos em `reports/metrics`.
- **Decisão D7.8 — aviso de geometria do pediátrico (gate da 7.1):**
  - **primeira proposta:** destacar o aviso só quando a direção conhecida do atalho aponta para o resultado obtido. Imagem larga e faixas em cima/embaixo empurram para pneumonia; imagem estreita e faixas laterais, para normal (intervenções da 5.4 e da 5.4b);
  - **medição na validação do módulo** (825 imagens, predições reais): o destaque cairia só de 22,1% para 21,9% das pneumonias, porque as pneumonias do Kermany são justamente as imagens largas. Pior: o erro entre as imagens com aviso foi **menor** (0,7%) que entre as sem aviso (2,5%). Onde os dados são parecidos com os do treino, o aviso não marca casos de maior risco; o risco que ele cobre é o de outro hospital, com normais mais largas (o que derrubou a especificidade no teste oficial, 5.4);
  - **decisão:** os alertas em destaque ficam para o que tem erro demonstrado (população validada e reprovação externa, desacordo entre as redes com erro de 47% × 9%, idade fora da faixa ou diferente do DICOM, geometria nunca vista pelo módulo adulto). A geometria fora da faixa no pediátrico vira **nota de qualidade da imagem**, sempre visível, com a direção no texto: "o enquadramento empurra para o resultado obtido" ou "empurraria para o resultado oposto";
  - fundamento: Abgrall et al. (2024, p. 4), excesso de alerta gera confiança indevida ou fadiga; o aviso que aparece em 1 de cada 5 positivos sem marcar maior erro perderia o efeito dos que marcam.
- **Decisão D7.9 — cores (método de visualização do projeto):**
  - contribuições: barras divergentes azul (diminui) × vermelho (aumenta) a partir do zero, ordenadas por tamanho, com dica ao passar o mouse; o par passou no validador de cores (separação para daltonismo ΔE 21; contraste ≥ 3:1), e o sentido também está no texto e no lado da barra;
  - Grad-CAM: rampa de **um só tom** (azul), nunca arco-íris. **Achado ao renderizar:** começar a rampa no azul claro criava uma névoa sobre o pulmão claro e atrapalhava a leitura da radiografia. A rampa passou a começar num azul médio, com a transparência crescendo mais devagar que a evidência; a evidência fraca fica transparente.
- **Ajustes encontrados ao testar a tela:** campos deixados em branco diziam "valor inválido" → agora "campo obrigatório"; a decisão do top-3 é a D3.8 (o código citava D3.9); os nomes das categorias passaram a ser públicos em `tabular.explain` (`CODES`).
- **Verificação:**
  - as 4 páginas abrem sem erro (`AppTest`); o servidor real sobe e responde em ~1 s;
  - formulário cardíaco de ponta a ponta: o paciente 0 do Cleveland dá 38% e "indeterminado", como nas predições de referência; o formulário em branco lista os campos obrigatórios, sem exigir os exames opcionais;
  - 10 testes novos (`tests/test_app.py`); os testes dos avisos de geometria foram refeitos para a D7.8; suíte completa com **448 testes**, cobertura 87%; ruff limpo;
  - **ainda não feito:** envio de arquivo pelo `AppTest`, testes de entradas inválidas na tela e latência ponta a ponta (etapa 7.3); a inspeção visual do gráfico de contribuições fica para o discente ao abrir o app (exportar o gráfico em PNG exigiria mais uma dependência).
- **Mensagem para o artigo (ferramenta/Discussão):** decidir como mostrar um aviso também é uma questão empírica. O aviso de geometria, motivado por um atalho demonstrado, não marcava casos de maior erro na população do próprio treino, porque o atalho e a doença andam juntos ali. Ele foi mantido, mas como nota, e a decisão ficou registrada com os números.

### 2.43 Entradas difíceis, testes de ponta a ponta e latência (Etapa 7.3)
- **Sondagem de entradas difíceis** no serviço de raio-X (formatos e DICOMs que um usuário real pode enviar). Nenhuma escapou como exceção sem tratamento, mas quatro problemas foram corrigidos:
  1. **PNG de 16 bits** (exportação comum de PACS) virava uma imagem toda branca, e a mensagem dizia "imagem sem conteúdo", o que era falso. Agora usa a janela pelos percentis 0,5–99,5, a regra do projeto para imagens de mais de 8 bits (D6.1) (**D7.10**);
  2. **DICOM colorido** (captura secundária, exame digitalizado) era recusado com "formato inesperado (300, 300, 3)". Agora vira cinza pela mesma conversão do JPEG/PNG colorido (o teste confere que DICOM RGB e PNG RGB dão a mesma imagem). **DICOM com vários quadros** é recusado com explicação (**D7.11**);
  3. **mensagens de erro** vazavam texto técnico em inglês (por exemplo, `cannot identify image file <_io.BytesIO object at 0x…>`). Agora são 8 mensagens em português (arquivo vazio, não é imagem, imagem corrompida, DICOM corrompido, DICOM sem imagem, vários quadros, pequena demais, um único tom); o detalhe técnico fica em `.detail` (**D7.12**);
  4. **DICOM de tomografia ou de outra região do corpo** passava como radiografia de tórax. Agora gera um alerta de fora do escopo, o primeiro da lista, quando o cabeçalho indica modalidade que não é radiografia (CR, DX, DR, RG; OT e SC aceitos por serem genéricos) ou região que não é o tórax (**D7.13**).
- O caminho das imagens de 8 bits não mudou: a paridade bit a bit com o treino (6.1) continua passando.
- **Testes de ponta a ponta na tela** (`AppTest`, servidor sem navegador): envio de radiografia → resultado, probabilidade igual à predição de referência, as duas imagens, alertas e notas; arquivo inválido → mensagem em português e nenhum resultado parcial; DICOM de tomografia → alerta de escopo; idade ausente; **modelo ausente** → a página para com a explicação, sem mostrar o formulário (raio-X e cardíaco); limites dos campos numéricos iguais aos limites rígidos do esquema; caminho do modelo reduzido.
- **Latência** (`scripts/measure_latency.py` → `reports/metrics/73_latencia.json`; i5-12500H e RTX 3050 Laptop), do arquivo original ao resultado com Grad-CAM e avisos:

  | | CPU (p95) | GPU (p95) | meta do plano |
  |---|---|---|---|
  | raio-X pediátrico (48 JPEGs) | 0,15 s | 0,09 s | < 5 s (CPU) / < 2 s (GPU) |
  | raio-X adulto (48 DICOMs) | 0,16 s | 0,09 s | idem |
  | cardíaco (303 pacientes) | 0,08 s | — | — |
  | carga dos modelos de raio-X | 0,9 s | 0,9 s | uma vez por sessão |

  - Na tela, do clique ao resultado: 0,19 s. A primeira análise (0,35 s) inclui a carga dos modelos, mas a medição rodou no mesmo processo que já tinha a GPU inicializada; num computador recém-ligado, a primeira análise demora mais.
  - Todas as metas são atingidas com folga de 10 a 30 vezes. A EfficientNet-B0 é a menor das três redes estudadas (4 milhões de parâmetros), escolhida na 5.3 pela regra de simplicidade.
- **Verificação:** 41 testes novos (`test_inference_inputs.py` 32; `test_app.py` +9); suíte completa com **489 testes**, cobertura 87%; sem a pasta `data/`: 359 aprovados, 130 pulados, 0 falhas; ruff limpo.
- **Mensagem para o artigo (ferramenta):** a robustez da interface foi testada com entradas que um usuário real envia (PNG de 16 bits, DICOM colorido, tomografia, arquivo truncado). Dois desses casos davam resposta errada sem erro aparente: o PNG de 16 bits era recusado por "sem conteúdo", e a tomografia era analisada como radiografia. É o tipo de falha que só aparece testando a entrada, não o modelo.

### 2.44 Pasta de casos para testes manuais (complemento da Etapa 7.3)
- **Pedido do discente:** uma pasta para testar o app à mão, com fichas cardíacas, radiografias com idade e o resultado esperado de cada caso.
- **`casos_teste/`**, gerada por `scripts/build_test_cases.py`:
  - **8 fichas cardíacas** (`cardiaco/`), com os rótulos e as opções exatamente como na tela: 5 pacientes reais do Cleveland (indeterminado, alto risco extremo, baixo risco, mulher em alto risco, cintilografia ausente no próprio dado) e 3 variações (o mesmo paciente sem os exames de imagem, idade e colesterol fora da faixa do treino, formulário em branco);
  - **21 casos de raio-X** (`raio_x/`): 8 crianças da metade B do teste oficial do Kermany, que o módulo não viu no treino, incluindo erros escolhidos de propósito (falso positivo pelo atalho geométrico, falso negativo com desacordo entre as redes); a mesma imagem com 6 meses, 12 e 45 anos (avisos de idade e roteamento); 4 adultos do teste novo do RSNA (acerto em AP e PA, positivo em outra doença, falso negativo) e a mesma DICOM com idade divergente; e entradas sintéticas (tomografia, PNG de 16 bits, não imagem, arquivo vazio, imagem pequena);
  - **`RESULTADOS_ESPERADOS.md`**: o que a tela deve mostrar (módulo ou modelo, resultado, probabilidade, faixa, top-3, alertas e notas), **calculado pelos próprios serviços**, não digitado; `LEIA-ME.md` com o uso e as licenças.
- **Licenças:** Kermany e Cleveland são CC BY 4.0 (versionados, com atribuição); as DICOMs do RSNA ficam fora do git (`.gitignore`), pelas regras do desafio.
- **Achado ao montar a pasta (D7.14):** as DICOMs do RSNA gravam a idade como número puro (`41`), fora do formato DICOM (`041Y`). O leitor tratava a idade como ausente, e o **aviso de idade divergente nunca disparava nesses arquivos**, sem erro aparente. Correção só no caminho da interface (`prepare.dicom_age`): número puro = anos. O leitor do VinDr (`parse_age`) não foi mudado, porque as análises congeladas da 5.9d/e dependem dele. Teste novo para os formatos de idade e para o aviso com idade no formato do RSNA.

### 2.45 Fase 7B — interface profissional; versão beta registrada (Etapa 7.4)
- **Pedido do discente (2026-12-03):** antes da Fase 8, trocar o Streamlit por uma aplicação web realmente profissional e intuitiva, com identidade visual, tema escuro por padrão e claro opcional, menu de acessibilidade e testes; sem login, para rodar nos computadores do hospital. Tecnologia escolhida na etapa 7.6 e documentada (D7.15).
- **Plano:** etapas 7.4–7.11 (beta registrada → descoberta de UX → API → identidade visual → aplicação → acessibilidade → testes → auditoria e empacotamento). Os serviços da 7.1 e os modelos não mudam: a interface nova só consome a API, e os 497 testes continuam valendo.
- **7.4 — versão beta registrada:** 18 prints em `docs/versao_beta_streamlit/`, gerados automaticamente (Playwright dirigindo o Edge instalado) com os casos de `casos_teste/`: início, raio-X (vazio, normal, pneumonia com mapa, falso positivo com nota de enquadramento, desacordo, módulo adulto, idade fora da faixa, tomografia, arquivo inválido, detalhes), risco cardíaco (vazio, erro em branco, resultado, todas as contribuições), modelos (ficha, explicações) e celular. Só radiografias do Kermany (CC BY 4.0); nenhuma do RSNA ou do VinDr.
- **Observado ao capturar** (entra na avaliação heurística da 7.5):
  - a primeira visita a uma página fica vários segundos em branco, com o indicador de execução, enquanto as bibliotecas e os modelos carregam;
  - os campos numéricos mostram duas casas decimais (por exemplo, "145,00"), e os botões de mais e menos são o único guia do formato;
  - o resultado aparece abaixo do formulário, fora da tela inicial num monitor comum; avisos longos empilhados;
  - controles do próprio Streamlit visíveis (por exemplo, "Deploy"), que não fazem sentido para o usuário;
  - as páginas rolam num painel interno, o que dificulta imprimir ou registrar a tela inteira;
  - **primeira inspeção visual do gráfico de contribuições:** barras divergentes como planejado (pendência da 7.2 resolvida).

### 2.46 Descoberta de UX para a interface profissional (Etapa 7.5)
- **Método:** o processo das skills de UX (problema → personas → tarefas → jornadas → métricas → síntese), aplicado sem entrevistas, porque não há usuários disponíveis; tudo marcado como **hipótese** (D7.17). Documento: `docs/ux-discovery/2026-12-03-ferramenta-apoio-diagnostico-discovery.md`.
- **Personas:** P1 plantonista sem radiologista (primária; raio-X), P2 clínico avaliando dor torácica (cardíaco), P3 avaliador técnico (banca, TI). Em conflitos, P1 > P2 > P3.
- **Maior oportunidade:** a tarefa "saber por que e quando **não** confiar no resultado" (importância 10, satisfação 4 na beta). Os limites existem, mas a beta os mostra com o mesmo peso visual de todo o resto.
- **Avaliação heurística da beta** (10 heurísticas de Nielsen, com os prints da 7.4 como evidência): 14 problemas. Os mais graves (gravidade 3) são a página em branco enquanto os modelos carregam e os avisos longos empilhados com o mesmo peso. Também: resultado fora da área visível, botão principal vermelho (cor de perigo), números com casas desnecessárias, validação só depois de enviar, falta de "nova análise", falta de ajuda por campo.
- **Princípios de design:** (1) o limite vem junto com o resultado; (2) calma por padrão, detalhe sob demanda; (3) linguagem clínica, nunca técnica; (4) prevenir em vez de corrigir; (5) acessível e confiável em qualquer computador do hospital. Os dois primeiros vêm de Abgrall et al. (2024, Tab. 1, p. 5; p. 4).
- **Inventário:** 46 funcionalidades com a origem (decisão do PLANO, achado da beta ou pedido do discente) e a prioridade. Novas em relação à beta: idade sugerida pelo DICOM com confirmação, pré-visualização, progresso, escala de probabilidade com o limiar, opacidade do mapa, validação no campo, ajuda por campo, nova análise, resumo imprimível sem identificação, exemplos prontos e o menu de acessibilidade.
- **Métricas sem telemetria (D7.18):** nada é enviado nem gravado. O sucesso será medido num teste de usabilidade moderado: interpretação correta do resultado e do aviso principal em ≥ 90% das tarefas, SUS ≥ 80, tempo até o resultado < 60 s no raio-X.
- **Correção de rastreabilidade:** o inventário e um comentário de `inference/texts.py` citavam "D2.20–D2.22" para as faixas de risco; o certo é o bloco D2.19–D2.23 da etapa 2.4.
- **Mensagem para o artigo (ferramenta):** a interface parte de princípios explícitos ligados à literatura de IA clínica, e cada funcionalidade é rastreável até uma decisão do projeto. Isso permite dizer por que cada elemento está na tela.

### 2.47 Arquitetura técnica e API local (Etapa 7.6)
- **Tecnologia (D7.15):** React + TypeScript + Vite no *frontend*; FastAPI no *backend*, no mesmo Python dos serviços. A API serve também a interface pronta: um comando (`python -m tcc_diag.web`) abre a ferramenta no navegador do computador, sem internet. Alternativas descartadas: Next.js, Electron/Tauri e manter o Streamlit.
- **API (`src/tcc_diag/web/api.py`):** estado dos modelos; textos fixos e metadados do formulário cardíaco (rótulo, unidade, limites rígidos e de treino, categorias pelo nome, ajuda por campo) como **fonte única**; avaliação cardíaca; leitura prévia do arquivo de raio-X sem rodar os modelos (pré-visualização e idade do DICOM, para sugerir com confirmação); análise de raio-X com a imagem de 256 px e a **camada do mapa** (RGBA), para a interface ajustar a opacidade; visão geral dos modelos e fichas; exemplos públicos (Kermany e Cleveland; os do RSNA nunca são servidos).
- **Erros em português:** entrada inválida e imagem inválida → 422 com a mensagem e os campos; arquivo acima de 50 MB → 413; modelos carregando ou indisponíveis → 503 com a explicação. A validação nativa do FastAPI (em inglês) também foi traduzida.
- **Segurança e privacidade:** escuta só em 127.0.0.1 por padrão (`--rede` para a rede do hospital); nada é gravado; o endpoint de exemplos bloqueia travessia de diretório (teste); o FastAPI traz o `opentelemetry-api`, que sozinho não exporta nada (teste: sem SDK, provedor nulo).
- **Achado (D7.19):** com os imports como estavam, a API só respondia **8,4 s** depois de iniciada: a classe de erro de imagem puxava torch e torchvision, e os rótulos dos campos puxavam CatBoost e SHAP. A interface não conseguiria nem mostrar "carregando", o problema mais grave da beta. Os rótulos foram para `tabular.labels`, o erro para `vision.input_errors` e a ordem das variáveis para o próprio esquema; os módulos antigos reexportam tudo, e um teste garante que são os mesmos objetos. Agora a API responde em **1,8 s** com "carregando", e os modelos ficam prontos em ~9 s (GPU), em segundo plano.
- **Ajuda dos campos cardíacos:** definições do `heart-disease.names` (UCI) e, para a dor torácica, a classificação clássica de Diamond & Forrester (1979), citada por Detrano et al. (1989, p. 304).
- **Verificação:** 18 testes da API; servidor real conferido (GPU; paciente C01 = 38%, como esperado).

### 2.48 Identidade visual e design system (Etapa 7.7)
- **Direção:** "calmo, preciso, instrumento clínico"; contexto de saúde acima da estética (acessibilidade obrigatória, sem estilos da moda). Manual: `docs/identidade_visual/MANUAL_IDENTIDADE_VISUAL.md`; guia renderizado: `guia_visual.html` e `prints/`.
- **Nome e símbolo (D7.20):** "Segunda Leitura" (provisório), porque a ferramenta é a segunda opinião, nunca a primeira; símbolo de duas leituras (profissional e modelo) que se sobrepõem, com a decisão na interseção.
- **Cor com significado (D7.21):** verde só para o estado do sistema, nunca para um resultado clínico, porque "baixo risco" não exclui doença de 1 vaso (D3.10) e um raio-X negativo não exclui pneumonia. O mesmo código de cor na ferramenta inteira: azul = menor ou diminui, vermelho = maior ou aumenta, âmbar = indeterminado. Extremos mostrados como "< 1%" e "> 99%".
- **Fonte única e verificação (D7.22):** cores em OKLCH (uniforme para a percepção) num JSON que gera o CSS e a tabela de contrastes; 42 pares medidos em 4 temas (escuro padrão, claro e dois de alto contraste, texto ≥ 7:1). Pares de dados conferidos para daltonismo pela simulação de Machado et al. (2009) e por um segundo validador independente: os números coincidem (±0,1).
- **Achado:** a primeira paleta clara reprovou: âmbar e vermelho das faixas ficavam com ΔE 2,6 para daltônicos, por terem a mesma luminosidade. Separar pela luminosidade (vermelho mais escuro na faixa alta) resolveu: ΔE 16,6 no claro e 13,1 no escuro. Para o Método: *a cor da interface clínica foi validada como os modelos, com números e teste de regressão*.
- **Tipografia (D7.23):** IBM Plex Sans/Mono e Atkinson Hyperlegible Next (criada para baixa visão), embutidas sob a OFL, sem internet.
- **Verificação:** 21 testes (contraste, daltonismo, verde fora dos resultados, colisão marca × significado, paleta da D7.9 preservada, guia só com tokens existentes, fontes e licenças, SVG da marca); guia aberto no Edge nos 4 temas sem erros, com as 3 fontes carregadas.

### 2.49 Aplicação web (Etapa 7.8)
- **O que é:** a interface nova (`web/`), em React + TypeScript, servida pela API local: um comando abre a ferramenta no navegador do computador, sem internet. Quatro telas (Início, Raio-X, Risco cardíaco, Modelos e evidências), tema escuro por padrão e claro lembrado.
- **Princípio 1 aplicado (o limite vem junto com o resultado):** o cartão de resultado traz, nesta ordem, a frase, a probabilidade numa escala com o limiar ou as faixas, a concordância das 3 redes, os alertas com nível (vermelho para limite de validade; âmbar para desacordo e extrapolação, D7.24), o mapa e as notas. Nada disso fica numa página separada.
- **Prevenção de erro:** idade do DICOM sugerida, mas só usada com confirmação; módulo mostrado antes da análise; faixa do treino à vista em cada campo; aviso de extrapolação ao sair do campo; resultado cardíaco marcado como desatualizado quando a ficha muda (D7.27).
- **Achados ao ligar a interface:** (1) a pré-visualização devolvia erro 500 para arquivo ilegível (D7.25), um defeito da API da 7.6 que os testes da época não cobriam; (2) no celular, a navegação era espremida até sumir; (3) num painel estreito, as contribuições quebravam palavra por palavra. Os três foram vistos ao renderizar as telas e corrigidos. Para o Método: *a verificação visual com o servidor real achou defeitos que os testes unitários não pegavam*.
- **Design system aplicado:** a paleta padrão do Tailwind foi desligada; só existem as cores dos tokens da 7.7, e um teste recusa cor literal no código.
- **Verificação:** 44 testes da interface (Vitest + Testing Library, usando a tela como o usuário, com respostas reais da API salvas), 28 testes Python novos (classificação dos alertas, formato "> 99%" igual nos dois lados, figuras com lista de permitidas, interface servida, página sem build) e todas as telas renderizadas no Edge com o servidor real.
- **Registro visual:** 12 prints em `docs/interface_web/prints_7_8/` (escuro, claro e celular, com os casos R02, R06, C01 e C05), gerados como os da beta. Para o artigo, servem de figura de comparação beta (7.4) → 7.8 → 1.0 (7.11); as telas 03, 09 e 12 mostram o mesmo caso nos três modos.

### 2.50 Falha visível fora do domínio (Etapa 7.8b)
- **Origem:** depois de entender o resultado da 5.9d (no hospital do Vietnã, o módulo pediátrico deixou passar 91% das pneumonias), o discente pediu, na opção (b), que a ferramenta deixasse de falhar em silêncio antes da 7.9, e que o modelo fosse melhorado depois, numa Fase 5C. Princípio adotado: o objetivo realista com dados públicos é **falhar de forma visível**, porque nenhum modelo treinado num só hospital funciona em qualquer hospital sem conferência local.
- **Correção registrada:** uma leitura anterior tinha afirmado que o positivo do pediátrico "quase sempre acerta" no hospital externo. Na 5.9d, entre as radiografias marcadas como pneumonia, só cerca de 60% eram pneumonia (15 verdadeiros e 10 falsos positivos; prevalência de 16%). A especificidade de 0,989 não garante isso. Por isso a regra pré-registrada trata a imagem fora do domínio como inconclusiva **nos dois sentidos**.
- **Literatura:**
  - Kuhn & Johnson (2013, §20.5, pp. 535–538): *domínio de aplicabilidade*. Fora da região dos dados de treino, a previsão é uma extrapolação e "pode não ser confiável"; em alta dimensão, mede-se a semelhança da amostra nova com o treino.
  - Lee et al. (2018, NeurIPS): distância de Mahalanobis nas características da rede, com médias por classe e covariância comum. Os autores combinam várias camadas.
  - Ledoit & Wolf (2004): encolhimento da covariância (1.280 dimensões para poucos milhares de imagens).
  - Abgrall et al. (2024, Tabela 1, p. 5): origem dos dados compatível com os pacientes do clínico, situações em que o desempenho cai, gestão de erros.
- **Método (D7.28):**
  - escore = média, nas 3 redes, da distância de Mahalanobis até a classe mais próxima, nas características da **penúltima camada**, cada uma dividida pela sua mediana na validação;
  - ajuste no treino do módulo; limiar = percentil 95 da validação (5% do próprio domínio marcado por construção);
  - nenhum dado externo no ajuste.
- **Pré-registro:** critérios gravados às 09:40:21, antes de qualquer leitura externa (`78b_criterios_dominio.json`):
  - **P1:** no máximo 10% do Kermany B marcado;
  - **P2:** pelo menos 80% do VinDr (treino + validação: 6.050 imagens nunca vistas pelo módulo) marcado, e AUC de pelo menos 0,90;
  - **P3:** pelo menos 80% das pneumonias que o módulo chama de negativas marcadas;
  - **A1 e A2:** no adulto, no máximo 10% do teste novo do RSNA e pelo menos 80% das crianças do Kermany B marcados.
- **Resultado — os dois detectores foram REPROVADOS** (leitura única, 09:40–09:52):

| critério | valor | limite | |
|---|---|---|---|
| P1 Kermany B marcado | 4,8% | ≤ 10% | ok |
| P2 VinDr marcado | **0,4%** (AUC 0,576) | ≥ 80% e AUC ≥ 0,90 | falhou |
| P3 falsos negativos marcados | **0,9%** (8 de 854) | ≥ 80% | falhou |
| A1 RSNA teste novo marcado | 6,1% | ≤ 10% | ok |
| A2 crianças marcadas pelo adulto | **7,1%** | ≥ 80% | falhou |

  - no VinDr, o escore mediano (1,01) é **igual** ao da validação do Kermany: para a camada final da rede, uma radiografia vietnamita é indistinguível de uma chinesa;
  - no próprio domínio, o detector marca quase só positivas (7–14% delas, contra 0–0,3% das normais). A leitura provável, não testada: ele mede "radiografia muito alterada", não "outro hospital";
  - uma textura sintética, em vez de radiografia, é marcada pelos dois detectores (teste da suíte). O detector reconhece o que não é radiografia, mas não reconhece o hospital diferente.
- **Consequência pré-registrada aplicada (D7.30):**
  - os detectores ficam só descritivos: o escore aparece nos detalhes técnicos com a nota "só informativo; reprovado", **sem alerta**. Um alerta de um detector reprovado seria ruído (Abgrall et al. 2024, p. 4);
  - todo negativo do módulo pediátrico passa a ser apresentado como **"inconclusivo: um negativo deste módulo não descarta pneumonia"**, com a leitura da rede (texto, probabilidade, concordância e mapa) num painel fechado, marcado "não validada";
  - nos casos de teste, 5 das 10 radiografias pediátricas do Kermany (R01, R05, R06, R09 e R10) passam a inconclusivas; os positivos e o módulo adulto não mudam.
- **Diagnóstico exploratório (não pré-registrado; `78b_dominio_exploratorio.json`):** a mesma medida em cada bloco da rede (semente 42) e nos tons da imagem, Kermany B × VinDr:

| representação | AUC | VinDr marcado | Kermany B marcado |
|---|---|---|---|
| histograma de tons (sem rede) | 0,59 | 8% | 4% |
| blocos 0–2 | 0,95–0,98 | 56–77% | 4% |
| **blocos 3–4** | **0,98** | **87–89%** | 3–5% |
| blocos 5–6 | 0,94–0,97 | 49–70% | 3–4% |
| blocos 7–8 (penúltima camada) | 0,50–0,57 | 0,1–2% | 3% |

  - o sinal de "outro hospital" existe, mas só nas camadas intermediárias: as camadas finais o descartam ao se especializar em pneumonia × normal (invariância aprendida). Isso explica, ao mesmo tempo, a falha do detector e a do módulo: a rede projeta a radiografia estranha na região das normais do Kermany;
  - o tom da imagem sozinho não separa os hospitais (0,59): a diferença está na textura e na estrutura, não no brilho;
  - como as camadas foram comparadas no VinDr, um detector por camadas intermediárias exige **novo pré-registro** e conferência em imagens não usadas nesta escolha: o teste do VinDr (1.073; nunca usado para o detector) e outra fonte, por exemplo os adultos do RSNA (D7.31, decisão do discente).
- **Engenharia:**
  - `src/tcc_diag/vision/domain.py` (detector, arquivo com SHA-256, resumo no manifesto e no *model card*);
  - `scripts/run_domain_78b.py` (`--fase criterios` / `executar`) e `scripts/explore_domain_78b.py`;
  - `dominio.npz` (20 MB por módulo) fora do git, como os pesos; `dominio.json` versionado;
  - escores por imagem do VinDr em `data/interim/` (termo de uso);
  - serviço com `status` (positivo / negativo / inconclusivo), `network_text` e `domain`;
  - a interface esconde a probabilidade no inconclusivo e mostra a leitura da rede num painel fechado.
- **Verificação:** 579 testes Python (15 novos): 6 do detector (Mahalanobis igual ao SciPy, limiar = quantil, desvio marcado, arquivo com hash) e 9 do serviço (inconclusivo nos dois sentidos, detector descritivo sem alerta, regra do pediátrico, veredito instalado, textura sintética marcada); testes da interface atualizados (45); casos de teste regenerados; 4 prints em `docs/interface_web/prints_7_8b/`.
- **Mensagem para o artigo:** a resposta ingênua ao problema da generalização ("avisar quando a imagem for diferente") **falhou no teste pré-registrado**, e falhou pelo mesmo motivo que o modelo. A detecção de imagem fora do domínio precisa olhar camadas intermediárias, e precisa ser validada em outro hospital, como o próprio modelo. Enquanto não houver um detector aprovado, a regra conservadora (o negativo não descarta) é a única defensável. **Desfecho:** a segunda rodada, nas camadas intermediárias, foi aprovada (§2.51).

### 2.51 Segunda rodada do detector de domínio: blocos intermediários (Etapa 7.8b, D7.32)
- **Origem:** no gate da primeira rodada, o discente aprovou a segunda rodada pré-registrada proposta na D7.31: um detector nos blocos 3–4, conferido em imagens que não entraram na escolha das camadas.
- **Literatura:**
  - Lee et al. (2018) combinam a distância de Mahalanobis de **várias camadas** da rede (*feature ensemble*). Os pesos de cada camada vêm de uma regressão logística ajustada com exemplos fora da distribuição. Aqui os pesos são iguais (média das distâncias normalizadas), porque nenhum dado externo pode entrar no ajuste.
  - Kuhn & Johnson (2013, §20.5, pp. 535–538): o domínio de aplicabilidade se mede na representação em que a diferença aparece. A primeira rodada mostrou que, nesta rede, essa representação não é a camada final.
- **Método:**
  - para cada uma das 3 redes, a média por canal da saída dos blocos `features[3]` (40 canais) e `features[4]` (80 canais);
  - em cada um desses 6 termos, uma média única e uma covariância com encolhimento de Ledoit-Wolf, estimadas no treino do módulo;
  - cada distância é dividida pela sua mediana na validação, e o escore é a média das 6;
  - limiar = percentil 95 da validação, a mesma regra da primeira rodada;
  - a média única, sem médias por classe, foi a usada na análise exploratória e não usa o rótulo.
- **Pré-registro:** critérios gravados às 13:06:52 (`78b_criterios_dominio_r2.json`), antes de ler as imagens de confirmação; limites **iguais** aos da primeira rodada, mais P4:
  - **P1:** no máximo 10% do Kermany B marcado;
  - **P2:** pelo menos 80% do **teste** do VinDr marcado (1.073 imagens, nunca usadas para escolher o detector), com AUC de pelo menos 0,90;
  - **P3:** pelo menos 80% das pneumonias desse teste que o módulo chama de negativas marcadas;
  - **P4:** pelo menos 80% dos adultos do RSNA (teste novo, 3.000) marcados: segunda fonte, de outro país;
  - **A1 e A2:** como na primeira rodada; no adulto, a representação foi escolhida sem olhar dados do módulo.
  - O treino e a validação do VinDr, usados na escolha, ficaram só descritivos.
- **Resultado — os dois detectores foram APROVADOS** (leitura única, 13:07–13:12):

| critério | valor | limite | |
|---|---|---|---|
| P1 Kermany B marcado | 4,2% (13 de 312) | ≤ 10% | ok |
| P2 teste do VinDr marcado | **92,9%** (IC 95% 91,2–94,3%; AUC 0,978) | ≥ 80% e AUC ≥ 0,90 | ok |
| P3 falsos negativos marcados | **95,5%** (148 de 155) | ≥ 80% | ok |
| P4 adultos do RSNA marcados | **95,5%** (AUC 0,983) | ≥ 80% | ok |
| A1 RSNA teste novo marcado (adulto) | 7,9% | ≤ 10% | ok |
| A2 crianças marcadas pelo adulto | **93,9%** (AUC 0,965) | ≥ 80% | ok |

- **Números descritivos:**
  - **no teste do VinDr, as pneumonias que a ferramenta ainda mostra como "negativo" caem de 91% para 4,1% (7 de 170)**; as outras 148 saem como inconclusivas;
  - o detector marca o VinDr quase por igual entre normais (92%) e pneumonias (96%): ele reage ao hospital, não à doença. No Kermany B marca 6,0% das normais e 3,1% das pneumonias;
  - no treino + validação do VinDr (só descritivos), 93,0% marcados e AUC 0,978, os mesmos valores do teste: a escolha feita nesses dados não inflou o resultado;
  - no adulto, o VinDr (crianças de outro hospital) é marcado em 100%; no RSNA, 5,6% das normais e 11,1% das opacidades.
- **Consequência pré-registrada aplicada (D7.32):**
  - o detector da segunda rodada substitui o da primeira nos dois módulos e **decide**: fora do domínio, o resultado é "inconclusivo: radiografia diferente das usadas no treino", nos dois sentidos, com alerta (D7.29);
  - dentro do domínio, a regra D7.30 deixa de valer, e o negativo do pediátrico volta a aparecer como negativo, com o alerta de escopo. O texto do alerta ganhou a frase "radiografias diferentes das do treino saem como inconclusivas", e a página inicial também;
  - nos casos de teste, R01, R05, R06, R09 e R10 voltam a negativo. Passam a inconclusivos o R04 (falso positivo pela imagem larga), o R11 (criança no módulo adulto), o R15 (falso negativo do adulto) e o R18 (a radiografia do R02 em PNG de 16 bits).
- **Conferência exploratória depois do veredito (`78b_dominio_r2_exploratorio.json`, não muda a ferramenta):** o R18 levantou a dúvida sobre se o detector reconhece o hospital ou o jeito de ler o arquivo. Duas trocas separam os efeitos:

| conjunto (detector pediátrico, limiar 1,40) | marcadas | escore mediano |
|---|---|---|
| Kermany B, leitura original | 4,2% | 1,00 |
| Kermany B convertido para 16 bits e lido pela janela de percentis | **56%** | 1,44 |
| teste do VinDr, janela de percentis | 93% | 1,65 |
| teste do VinDr, janela do cabeçalho DICOM | **97%** | 1,72 |

  - o hospital pesa mais que a leitura: o VinDr continua marcado com outra janela, e o escore dele fica bem acima do Kermany relido;
  - mas a leitura sozinha já tira metade do próprio Kermany do domínio. O detector reconhece **"radiografia diferente das do treino"**, seja pelo hospital, seja pelo processamento, e não distingue a causa. O erro é conservador: o módulo nunca foi validado nesse caminho de leitura, e mais casos ficam inconclusivos (ameaça T39).
- **O que muda na prática:** num hospital novo, o módulo pediátrico vai responder "inconclusivo" para quase todas as radiografias (93% no VinDr). A ferramenta continua sem utilidade nesse hospital, mas agora **falha de forma visível**, em vez de dizer "sem pneumonia" para 9 de cada 10 pneumonias. Tornar o módulo útil em outro hospital exige validação local (7.8c) ou um modelo melhor (Fase 5C).
- **Limites desta confirmação:**
  - o teste do VinDr já tinha sido lido na 5.9d e na 5.9e, para o desempenho do módulo, mas nunca para o detector;
  - o Kermany B (custo no próprio domínio) apareceu na análise exploratória, com uma das redes;
  - foram duas rodadas, mas só uma representação foi pré-registrada na segunda, com a régua da primeira, e confirmada em duas fontes que não entraram na escolha;
  - não existe radiografia pediátrica de um terceiro hospital no projeto (Fase 5C).
- **Engenharia:**
  - `domain.py` ganhou `pooled_blocks` e `block_features` (passagem que para no bloco 4) e um `DomainDetector` com termos de dimensões diferentes e campo `blocks`;
  - o `.npz` passou a guardar um termo por chave, e o formato da primeira rodada continua legível;
  - o serviço chama `det.extract`, que escolhe a representação guardada no arquivo;
  - `scripts/run_domain_78b_r2.py` (`--fase criterios` / `executar`) instala o detector só no módulo aprovado; `scripts/explore_domain_78b_r2.py`;
  - `dominio.npz` passou de 20 MB para cerca de 100 KB por módulo e continua fora do git;
  - os escores por imagem do VinDr ficam em `data/interim/`.
- **Verificação:**
  - **583 testes Python** (4 novos):
    - os blocos conferem com uma passagem manual e com a cabeça;
    - o detector de média única com blocos vai e volta pelo arquivo;
    - o arquivo da primeira rodada continua legível;
    - os critérios da segunda rodada repetem a régua da primeira.
  - Testes ajustados ao veredito: golden do pediátrico e detector instalado.
  - Antes do pré-registro, as margens da extração nova conferiram com as do módulo (diferença 0) em 8 imagens do treino.
  - **46 testes da interface:** um novo; o teste do inconclusivo agora usa o R04, fora do domínio. As respostas da API foram regeneradas.
  - Casos de teste regenerados; 6 prints em `docs/interface_web/prints_7_8b_r2/`.
- **Mensagem para o artigo:** detectar a radiografia de outro hospital é possível com a própria rede, desde que o detector olhe as **camadas intermediárias**, onde a diferença ainda existe, e não a final, que a apaga. Com isso, a falha silenciosa do módulo (91% das pneumonias chamadas de negativas) vira uma resposta honesta ("inconclusivo") em 96% desses casos. O detector não sabe o *porquê* da diferença (hospital ou processamento) e não torna o módulo útil em outro hospital: só impede que ele erre calado.

### 2.52 Caminho até o produto (material para Discussão e Trabalhos futuros; D5C.1)
- **Origem:** depois de entender que, num hospital novo, o módulo pediátrico responde "inconclusivo" para quase todas as radiografias, o discente perguntou o que faltaria para a ferramenta virar um produto utilizável.
- **Resposta curta:** não é código. Faltam dados de muitos hospitais, validação clínica, registro na ANVISA e integração com o hospital. Isso exige equipe com médicos, uma empresa responsável e alguns anos.
- **Os cinco blocos:**
  1. **Dados:** muitos hospitais, aparelhos e populações (incluindo brasileiros); rótulos de laudos revisados por mais de um radiologista; casos difíceis (doenças que imitam pneumonia, aparelhos portáteis, pacientes graves); acordos com hospitais, comitê de ética e LGPD.
  2. **Modelo e validação técnica:** treino em várias bases, a partir de redes pré-treinadas em radiografias; validação externa em vários hospitais fora do treino; desempenho por subgrupo; detector de domínio e calibração conferidos em cada hospital.
  3. **Validação clínica:** uso pretendido definido numa frase; estudo com leitores (médicos laudando com e sem a ferramenta, para medir se ela melhora a decisão ou só cria confiança indevida); estudo prospectivo com desfechos clínicos.
  4. **Regulação no Brasil:** software com finalidade diagnóstica é dispositivo médico (*Software as a Medical Device*, SaMD). A RDC 657/2022 da ANVISA é a norma específica (aprovada em 23/03/2022, em vigor desde 01/07/2022); a RDC 751/2022 é a norma geral dos dispositivos médicos; para software com IA, a ANVISA pede relatório que justifique a técnica, e a RDC 657 está em revisão para critérios de IA (agenda regulatória 2024–2025; conferir o texto vigente). Normas usuais: ISO 13485 (qualidade), IEC 62304 (ciclo de vida do software), ISO 14971 (risco), IEC 62366 (usabilidade). Um TCC não pode ser fabricante: é preciso uma empresa legalmente responsável.
  5. **Integração e operação:** imagens do PACS via DICOM e resultado no prontuário (HL7/FHIR); validação local antes de cada implantação (Youssef et al. 2023; etapa 7.8c); monitoramento contínuo (proporção de positivos e fração fora do domínio; Sculley et al. 2015, §7) e retirada se o desempenho cair; segurança da informação, auditoria e suporte.
- **O que o projeto já cobre, em escala acadêmica:** uso pretendido e limites declarados; *model cards*; artefatos com SHA-256; validação externa; pré-registros; detector de domínio; alertas; testes automatizados; interface que evita confiança indevida. São boa parte dos itens que Abgrall et al. (2024, Tabela 1, p. 5) pedem para um clínico avaliar uma ferramenta. O que falta depende de dados, médicos, dinheiro e regulação.
- **Dentro do TCC:** Fase 5C (generalização com mais de um hospital) e 7.8c (protocolo de validação local). O caminho completo vira o capítulo de trabalhos futuros.
- **Mensagem para o artigo:** a distância entre um modelo com AUC alta e um produto clínico é medida em validação, não em acurácia. Este trabalho percorre a parte técnica com rigor e mostra, com números, onde ela termina.

### 2.53 Escolha da terceira base pediátrica (Etapa 5C.1a, D5C.2)
- **Origem:** a Fase 5C, antecipada a pedido do discente (D5C.1), precisa de uma base pediátrica nunca usada para o teste final, porque o teste do VinDr já foi lido duas vezes (5.9d e 5.9e).
- **Achado que muda o plano:** o peso "all" da TorchXRayVision (Cohen et al. 2022), principal candidato da 5C.2, foi treinado com NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR, a revisão do Google, OpenI e RSNA (etiqueta do *model card*: nih-pc-chex-mimic_ch-google-openi-rsna). Testar nessas bases daria vantagem indevida a esse candidato, porque ele já viu aquelas imagens. Por isso, a candidata do plano (**PadChest**) e a parte pediátrica do **NIH** ficam de fora do teste final.
- **Bases pediátricas públicas são raras:** Kermany e VinDr-PCXR (já usados), a parte pediátrica do NIH (contaminada) e conjuntos pequenos sem acesso claro. Estudos recentes de validação externa pediátrica apontam a mesma falta.
- **Candidata: BRAX** (Reis et al. 2022, *Scientific Data* 9:487; PhysioNet 1.1.0):
  - Hospital Israelita Albert Einstein (São Paulo): uma base **brasileira**, coerente com o uso pretendido;
  - 40.967 imagens, 24.959 estudos, 19.351 pacientes; DICOM e PNG; planilha `master_spreadsheet.csv` com idade, sexo, incidência (AP, PA, perfil), fabricante e 14 rótulos;
  - rótulo **"Pneumonia"** extraído dos laudos em português por NLP (NegEx adaptado + algoritmo do CheXpert): 1 positivo, 0 negado, −1 incerto. Os laudos não são distribuídos;
  - idade em **faixas de 5 anos**; a página não diz se há crianças nem quantas;
  - acesso **credenciado** (curso CITI, credenciamento e termo de uso; *PhysioNet Credentialed Health Data License 1.5.0*); fora do pré-treino da TorchXRayVision.
- **Riscos da candidata:** pode ter poucas crianças; rótulo por NLP de laudo (mais ruidoso que a leitura de radiologistas do VinDr); faixas de idade impedem recortar "1 a 5 anos" com precisão; a regra para o rótulo incerto (−1) precisa ser fixada antes da leitura.
- **Próximo passo (5C.1b):** o discente obtém o acesso, e a conferência usa **só a planilha** (contagens por faixa de idade, incidência e rótulo), sem abrir imagens nem rodar modelos. Contar casos não informa sobre o desempenho de nenhum modelo, então não compromete o pré-registro da 5C.1c. Se faltarem crianças, a alternativa (por exemplo, decidir só pela validação do VinDr e assumir a releitura do teste) será pré-registrada e relatada como limitação.
- **Mensagem para o artigo:** escolher a base de teste exige saber em que dados o modelo pré-treinado foi treinado. Um teste em imagens que o modelo já viu infla o resultado dele, mesmo que o projeto nunca as tenha usado.
### 2.54 Rede pré-treinada em radiografias e protocolo de escolha entre hospitais (Etapa 5C.2a, D5C.3–D5C.4)
- **Origem:** no gate da 5C.1a, o discente escolheu começar a 5C.2 enquanto o acesso ao BRAX não sai (opção B). A 5C.2 escolhe a receita do modelo só com os dois hospitais de desenvolvimento. A terceira base só é lida na 5C.3, depois do pré-registro da 5C.1c.
- **Por que uma rede pré-treinada em radiografias:** os módulos atuais partem do ImageNet (fotos de objetos) e aprenderam a pneumonia num só hospital. Uma rede que já viu centenas de milhares de radiografias de vários hospitais pode depender menos do aparelho de cada um. É o argumento da transferência de representação entre domínios (Goodfellow et al. 2016, §15.2; conferir a página) e a proposta da TorchXRayVision (Cohen et al. 2022).
- **Peso escolhido (D5C.3):**
  - `densenet121-res224-all`: DenseNet-121, 224 px, 18 saídas, uma delas "Pneumonia". Foi treinado com NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR, a revisão do Google, OpenI e RSNA; nenhuma dessas bases é o Kermany nem o VinDr-PCXR.
  - O `resnet50-res512-all` ficou de fora: inclui o VinDr-CXR, do mesmo grupo de pesquisa, país e fluxo de anotação do VinDr-PCXR. A contaminação pelo pré-treino vale também para a validação usada na escolha, não só para o teste.
  - A biblioteca não publica o hash do peso. Fica registrado o SHA-256 do primeiro download (`5652…8899`, 28,4 MB), conferido a cada carga. O arquivo é um modelo serializado inteiro (*pickle*), baixado do repositório oficial e preso a esse hash.
- **Integração sem um segundo pré-processamento:**
  - A biblioteca espera 1 canal na escala [−1024, 1024]; o projeto entrega 3 canais normalizados pelo ImageNet.
  - A conversão (`to_xrv_range`) fica **dentro da rede**, de modo que o cache de 256 px, os *loaders*, a aumentação e o laço de treino são os mesmos das outras redes. Isso evita o código de cola e os caminhos paralelos de dados (Sculley et al. 2015, p. 5).
  - Teste: a conversão coincide com `xrv.utils.normalize` (diferença ≤ 2·10⁻³ na escala de ±1024).
- **Avaliação deixando um hospital de fora (D5C.4):**

  | sentido | treino | parada antecipada | medida |
  |---|---|---|---|
  | K→V | `coorte_54c` (Kermany, 4.719) | validação do Kermany (825) | validação do VinDr (863; 132 pneumonias) |
  | V→K | treino do VinDr (5.187) | validação do VinDr (863) | validação do Kermany (825) |

  - **Nenhum teste é lido:** o do VinDr já foi lido na 5.9d e na 5.9e (agora é só descritivo), e a metade B do Kermany fica para a 5C.3.
  - **Nota de cada candidato:** média das duas AUCs fora do hospital de treino. Gulrajani & Lopez-Paz (2021) mostram que o método de escolha do modelo faz parte do algoritmo de generalização e precisa ser declarado; com só dois hospitais, deixar um de fora é treinar num e medir no outro.
  - **Regra de 1 erro-padrão a favor do mais simples** (Kuhn & Johnson 2013, p. 75), com o EP por *bootstrap* das duas validações. Mesmos conjuntos para todos os candidatos (p. 78–79).
  - **Escolha em etapas, uma por gate:**
    1. rede: Z (TorchXRayVision sem treino) < L (sonda linear nos traços) < R (EfficientNet-B0 do ImageNet com ajuste fino, a receita atual, já treinada) < F (TorchXRayVision com ajuste fino);
    2. recorte do campo pulmonar, se a segmentação passar no controle de qualidade nos dois hospitais;
    3. aumentação que imita outros aparelhos: gama, contraste, ruído, nitidez e enquadramento (Shorten & Khoshgoftaar 2019: injeção de ruído, p. 8; transformações de cor, p. 9; filtros de nitidez e borramento, p. 11);
    4. receita vencedora treinada com Kermany + VinDr.
  - **Limiar final:** o menor entre os limiares que dão sensibilidade ≥ 0,90 em cada validação. Assim, a meta de sensibilidade vale nos dois hospitais.
  - **Congelamento:** os critérios são gravados com data no início da 5C.2b, antes de qualquer leitura de validação.
- **Teste de fumaça** (`scripts/run_5c2.py --fase fumaca`; 200 imagens do **treino** do Kermany, 147 pneumonias; nenhuma validação lida):

  | conferência | resultado |
  |---|---|
  | entrada do projeto × caminho oficial da biblioteca | correlação 0,9987; diferença máxima de 0,88 no *logit*, só pela interpolação do redimensionamento (cv2 × torchvision) |
  | saída "Pneumonia" sem treino | AUC 0,751 (0,743 pelo caminho oficial) |
  | ajuste fino na RTX 3050 (4 GB) | pico de 2,2 GB e 0,58 s por lote de 32, com precisão mista; cerca de 1,5 min por época no treino do Kermany |

- **Leitura:**
  - Sem nenhum treino com crianças, a rede de adultos já separa as classes acima do acaso, mas longe das redes treinadas no próprio Kermany (AUC ≈ 0,99 na validação interna).
  - Não é resultado de escolha: são imagens de treino, e o candidato Z será medido nas validações na 5C.2b.
  - Indica que o pré-treino em radiografias não basta sozinho para a pneumonia infantil. A pergunta da 5C.2b é se ele **transfere melhor entre hospitais** depois de ajustado.
- **Verificação:** 590 testes Python (7 novos), 0 falhas e 0 pulados (relatório JUnit); `ruff` limpo.
- **Ambiente:** `torchxrayvision` 1.5.7 entrou pelo `uv` (`pyproject.toml` e `uv.lock`); só um pacote novo, e o torch 2.11.0+cu128 ficou intacto. O peso fica em `models/pretrained/torchxrayvision/`, fora do git, como todo `*.pt`.
- **Mensagem para o artigo:** a escolha entre receitas de treino foi feita pelo desempenho **fora do hospital de treino**, e não pela validação interna. A literatura de generalização de domínio mostra que a validação interna superestima o desempenho num hospital novo, e o próprio projeto confirmou isso (5.9d: validação interna 0,99 → hospital novo 0,70).
### 2.55 Bases alternativas ao BRAX (Etapa 5C.1a, complemento; D5C.5 decidida em 2026-12-05, ver §2.57)
- **Origem:** o discente não dispõe das semanas que o credenciamento do BRAX pode levar e pediu o mapeamento de bases completas, validadas e de acesso mais fácil (2026-12-04).
- **Critérios usados:**
  - radiografias de crianças com rótulo de pneumonia (ou opacidade) dado por médicos;
  - acesso sem credenciamento;
  - fora do pré-treino da TorchXRayVision (NIH, PadChest, CheXpert, MIMIC, OpenI, RSNA, Google);
  - e, o critério mais exigente, de um hospital que **não** entra no treino final (Kermany + VinDr, 5C.2e).
- **Achado geral:** bases pediátricas públicas são raras. Um trabalho recente sobre generalização pediátrica usa as mesmas duas bases públicas do projeto (Kermany e VinDr-PCXR, renomeada PediCXR) e uma privada (arXiv 2409.00231). Várias bases do Kaggle e do Hugging Face são cópias do Kermany (por exemplo, PneumoniaMNIST e "pneumonia-radiography-dataset").

| opção | o que é | acesso | problema |
|---|---|---|---|
| **Crianças do RSNA** (já no disco) | 1.276 radiografias de 1.276 pacientes com menos de 18 anos, do NIH Clinical Center (EUA), com rótulos de radiologistas (opacidade 385, normal 462, "não normal" 429); AP 714, PA 562; 65 com menos de 5 anos, a maioria de 10 a 17 | imediato | o RSNA está no pré-treino da TorchXRayVision, inclusive o rótulo de pneumonia: só serve se a receita vencedora não for da TorchXRayVision. Faixa etária diferente do Kermany (1 a 5 anos). "Opacidade" é mais amplo que pneumonia. 229 delas foram lidas na 5.6 e 167 no teste novo da 5.9c, por modelos antigos e só descritivamente |
| **Teste do VinDr-PCXR** (já no disco) | 1.073 imagens da tarefa | imediato | o hospital entra no treino final (Kermany + VinDr): mede adaptação local, não hospital novo. Já foi lido na 5.9d e na 5.9e |
| Subconjunto pediátrico do NIH ChestX-ray14 | crianças da base inteira do NIH (o RSNA é parte dela) | download aberto | rótulos por NLP, ruidosos; mesmo hospital e mesma contaminação do RSNA; as crianças do RSNA já têm rótulos melhores |
| PadChest, crianças | Hospital San Juan (Alicante, Espanha) | formulário do BIMCV | no pré-treino da TorchXRayVision (D5C.2); download grande |
| PERCH | 7 países, leitura padronizada da OMS | pedido por e-mail à Johns Hopkins | prazo incerto (meses) |
| Conjunto de referência da OMS | poucas centenas de imagens com leitura padronizada | pedido por e-mail à OMS | pequeno; prazo incerto |
| "Child Pneumonia Dataset" (Bangladesh, Mendeley) | 282 fotos de radiografias tiradas com celular | aberto | não são radiografias digitais; pequeno |
| Hospital 12 de Octubre (Madrid) | 950 crianças, painel de especialistas | não é público | indisponível |

- **Leitura:** nenhuma base aberta é ao mesmo tempo pediátrica, de outro hospital, fora do pré-treino da TorchXRayVision e de acesso imediato. A única que está à mão e mede um **hospital novo** para o modelo final são as crianças do RSNA, e ela só é limpa se a receita vencedora da 5C.2 não for da TorchXRayVision.
- **Proposta (D5C.5, decisão do discente):** fixar na 5C.1c, antes de qualquer leitura:
  - **se o vencedor da 5C.2 não usar a TorchXRayVision:** o teste final são as crianças do RSNA (hospital novo; leitura única), com o teste do VinDr como resultado de adaptação local;
  - **se usar:** o RSNA fica só descritivo, com o aviso de contaminação. O teste final passa a ser o BRAX, caso o acesso saia a tempo; senão, o teste do VinDr, como limitação declarada;
  - em todos os casos, pedir o PERCH e o conjunto da OMS por e-mail, sem depender deles.
- **Mensagem para o artigo:** a falta de bases pediátricas públicas e independentes é, ela mesma, um resultado. Ela limita o que qualquer trabalho com dados abertos consegue afirmar sobre o uso em hospitais novos.
### 2.56 Escolha da rede deixando um hospital de fora (Etapa 5C.2b, D5C.6)
- **Pré-registro:** critérios gravados em `reports/metrics/5c2_criterios.json` às 17:06:49. O primeiro treino de F começou às 17:07:02, e nenhuma validação foi lida antes. Teste nenhum foi lido.
- **Treinos de F** (TorchXRayVision com ajuste fino, receita de R; pausa de 10 min entre eles, GPU entre 33 °C e 62 °C):
  - **K→V:** 30, 30 e 28 épocas (melhor época 25, 23 e 21), cerca de 16 min cada; AUC de parada 0,995. Duas sementes chegaram ao limite de 30 épocas, então pode haver um pouco de ganho com mais épocas. A receita foi mantida porque é a pré-registrada.
  - **V→K:** melhor época 14, 8 e 21; AUC de parada 0,834–0,838.
- **Resultado** (AUC no hospital que ficou de fora; média das 3 sementes quando há treino):

| candidato | K→V (validação do VinDr) | V→K (validação do Kermany) | nota | diferença para o melhor (IC 95%) | equivalente pela regra de 1 EP |
|---|---|---|---|---|---|
| Z: TorchXRayVision sem treino | 0,538 | 0,716 | 0,627 | 0,189 (0,154–0,223) | não |
| **L: sonda linear nos traços da TorchXRayVision** | **0,737** | **0,895** | **0,816** | melhor | **sim, escolhido** |
| R: EfficientNet-B0 do ImageNet com ajuste fino (receita atual) | 0,694 | 0,750 | 0,722 | 0,094 (0,063–0,126) | não |
| F: TorchXRayVision com ajuste fino | 0,756 | 0,869 | 0,812 | 0,004 (−0,018 a 0,025) | sim |

  - Limiar da regra: 0,816 − 0,014 (EP do melhor) = 0,802.
  - L e F empatam; L é o mais simples, por isso foi escolhido (D5C.6).
  - Sonda linear: C = 0,032 (K→V) e 0,001 (V→K), escolhidos por validação cruzada no treino de origem (AUC da validação cruzada: 0,995 e 0,821).
- **No hospital de origem (descritivo), os candidatos treinados não se distinguem:**

  | sentido | R | F | L |
  |---|---|---|---|
  | Kermany | 0,996 | 0,995 | 0,994 |
  | VinDr | 0,823 | 0,836 | 0,833 |

  Fora dele, R perde 0,09 de AUC para L. É o achado central da etapa: a validação interna não teria escolhido a receita que generaliza.
- **Leitura:**
  1. **O pré-treino em radiografias generaliza melhor entre hospitais do que o do ImageNet.** A diferença de L e F sobre R é grande e tem intervalo longe de zero. Isso vale nos dois sentidos.
  2. **Sem nenhum treino com crianças, a saída "Pneumonia" da TorchXRayVision (Z) não serve:** fica no acaso no VinDr (0,54). Os **traços** da rede servem, mas a **cabeça** treinada em adultos não. O que transfere é a representação, não a decisão.
  3. **Ajustar a rede inteira (F) não ganha da sonda linear (L).** Com um só hospital de treino, o ajuste fino pode reaprender detalhes do aparelho de origem, que é justamente o que se quer evitar.
  4. **O sentido K→V continua difícil** (0,74 no melhor caso): o Kermany sozinho não ensina o suficiente para o VinDr. Por isso a 5C.2e treina com os dois hospitais.
- **Verificação:** 592 testes Python (2 novos: a receita de F difere de R só na rede; regra de escolha com duas validações), 0 falhas; `ruff` limpo.
- **Consequência para o teste final (D5C.5):** o vencedor usa a TorchXRayVision, que viu o RSNA no pré-treino (inclusive o rótulo de pneumonia). Pela regra proposta, as crianças do RSNA ficam só descritivas. Surge uma opção que não depende de dados novos: o modelo L treinado **só no Kermany** nunca viu o VinDr. Para ele, o teste do VinDr (nunca usado para escolher nada na 5C) mede um hospital novo, numa leitura única pré-registrada. O modelo final (Kermany + VinDr, 5C.2e) seria medido no mesmo teste como adaptação local. A ressalva é que o teste já foi lido na 5.9d e na 5.9e, por outros modelos.
- **Mensagem para o artigo:** num problema em que o mesmo modelo cai de 0,99 para 0,70 ao trocar de hospital, escolher a receita pelo desempenho **no hospital que ficou de fora** muda a decisão. A rede pré-treinada em radiografias de adultos de vários hospitais, usada só como extratora de traços com uma regressão logística por cima, generaliza melhor que o ajuste fino a partir do ImageNet. Isso está de acordo com Gulrajani & Lopez-Paz (2021), segundo quem o método de escolha faz parte do algoritmo.

### 2.57 Recorte do campo pulmonar na sonda linear (Etapa 5C.2c, D5C.7–D5C.8)
- **Decisão do teste final (D5C.5, gate da 5C.2b, 2026-12-05):** o discente aprovou a combinação recomendada:
  - teste principal de hospital novo: a receita vencedora treinada só no Kermany, lida uma vez no teste do VinDr, com a ressalva de que esse teste já foi lido na 5.9d e na 5.9e;
  - modelo final (Kermany + VinDr), medido no mesmo teste como adaptação local;
  - crianças do RSNA só descritivas;
  - BRAX como confirmação, se o acesso sair a tempo.

  Os critérios ficam para a 5C.1c, antes de qualquer leitura.
- **Por que recortar:** no VinDr o Grad-CAM do módulo pediátrico apontou o abdome (5.9d), e os atalhos do Kermany estavam nas bordas e na proporção (T29, T30). Redes de radiografia aprendem o hospital por detalhes fora dos pulmões (Zech et al. 2018; DeGrave, Janizek & Lee 2021).
- **Segmentação:** PSPNet da TorchXRayVision (Zhao et al. 2017), treinada com as anotações anatômicas do ChestX-Det (Lian et al. 2021; imagens do NIH, que já está no pré-treino de L).
  - Peso `pspnet_chestxray_best_model_4.pth`: 272.988.989 bytes, SHA-256 `019b167e…c044fc`, registrado no primeiro download.
  - Entrada: cache de 256 px ampliado para 512 px. Máscara: `logit > 0` nos canais dos dois pulmões. Cada pulmão é o maior componente conexo da sua máscara.
  - Código: `src/tcc_diag/vision/lung_crop.py`; fases `recorte_*` de `scripts/run_5c2.py`.
- **Ordem do pré-registro:**
  1. Às 02:30:00 foram congeladas as regras operacionais (`5c2c_criterios.json`). Uma máscara é plausível se tem dois pulmões, cada um com ≥ 2% da imagem e do lado certo, e área somada entre 10% e 70%. O recorte só entra se ≥ 95% dos treinos de cada hospital forem plausíveis. Lc é um quadrado em volta dos pulmões, com 10% de margem.
  2. Às 02:30:12 começou a segmentação.
  3. Às 02:57:41 foi congelado o adendo.
  4. Às 02:57:58 começou a primeira AUC com recorte.
- **Controle de qualidade (aprovado; `5c2c_controle.json`):**

  | conjunto | n | plausíveis | normais | pneumonias | área mediana dos pulmões | lado mediano do quadrado |
  |---|---|---|---|---|---|---|
  | treino do Kermany | 4.719 | 99,0% | 99,9% | 98,7% | 35% | 251 px |
  | validação do Kermany | 825 | 98,7% | 100% | 98,2% | 35% | 250,5 px |
  | treino do VinDr | 5.187 | **96,1%** | 97,5% | 88,1% | 23% | 238 px |
  | validação do VinDr | 863 | 95,4% | 96,9% | 87,1% | 22% | 239 px |

  - No Kermany, quase todas as falhas são pneumonias com um pulmão apagado pela consolidação (42 com um pulmão faltando).
  - No VinDr, a maioria das falhas é de área fora da faixa (197). São bebês radiografados de corpo inteiro, com pulmões em menos de 10% da imagem.
  - Nenhuma máscara teve os lados trocados nos treinos.
- **Adendo (D5C.7), antes de qualquer AUC com recorte:** as grades de exemplos do treino mostraram que o quadrado quase não recorta. O lado mediano ficou em 251 de 256 px no Kermany, e no VinDr o quadrado manteve boa parte do abdome. O motivo é que o cache já é quadrado e os dois pulmões são mais largos que altos, então o lado do quadrado sai da largura.
  - Foi acrescentado o candidato **Lj**: a caixa justa dos dois pulmões com 10% de margem, reduzida para 224 × 224 (`5c2c_criterios_adendo.json`). Ordem: L < Lc < Lj. L e Lc continuaram como pré-registrados.
  - Ressalva registrada no adendo: a caixa justa estica cada radiografia de um jeito, e a proporção já foi atalho no Kermany (T29). Por isso Lj ficou por último na ordem.
- **Resultado** (AUC no hospital de fora; mesma regra de 1 EP da 5C.2b; `5c2c_recorte_resumo.json`):

| candidato | K→V | V→K | nota | diferença para o melhor (IC 95%) | equivalente |
|---|---|---|---|---|---|
| L: sem recorte (reproduz a 5C.2b) | 0,737 | 0,895 | 0,816 | 0,025 (−0,000 a 0,050) | não |
| Lc: quadrado (pré-registrado) | 0,714 | 0,892 | 0,803 | 0,039 (0,014–0,063) | não |
| **Lj: caixa justa (adendo)** | **0,759** | **0,924** | **0,842** | melhor | **escolhido** |

  - Limiar da regra: 0,842 − 0,013 = 0,828. L fica abaixo dele, então **Lj é o vencedor pela regra (D5C.8)**.
  - O ganho é pequeno, e o intervalo da diferença para L encosta no zero (−0,00002). É o resultado mais frágil da Fase 5C até aqui.
  - **No hospital de origem (descritivo), Lj perde um pouco:** Kermany 0,989 contra 0,994 de L; VinDr 0,826 contra 0,833. Fora dele, ganha nos dois sentidos (+0,021 e +0,029). É o padrão esperado quando se tira da entrada algo que só servia para o hospital de origem: um pouco menos de acerto em casa e mais fora.
  - **Só nas imagens plausíveis da medida (descritivo):** L 0,720 e Lj 0,748 (K→V, 823 imagens); L 0,894 e Lj 0,923 (V→K, 814 imagens). Logo, o ganho não vem das imagens que entraram inteiras. Isso importa porque, no VinDr, as pneumonias falham mais no controle (88% contra 97,5% de plausíveis), e "entrar inteira" poderia virar um novo atalho.
  - O quadrado pré-registrado (Lc) piorou um pouco, sem ganho em nenhum sentido. O que ajuda é tirar o abdome e as bordas, não só "recortar".
- **Leitura:**
  1. **Tirar o que está fora dos pulmões ajuda a generalizar, mas pouco.** Do K→V para o V→K, o ganho é de 0,02 a 0,03 de AUC. A troca de rede (5C.2b) deu 0,09.
  2. **O resultado depende de como se recorta:** com a regra pré-registrada (Lc) não houve ganho. A caixa justa veio de um adendo feito depois de ver as caixas do treino (não as AUCs). É honesto declarar isso; a estimativa final só sai do teste da 5C.3.
  3. **Custo para a ferramenta:** a segmentação passa a fazer parte da inferência. São mais 68 milhões de parâmetros e 273 MB; num lote de 16 na GPU, foram cerca de 0,26 s por imagem. Também é preciso decidir o que fazer quando a máscara é implausível. Hoje essas imagens entram inteiras. Na ferramenta, uma máscara implausível é um sinal natural de radiografia fora do padrão (por exemplo, corpo inteiro de bebê). Decisão na 7.8c.
- **Figuras:** `reports/figures/5c2c_recorte_kermany.png` (versionada; quadrado tracejado, caixa justa contínua, pulmões em verde e amarelo). A do VinDr fica fora do git (termo de uso).
- **Verificação:** 600 testes Python (8 novos em `tests/test_vision_lung_crop.py`), 0 falhas; `ruff` limpo. Os testes novos cobrem:
  - maior componente;
  - regras de plausibilidade;
  - geometria do quadrado e da caixa justa;
  - imagem reprovada entra inteira;
  - recorte da imagem inteira igual ao carregador do projeto;
  - canais da PSPNet e coerência dos critérios;
  - SHA-256 do peso.
- **Mensagem para o artigo:** o recorte do campo pulmonar teve efeito pequeno e dependente da forma do recorte. A regra pré-registrada (quadrado) não ajudou. A caixa justa, acrescentada antes de qualquer AUC, ganhou 0,025 na média dos dois sentidos, com intervalo encostando no zero. A troca do pré-treino (ImageNet → radiografias de vários hospitais) continua sendo o fator principal.
---

### 2.58 Aumentação que imita outros aparelhos na sonda linear (Etapa 5C.2d, D5C.9)
- **Decisão no gate da 5C.2c (2026-12-05):** o discente aprovou Lj e pediu a opção que trouxesse mais qualidade e confiabilidade. A 5C.2d foi feita em vez de pulada: testar sob a mesma régua custa cerca de 15 min de GPU, e a regra de 1 EP só troca Lj se a aumentação ganhar com folga. Se não ganhar, a pergunta do plano (opção (c) da 5C.2) fica respondida em vez de aberta.
- **Adaptação ao vencedor:** Lj não é treinável de ponta a ponta (a TorchXRayVision fica congelada; só a regressão logística aprende). A aumentação entra pelos traços:
  - cada imagem de treino gera 4 cópias alteradas;
  - a rede congelada extrai os traços de cada cópia;
  - a regressão é ajustada com a original mais as 4 cópias;
  - parada e medida ficam sem alteração.
- **Transformações** (Shorten & Khoshgoftaar 2019: ruído, p. 8; cor, p. 9; nitidez e borramento, p. 11; empilhadas como em Zhang et al. 2020). Ordem de aplicação:
  1. **Enquadramento:** cada lado da caixa justa deslocado, com margem efetiva entre 5% e 20%. Sempre aplicado.
  2. Redução para 224 px.
  3. **Gama:** γ log-uniforme entre 0,7 e 1,4.
  4. **Contraste:** fator entre 0,7 e 1,3.
  5. **Borramento ou nitidez:** borramento gaussiano σ entre 0,5 e 1,5 px, ou nitidez x + a·(x − borrada), com a entre 0,5 e 1,5.
  6. **Ruído gaussiano:** σ entre 0,005 e 0,03.

  Cada transformação fotométrica (3 a 6) entra com probabilidade 1/2. Cada cópia tem o próprio gerador, semeado por (semente, cópia, imagem), e sai igual em qualquer ordem de leitura. Sementes 42, 43 e 44: três leituras de La, como nos candidatos treinados da 5C.2b.
- **Cuidado metodológico: validação cruzada agrupada.** O C da regressão é escolhido por CV de 5 folds no treino. Com cópias, uma imagem e suas cópias precisam cair no mesmo fold; senão o fold de validação vê "a mesma radiografia" e a AUC interna fica otimista. Os folds de La usam `StratifiedGroupKFold`. Um teste com rótulos sorteados mostra o tamanho do problema: com cópias espalhadas pelos folds, a AUC interna passa de 0,9; agrupando, volta para perto de 0,5.
- **Ordem do pré-registro:**
  1. A grade de cópias do treino do Kermany (`5c2d_aumentacao_kermany.png`) foi conferida às 10:42, antes de congelar. As cópias variam sem apagar a anatomia.
  2. Os critérios foram congelados às 10:43:22 (`5c2d_criterios.json`, com as faixas numéricas).
  3. A avaliação começou às 10:43:33.
  4. Lj reproduziu exatamente a nota da 5C.2c.
- **Resultado** (AUC no hospital de fora; regra de 1 EP; `5c2d_aumentacao_resumo.json`):

| candidato | K→V | V→K | nota | diferença para o melhor (IC 95%) | escolha |
|---|---|---|---|---|---|
| **Lj: caixa justa (vencedor da 5C.2c)** | 0,759 | **0,924** | **0,842** | melhor | **escolhido** |
| La: Lj + cópias aumentadas no treino | **0,781** | 0,860 | 0,820 | 0,021 (0,006–0,036) | abaixo do limiar (0,828) |

  - **Lj continua vencedor (D5C.9).** Desta vez o intervalo da diferença não encosta no zero: La é pior na média.
  - **O efeito é assimétrico e estável entre as sementes:**
    - K→V: La ganha nas três sementes (0,776, 0,778, 0,787; Lj 0,759);
    - V→K: La perde nas três (0,864, 0,864, 0,853; Lj 0,924).
  - **Só nas imagens plausíveis** (descritivo): o mesmo padrão. K→V: Lj 0,748, La 0,768. V→K: Lj 0,923, La 0,859.
  - **No hospital de origem** (descritivo), quase nada muda: Kermany 0,989 nos dois; VinDr 0,826 (Lj) e 0,823 (La).
  - **C escolhido:**
    - K→V: 0,01 a 0,03 em La, contra 0,01 em Lj;
    - V→K: 0,001 nos dois, o mais regularizado da grade com bom desempenho. O treino do VinDr é difícil (AUC interna 0,82).
- **Leitura (hipótese, não testada):** a aumentação empurra as imagens na direção de "pior qualidade" (ruído, borramento, menos contraste).
  - Isso ajuda quando o hospital novo é mais heterogêneo que o de treino (Kermany → VinDr, vários aparelhos).
  - Atrapalha quando o hospital novo é mais limpo e uniforme (VinDr → Kermany). As cópias são 4 de cada 5 linhas do treino, então a regressão passa a se ajustar mais à distribuição das cópias do que à das imagens reais.
  - A aumentação "que imita outros aparelhos" só ajuda se imitar os aparelhos certos, e isso não se sabe antes de ver o hospital novo.
- **Tentação registrada e não seguida:** o teste principal da D5C.5 é justamente o sentido K→V (treino só no Kermany, teste do VinDr), e nesse sentido La ganha. Trocar a regra agora para "escolher pelo sentido do teste" seria uma decisão tomada depois de ver o resultado (caminho bifurcado). A regra pré-registrada é a média dos dois sentidos, e por ela Lj vence. O ganho de La no K→V fica registrado como descritivo.
- **Custo:**
  - GPU: cerca de 119 mil cópias em 9 min, pico de 61 °C;
  - regressões na CPU: 4 min;
  - avaliação inteira: 16 min.
- **Verificação:** 605 testes Python (5 novos em `tests/test_vision_device_aug.py`), 0 falhas; `ruff` limpo. Os testes novos cobrem:
  - reprodutibilidade das cópias (mesma semente, mesma cópia);
  - cópias diferentes entre si e entre sementes;
  - caixa sempre dentro da imagem;
  - identidade com as transformações desligadas;
  - CV agrupada contra cópias vazando entre folds;
  - critérios cobrindo as cinco transformações pré-registradas.
- **Mensagem para o artigo:** a aumentação que imita outros aparelhos não é um ganho gratuito. Avaliada nos dois sentidos, ajudou num e prejudicou mais no outro. Medir só no sentido K→V levaria à conclusão oposta. Isso reforça o uso de mais de um hospital de fora na escolha (Gulrajani & Lopez-Paz 2021) e mostra o valor de fixar a regra antes.
### 2.59 Modelo final com os dois hospitais e o seu limiar (Etapa 5C.2e, D5C.10)
- **Regra (congelada em 2026-12-04, antes de qualquer treino da 5C.2):** a receita vencedora treinada com Kermany + VinDr (treinos somados); limiar = o menor entre os dois limiares que dão sensibilidade ≥ 0,90 em cada validação.
- **Leitura operacional para Lj** (`5c2e_criterios.json`, congelado às 12:50:09; treino iniciado às 12:50:20):
  - a sonda linear não tem parada antecipada. O C é escolhido por validação cruzada no treino somado (9.906 imagens), como em L e Lj. As duas validações não entram no ajuste;
  - limiar de cada hospital = a maior margem com sensibilidade ≥ 0,90 na sua validação; limiar final = o menor dos dois;
  - AUC sempre por hospital, nunca nas validações somadas. Zech et al. (2018, p. 8 e p. 11) mostram que, com prevalências diferentes, a AUC somada premia o modelo que reconhece o hospital: 0,931 somada contra 0,805 e 0,733 dentro de cada hospital. Um modelo trivial, que só usa a prevalência do hospital, chegou a 0,861 (p. 8). Fixar o limiar pela sensibilidade-alvo em cada conjunto, como numa triagem, é o que eles fazem (p. 6, com 95%).
- **Conferência:** Lj treinado só no Kermany e só no VinDr reproduz exatamente as AUCs da 5C.2d (K→V 0,758654; V→K 0,924350). Os traços são os mesmos.
- **Modelo final:** C = 0,01 (o mesmo dos modelos de um hospital só no K→V); AUC interna 0,956 (otimista: a validação cruzada mistura hospitais e, no Kermany, pacientes).
- **AUC dentro de cada hospital** (validações; IC 95% por *bootstrap*):

| validação | modelo final (Kermany + VinDr) | modelo só do próprio hospital |
|---|---|---|
| Kermany (825; 603 pneumonias) | 0,987 (0,980–0,992) | 0,989 |
| VinDr (863; 132 pneumonias) | 0,819 (0,778–0,859) | 0,826 |

  Somar os treinos não custa nada que se possa medir em cada hospital. É a mesma conclusão da 5.9e com a EfficientNet (o modelo somado não esquece o Kermany). Esse número é de adaptação local (os dois hospitais estão no treino), não de generalização.
- **O limiar mostra o problema que a AUC esconde:**
  - limiar que dá 90% de sensibilidade: **+1,55 no Kermany** e **−3,11 no VinDr**. São 4,7 unidades de log-odds de distância;
  - a regra escolhe o menor, −3,11 (probabilidade 0,043). O VinDr define o limiar em 100% das 2.000 reamostragens;
  - ponto de operação em cada validação:

| validação | no limiar final (−3,11) | na margem 0 (p = 0,5) | no limiar do próprio hospital |
|---|---|---|---|
| Kermany | sens. 1,00; esp. 0,35 | sens. 0,97; esp. 0,90 | sens. 0,90; esp. 0,96 |
| VinDr | sens. 0,90; esp. 0,42; VPP 0,22; VPN 0,96 | sens. 0,36; esp. 0,97 | (é o limiar final) |

  - **onde está a diferença:** os negativos têm margens parecidas nos dois hospitais (medianas −2,50 e −2,76). Quem muda são as pneumonias: no VinDr, a rede dá margens baixas a muitas delas. Na margem 0, só 36% das pneumonias do VinDr passam, contra 97% no Kermany. Duas leituras possíveis, não testadas: as pneumonias do VinDr são mais sutis, ou o rótulo do VinDr chama de pneumonia achados que a rede não associa à doença;
  - **o limiar é incerto:** com 132 pneumonias, o IC 95% do limiar vai de −3,32 a −2,66. Nesses extremos, a sensibilidade no VinDr seria 0,95 e 0,84. A sensibilidade de 0,90 vale por construção nas imagens em que o limiar foi escolhido, e pode não se repetir no teste.
- **Escala do atalho do hospital** (Zech et al. 2018): nas nossas validações somadas, o modelo trivial que só usa a prevalência do treino de cada hospital (73,6% e 15,2%) tem AUC 0,794. O modelo final teria 0,960 somado, número que não deve ser usado: ele mistura a capacidade de ordenar dentro do hospital com a diferença de prevalência.
- **Folds agrupados por paciente** (descritivo): agrupando as imagens do mesmo paciente do Kermany (7.790 grupos no treino somado), o C escolhido cai de 0,01 para 0,003. As AUCs nas validações quase não mudam (0,986 e 0,822). A receita congelada (folds só estratificados) fica: o efeito do agrupamento é desprezível.
- **Calibração** (descritivo): Brier 0,037 no Kermany e 0,095 no VinDr. A probabilidade exibida na ferramenta é decidida na 5C.4.
- **Artefatos** (`models/xray/candidato_5c/`; `.npz` só com números, fora do git; `.json` versionado com o SHA-256 do `.npz`, da TorchXRayVision e do PSPNet):
  - `lj_kermany_vindr`: modelo final, com o limiar −3,1094 (SHA-256 `d72b7659…`);
  - `lj_kermany`: sentido K→V, o modelo do teste principal de hospital novo (D5C.5, item 1), sem limiar. O limiar dele é fixado na 5C.1c, antes da leitura (SHA-256 `82c50853…`);
  - relidos do disco, os dois dão as mesmas margens que o modelo ajustado (diferença máxima 6·10⁻⁷, arredondamento dos traços em float32).
  Nenhum dos dois troca o módulo da ferramenta; a decisão é da 5C.4.
- **Custo:** traços na GPU em 2 min (pico de 47 °C); regressões e *bootstrap* na CPU em 1 min.
- **Verificação:** 610 testes Python (5 novos em `tests/test_vision_pooled_probe.py`), 0 falhas; `ruff` limpo. Os testes novos cobrem:
  - o limiar é o maior que atinge a meta;
  - o limiar final é o menor e atinge a meta nos dois hospitais;
  - contagens do ponto de operação;
  - artefato relido igual ao ajustado e recusado se o `.npz` for alterado;
  - critérios coerentes com a regra de 2026-12-04.
- **Consequência para a 5C.1c (a decidir no gate, antes de qualquer leitura de teste):** a escala da margem depende do hospital. O teste principal lê o modelo do Kermany no VinDr, e o limiar de 90% do Kermany (+1,55 neste modelo) daria sensibilidade muito baixa no VinDr. Por isso a métrica principal desse teste deve ser a AUC, que não depende do limiar, e os pontos de operação devem ficar como secundários, todos fixados antes. A 7.8c (validação local com limiar local sugerido) deixa de ser um cuidado extra: passa a ser condição para usar o módulo num hospital novo.
- **Mensagem para o artigo:** somar hospitais no treino preserva a capacidade de ordenar dentro de cada um, mas não dá uma escala comum. O mesmo número (margem ou probabilidade) significa coisas diferentes em cada hospital, e um limiar único escolhido para proteger a sensibilidade no hospital mais difícil derruba a especificidade no mais fácil de 0,96 (com o limiar do próprio hospital) para 0,35. A AUC por hospital e o ponto de operação por hospital precisam ser relatados juntos; a AUC somada esconde o problema.

### 2.60 Pré-registro do teste final da Fase 5C (Etapa 5C.1c, D5C.11)
- **Base:** D5C.5 (combinação escolhida pelo discente) e o gate da 5C.2e ("Aprovado, pode seguir com a 5C.1c e a recomendação"). Como a margem tem escala diferente em cada hospital (D5C.10), a **métrica principal é a AUC**, que não depende de limiar; os pontos de operação são secundários e ficaram todos fixados antes.
- **Congelado às 13:40:10** (`reports/metrics/5c1c_criterios_teste_final.json`), antes de qualquer leitura de teste. O documento guarda o SHA-256 dos dois modelos Lj e dos arquivos de predição dos comparadores (5.9b, 5.9d e 5.9e), para que nada seja recalculado depois.
- **Único número calculado nesta etapa:** o limiar do `lj_kermany`, o modelo só do Kermany. É a maior margem com sensibilidade ≥ 0,90 na validação do Kermany, o único hospital que esse modelo conhece: **+1,866** (lá, sensibilidade 0,90 e especificidade 0,98).
- **Leituras previstas para a 5C.3:**

| leitura | modelo | dados | papel |
|---|---|---|---|
| 1. hospital novo (principal) | `lj_kermany` | teste do VinDr, 1.073 imagens (170 pneumonias), todas | AUC com IC; **H1:** AUC maior que a do `coorte_54c` (0,698) nas mesmas imagens, DeLong pareado p < 0,05 |
| 2. adaptação local | `lj_kermany_vindr` (limiar −3,109) | teste do VinDr sem as 101 imagens com duplicata no treino (972; 168 pneumonias; regra D5.78); todas como secundária | AUC com IC; comparação com `kermany_vindr` (0,846) e `coorte_54c`, com Holm; descritiva |
| 3. Kermany | os dois modelos Lj | metade B do teste oficial (312 imagens; 213 pacientes) | AUC (*bootstrap* de pacientes); comparação com `coorte_54c` (0,988); pontos de operação |
| 4. crianças do RSNA | os dois modelos Lj | 1.276 com idade < 18: opacidade 385 contra normal 462 ("não normal" 429 à parte) | só descritivo: o RSNA está no pré-treino da TorchXRayVision |
| 5. BRAX | os dois modelos Lj | frontais de faixas inteiramente abaixo de 18 anos; Pneumonia 1 contra No Finding | só se o acesso sair; confirmatória com ≥ 30 pneumonias |

- **Classificação:** a mesma régua da 5.9d e da 5.9e, para comparar com a EfficientNet sem régua nova. Aprovado = AUC ≥ 0,90, sensibilidade ≥ 0,85 e especificidade ≥ 0,70 no limiar principal; parcial = AUC ≥ 0,80; reprovado = AUC < 0,80.
- **Descritivo:** plausibilidade da segmentação nos testes, por classe; faixas de idade e outros grupos do VinDr; Grad-CAM dos dois modelos Lj nas 162 pneumonias com caixa, mapeado de volta para a imagem inteira (*pointing game*, energia na caixa, pico no abdome; antes 0,000 na 5.9d e 0,420 na 5.9e); Brier e ECE.
- **Substituição na ferramenta** (decidida na 5C.4 pela regra fixada aqui; candidato `lj_kermany_vindr` no limiar −3,109):
  - S1: H1 confirmada (a receita nova generaliza melhor que a atual);
  - S2: AUC ≥ 0,95 na metade B (regra D5.80, da 5.9e);
  - S3: aprovado no teste do VinDr (regra D5.80);
  - S4: no mesmo limiar, sensibilidade ≥ 0,85 e especificidade ≥ 0,70 na metade B. É nova: a 5.9e e a 5C.2e mostraram que um limiar único pode não servir aos dois hospitais;
  - S1 a S4 → substitui. Só então a 5C.4 refaz o detector de domínio para a nova rede, o Grad-CAM, o *model card* e confere a latência (antes previsto na 5C.3; sem substituição, o trabalho seria inútil);
  - S1 a S3 sem S4 → não substitui; o limiar por população vai ao discente e exigiria novo pré-registro;
  - qualquer outro caso → nada muda.
- **O que a validação já sugere (registrado antes da leitura, para não haver surpresa conveniente):**
  - leitura 1: a validação deu 0,759. Se o teste repetir, H1 tende a se confirmar (contra 0,698), mas pela régua o resultado ainda seria "reprovado" (< 0,80);
  - leitura 2: a validação deu 0,819, o que seria "parcial". S3 falharia, e o desfecho mais provável é "não substitui", como na 5.9e;
  - a contribuição esperada da 5C é, portanto, medir quanto a receita nova generaliza melhor, não trocar o modelo da ferramenta. Se o teste surpreender, a regra decide da mesma forma.
- **Verificação:** 613 testes Python (3 novos em `tests/test_vision_final_test.py`: régua igual à da 5.9e, as quatro condições de substituição e o documento completo), 0 falhas; `ruff` limpo. As contagens congeladas (1.073/170, 972/168, 312, 1.276) foram conferidas nos arquivos antes do congelamento.
- **Mensagem para o artigo:** o teste final foi fixado com a métrica, a hipótese, os comparadores (por SHA-256), a régua e a regra de decisão antes da leitura. Inclui o desfecho que a validação torna mais provável, para que um resultado ruim não possa ser reinterpretado depois.

### 2.61 Leitura única do teste final da Fase 5C (Etapa 5C.3, D5C.12)
- **Ordem cumprida, com horários:**
  - pré-registro congelado às 13:40:10;
  - fase sem rótulos das 16:18:36 às 16:31:39. Os três conjuntos de teste foram montados só com identificador e caminho. A fase gravou a segmentação, as margens dos dois modelos e o Grad-CAM nativo (7 × 7) de todas as 1.397 imagens do teste do VinDr;
  - manifesto com o SHA-256 desses arquivos congelado às 16:31:40;
  - rótulos lidos às 16:32:05, numa única leitura.
- **Conferências: 13 de 13 passaram.** Antes dos rótulos, foram conferidos os SHA-256:
  - dos modelos, iguais aos do pré-registro;
  - dos comparadores;
  - das próprias margens.

  Depois dos rótulos:
  - as contagens 1.073/170 e 972/168 bateram com o pré-registro;
  - os comparadores reproduziram as AUCs publicadas (0,698; 0,988; 0,846; 0,855);
  - o Grad-CAM foi feito nas mesmas 162 pneumonias com caixa da 5.9d e da 5.9e.
- **Código:**
  - `src/tcc_diag/vision/final_reading.py`;
  - `scripts/run_5c3.py`, fases `margens`, `ler` e `figura` (esta só redesenha);
  - resumo em `reports/metrics/5c3_teste_final_resumo.json`;
  - figura `reports/figures/5c3_teste_final.png`, sem radiografias;
  - predições por imagem em `data/`, fora do git.

| leitura | modelo | AUC (IC 95%) | limiar principal: sens. / esp. | classificação |
|---|---|---|---|---|
| 1. hospital novo, VinDr (1.073) | `lj_kermany` | **0,768** (0,729–0,806) | +1,866: 0,088 / 0,986 | reprovado |
| 2. adaptação local, VinDr sem duplicatas (972) | `lj_kermany_vindr` | **0,823** (0,787–0,856) | −3,109: 0,935 / 0,419 | parcial |
| 2′. VinDr, todas (secundária) | `lj_kermany_vindr` | 0,826 (0,791–0,860) | −3,109: 0,929 / 0,440 | parcial |
| 3. Kermany, metade B (312) | `lj_kermany_vindr` | 0,980 (0,966–0,991) | −3,109: 1,000 / 0,299 | — |
| 3. Kermany, metade B | `lj_kermany` | 0,984 (0,971–0,993) | +1,866: 0,949 / 0,915 | — |
| 4. crianças do RSNA (descritivo) | `lj_kermany` / `lj_kermany_vindr` | 0,895 / 0,923 | — | — |

- **H1 confirmada.** A receita nova, treinada só no Kermany, ordena melhor os casos do hospital novo do que o modelo atual da ferramenta:
  - AUC 0,768 contra 0,698 nas mesmas 1.073 imagens;
  - diferença +0,070 (IC por *bootstrap* pareado 0,029–0,113), DeLong p = 0,0013;
  - a validação previa 0,759, que caiu dentro do IC.
- **Mas o limiar não viaja.** No limiar do Kermany, o modelo novo acha só 15 das 170 pneumonias do VinDr (sensibilidade 0,088). É exatamente a sensibilidade do `coorte_54c` na 5.9d: a ordem dos casos melhorou, mas a escala da margem continua presa ao hospital de origem. Para achar 90% das pneumonias no próprio teste (oráculo, só diagnóstico), o limiar teria de cair para −6,31, com especificidade 0,37. A calibração piora fora de casa: ECE 0,109, contra 0,039 do modelo adaptado.
- **Adaptação local (leitura 2):**
  - "parcial": AUC acima de 0,80, mas especificidade 0,42 no limiar −3,109;
  - empata com a EfficientNet adaptada da 5.9e: −0,023, IC −0,050 a 0,004, p de Holm 0,097. Com todas as 1.073 imagens a EfficientNet fica um pouco acima (−0,028; p = 0,036), mas essa análise é secundária;
  - +0,131 sobre o `coorte_54c`.
- **Kermany (leitura 3):**
  - os dois modelos Lj empatam com o `coorte_54c`: 0,980 e 0,984 contra 0,988, DeLong p = 0,29 e 0,57;
  - no limiar −3,109, o modelo final acerta todas as pneumonias, mas só 30% dos normais;
  - no limiar do Kermany, teria sensibilidade 0,90 e especificidade 0,92.
- **Decisão pela regra pré-registrada:**

  | condição | resultado | ok? |
  |---|---|---|
  | S1: H1 confirmada | confirmada | ✅ |
  | S2: AUC ≥ 0,95 na metade B | 0,980 | ✅ |
  | S3: aprovado no VinDr | parcial | ❌ |
  | S4: limiar −3,109 serve na metade B | especificidade 0,30 | ❌ |

  → **não substitui**. O `coorte_54c` continua na ferramenta, e o aviso da D5.73 continua. É o desfecho que o pré-registro apontava como o mais provável.
- **Descritivo:**
  - **Segmentação:** plausível em 87% das pneumonias e em 98% dos "sem achados" do VinDr (a opacidade esconde o pulmão; T41). Só nas plausíveis, a AUC é a mesma (0,766 e 0,818): a falha da segmentação não está dando o resultado.
  - **Idade:** o ganho aparece nas duas faixas com casos suficientes:

    | faixa | `lj_kermany` | `lj_kermany_vindr` | `coorte_54c` |
    |---|---|---|---|
    | < 1 ano | 0,698 | 0,763 | 0,622 |
    | 1–5 anos | 0,794 | 0,843 | 0,668 |

  - **Especificidade:** no limiar −3,109, o modelo final também sinaliza 85% das bronquiolites, 75% das bronquites, 65% das outras doenças e 56% dos "sem achados" (todas as idades). Ele é um detector de radiografia alterada, não específico de pneumonia, como o adaptado da 5.9e (D5.81).
  - **Grad-CAM** nas 162 pneumonias com caixa, mapa devolvido à imagem inteira:

    | modelo | *pointing game* | energia na caixa | pico no terço inferior |
    |---|---|---|---|
    | `lj_kermany` | 0,296 | 0,133 | 4% |
    | `lj_kermany_vindr` | 0,451 | 0,228 | 4% |
    | `coorte_54c` (5.9d) | 0,000 | 0,022 | 72% |
    | `kermany_vindr` (5.9e) | 0,420 | 0,161 | 12% |
    | acaso | 0,053 | — | — |

    Ressalva: o recorte tira o abdome da entrada, então parte da queda do pico no abdome vem do próprio recorte (T45).
  - **Crianças do RSNA:** AUC 0,895 e 0,923, com AP 0,81–0,86 e PA 0,87–0,88. Só descritivo: o RSNA está no pré-treino da TorchXRayVision.
  - **Grad-CAM e margem:** as margens refeitas pelo caminho do Grad-CAM diferem das gravadas em no máximo 0,016 (precisão de 32 bits na GPU; a decisão usa as margens gravadas).
- **Verificação:** 620 testes Python (7 novos em `tests/test_vision_final_reading.py`), 0 falhas; `ruff` limpo. Os testes conferem:
  - que a margem pelo caminho do Grad-CAM é a da sonda;
  - que o mapa cai dentro do recorte;
  - as medidas de localização;
  - o *bootstrap* pareado e a H1;
  - que os conjuntos da fase sem rótulos não têm rótulo.
- **Mensagem para o artigo:** num teste pré-registrado, uma rede pré-treinada em radiografias de vários hospitais, com recorte dos pulmões e só uma regressão logística treinada no Kermany, generaliza melhor para um hospital novo do que a EfficientNet ajustada: +0,07 de AUC, p = 0,001. Mesmo assim, fica longe do uso clínico (0,77). O limiar do hospital de origem falha por completo no hospital novo. A adaptação local leva a AUC a 0,82, igual à da EfficientNet adaptada; nenhuma das duas atinge a régua. O resultado reforça que um modelo de raio-X pediátrico precisa de calibração e limiar locais (7.8c) antes de ser usado num hospital novo.

### 2.62 Consolidação da Fase 5C (Etapa 5C.4, D5C.13)
- **Pergunta do discente no gate da 5C.3:** "S3 e S4 não chegaram a resultado viável; não há como melhorar?" A resposta separa as duas condições, porque as causas são diferentes.
- **S4 é um problema de limiar.** O modelo final ordena bem o Kermany (AUC 0,98), mas o limiar único −3,109 fica no ponto do VinDr. Com o limiar do próprio Kermany (+1,866, fixado antes do teste), a metade B dá sensibilidade 0,90 e especificidade 0,92. O conserto é um limiar por hospital, ajustado numa amostra local rotulada. Passa a ser requisito da 7.8c, com regra pré-registrada e um perfil por hospital.
- **S3 é um problema de discriminação, não de limiar.** Com as margens já gravadas, calculei como descrição *post hoc* (`scripts/run_5c3.py --fase teto`, `reports/metrics/5c4_teto_descritivo.json`) a melhor especificidade possível no teste do VinDr, escolhendo o limiar no próprio teste (oráculo).

| modelo (VinDr sem duplicatas, 972) | AUC | melhor esp. com sens. ≥ 0,85 | melhor esp. com sens. ≥ 0,90 |
|---|---|---|---|
| `coorte_54c` (ferramenta) | 0,692 | 0,357 | 0,285 |
| `lj_kermany` (só Kermany) | 0,764 | 0,507 | 0,351 |
| `lj_kermany_vindr` (modelo final) | 0,823 | 0,553 | 0,473 |
| `kermany_vindr` (EfficientNet adaptada, 5.9e) | 0,846 | 0,673 | 0,531 |

  Nenhum modelo chega a especificidade 0,70 com sensibilidade 0,85, nem com o limiar ideal. Para "aprovado" no VinDr, falta ordenar melhor os casos (AUC perto de 0,90). Isso não muda a D5C.12: o cálculo não escolhe nada.
- **Possível teto para todos os modelos:**
  - o rótulo do VinDr vem de um só radiologista;
  - a pneumonia infantil se confunde no raio-X com bronquiolite e bronquite (a concordância entre leitores é moderada; padrão da OMS, Cherian et al. 2005, a conferir);
  - nos menores de 1 ano, a AUC do modelo final é de 0,76.

  A régua (AUC ≥ 0,90) foi herdada da 5.9d (T44) e não foi mudada depois do resultado.
- **Caminho para melhorar (5C.5, condicional):** um ciclo novo, pré-registrado, escolhido só nas validações:
  1. conjunto da sonda Lj com a EfficientNet adaptada (famílias diferentes);
  2. ajuste fino da TorchXRayVision com o recorte e os dois hospitais.

  O teste seria só no BRAX: o do VinDr está gasto (T45). Só acontece se o acesso ao BRAX sair e houver tempo.
- **Ferramenta:**
  - o `coorte_54c` continua;
  - o *model card* e o manifesto do módulo pediátrico foram regerados pelo script de exportação. A primeira limitação, que aparece na página "Modelos e evidências", agora registra que nenhuma alternativa testada (5.9e e 5C) atingiu os critérios; a nota de retorno cita o limiar que não viaja; D5C.12 entrou nas decisões;
  - pesos (SHA-256) e predições de referência idênticos; paridade com o experimento igual.
- **Defeito antigo corrigido:** a exportação calculava o aviso de proporção com `x or y`. Desde a 7.2, `out_of_range` devolve "alta"/"baixa", e o vetor misturava texto com booleano; a numpy atual recusa. A troca por `is not None` deu os mesmos valores do manifesto (3,6% das normais e 22,1% das positivas da validação).
- **Verificação:** 621 testes Python (1 novo: o teto do limiar é o oráculo), 0 falhas; `ruff` limpo.
- **Texto para o TCC (rascunho, Resultados da Fase 5C):** "A receita escolhida sem consultar nenhum teste foi: rede pré-treinada em radiografias de vários hospitais, congelada, com recorte dos pulmões e regressão logística. Treinada só no Kermany, generalizou para o hospital novo melhor do que a EfficientNet ajustada da ferramenta (AUC 0,768 contra 0,698; DeLong pareado p = 0,001), em teste pré-registrado. O limiar fixado no hospital de origem, porém, perdeu 91% das pneumonias no hospital novo. Com adaptação local, a AUC chegou a 0,823, sem diferença para a EfficientNet adaptada. Nenhum modelo atingiu a régua pré-registrada no VinDr, e nem o limiar ideal permitiria (especificidade máxima de 0,55 a 0,67 com sensibilidade 0,85). O módulo da ferramenta não foi trocado. Os resultados indicam que um modelo de raio-X pediátrico precisa de validação e de limiar locais antes do uso num hospital novo."

### 2.63 Validação local e limiar por hospital (Etapa 7.8c.1, D7.33)
- **Por quê:** a Fase 5C mostrou que a escala da margem muda de hospital para hospital (no limiar do Kermany, sensibilidade 0,088 no VinDr). Validação externa única não basta: cada hospital precisa medir o modelo nos próprios casos antes de usar (Youssef et al. 2023; Abgrall et al. 2024, Tabela 1, p. 5).
- **Regra congelada às 19:31:33** (`reports/metrics/78c_criterios_validacao_local.json`), antes de qualquer dado:
  1. amostra rotulada do hospital, com no mínimo 100 positivos e 100 negativos; senão, "amostra insuficiente" (piso usual de validação externa: Vergouwe et al. 2005; Collins et al. 2016);
  2. AUC do módulo, que não é ajustado, com IC por *bootstrap* de pacientes;
  3. limiar local: a maior margem com sensibilidade ≥ 0,90 na amostra. Sensibilidade e especificidade são medidas por **validação cruzada** (5 *folds* agrupados por paciente; o limiar de cada *fold* sai das outras partes), para não medir o limiar nas mesmas imagens em que foi escolhido;
  4. recalibração logística da probabilidade exibida, p = σ(a + b·margem) (Steyerberg 2019, cap. 20; Van Calster et al. 2019);
  5. veredito pela régua da 5.9d: "serve" se AUC ≥ 0,90 e, na validação cruzada, sensibilidade ≥ 0,85 e especificidade ≥ 0,70;
  6. perfil do hospital em `models/hospitais/`, com o limiar, a recalibração, a taxa esperada de alertas e o SHA-256 do manifesto do módulo. Se o módulo mudar, o perfil é recusado (Sculley et al. 2015, p. 7).
- **Código:**
  - `src/tcc_diag/vision/local_validation.py`;
  - `scripts/validate_local.py`. Para um hospital real: CSV com `arquivo`, `rotulo` e, se houver, `paciente`; cada arquivo passa pelo mesmo preparo da ferramenta.
- **Demonstrações com o módulo pediátrico instalado** (float32, com o detector de domínio):

| "hospital" | n (positivos) | AUC (IC 95%) | limiar do módulo (0): sens. / esp. | limiar local: sens. / esp. (validação cruzada) | ECE original → local | fora do domínio | veredito |
|---|---|---|---|---|---|---|---|
| Kermany, metade B | 312 (195) | 0,988 (0,975–0,997) | 0,985 / 0,855 | +7,64: 0,903 / 0,974 | 0,066 → 0,029 | 4% | **serve** |
| VinDr, treino + validação | 6.050 (920) | 0,689 (0,669–0,709) | 0,072 / 0,992 | −9,39: 0,899 / 0,221 | 0,113 → 0,008 | 93% | **não serve** |

- **O que as demonstrações mostram:**
  - **O limiar local corrige a escala.** No VinDr, o limiar do módulo acha 7% das pneumonias, e o limiar local acha 90%. Aplicado ao teste do VinDr (já gasto; só descritivo), o limiar local dá sensibilidade 0,93: ele viaja dentro do mesmo hospital. A recalibração também corrige a probabilidade (ECE 0,113 → 0,008).
  - **A AUC limita o resto.** Com AUC 0,69, a especificidade no limiar local é 0,22: quatro de cada cinco crianças sem pneumonia seriam sinalizadas. Por isso o veredito é "não serve". É o mesmo achado da 5C.4: o limiar conserta a S4, mas não a S3.
  - **No hospital de origem, a mesma regra muda o equilíbrio.** A sensibilidade-alvo de 0,90 troca sensibilidade por especificidade em relação ao limiar do módulo (0,985/0,855 → 0,90/0,97). Qual sensibilidade cada hospital quer é uma escolha clínica; fica para a 7.8c.2.
  - **Taxa esperada de alertas e banda para janelas de 100 exames:** 57% (45–70) no Kermany e 80% (69–89) no VinDr.
- **Verificação:** 629 testes Python (8 novos em `tests/test_vision_local_validation.py`), 0 falhas; `ruff` limpo. Os testes conferem:
  - que a validação cruzada nunca usa o *fold* de fora e mantém o paciente inteiro;
  - que o limiar local corrige uma escala deslocada;
  - os vereditos;
  - que o domínio só é relatado;
  - a banda do monitoramento;
  - que o perfil recusa outro módulo.
- **Mensagem para o artigo:** a ferramenta passa a ter um procedimento executável e pré-registrado para um hospital novo, que mede antes de usar. O limiar e a probabilidade ficam locais; o modelo não é retreinado. No VinDr, o procedimento conclui corretamente que o módulo pediátrico não deve ser usado, mesmo com o limiar corrigido.

### 2.64 Perfil do hospital na ferramenta (Etapa 7.8c.2, D7.34)
- **Base:** as quatro recomendações aprovadas no gate da 7.8c.1, congeladas às 20:01:57 num adendo (`reports/metrics/78c2_criterios_adendo.json`) que não muda a regra da 7.8c.1:
  1. a sensibilidade-alvo padrão é 0,90; o hospital pode escolher outra, entre 0,80 e 0,99, ao rodar a validação (`--sensibilidade`), e ela fica gravada no perfil;
  2. sem hospital escolhido, a ferramenta funciona como antes;
  3. com perfil "não serve", o modelo não roda e nenhuma leitura aparece;
  4. o detector de domínio não muda.
- **Comportamento por caso:**

| hospital escolhido | o que a ferramenta faz |
|---|---|
| nenhum | como antes: limiar e probabilidade do treino do módulo |
| com perfil "serve" para o módulo da idade | limiar local e probabilidade recalibrada σ(a + b·margem); concordância das 3 redes e escala da tela no limiar local; nota com a data e os números da validação; a leitura entra no monitoramento |
| com perfil "não serve" | o modelo não roda; status `nao_usar`, sem probabilidade, mapa nem leitura da rede; alerta "Módulo reprovado neste hospital" com a AUC e o ponto de operação da validação |
| sem perfil para o módulo da idade (ex.: só o pediátrico foi validado e o paciente é adulto) | como antes, com o aviso "Sem validação local" |

- **Monitoramento** (Sculley et al. 2015, §7):
  - a ferramenta conta, por hospital e módulo, as leituras positivas em janelas de 100 exames;
  - se uma janela sai da faixa binomial do perfil (99%), os resultados seguintes trazem o alerta "Taxa de positivos fora do esperado", com a sugestão de refazer a validação local;
  - a contagem fica só na memória do servidor, nada é gravado (D7.18); o andamento aparece nos detalhes técnicos.
- **Segurança da carga:** perfil validado com outro manifesto do módulo, de módulo desconhecido ou corrompido não é carregado; aparece em `problemas_hospitais` no estado da ferramenta.
- **Código:**
  - `src/tcc_diag/inference/xray_service.py` (`predict(..., site=)`, `hospitals()`);
  - `src/tcc_diag/vision/local_validation.py` (`ADDENDUM`, `load_profiles`, `AlertMonitor`);
  - `src/tcc_diag/web/api.py` (`GET /api/hospitais`; campo `hospital` em `POST /api/raio-x`);
  - `web/src/pages/RaioX.tsx`: escolha do hospital, lembrada no navegador, com a ajuda dizendo o que acontece com o módulo da idade; cartão "módulo não usado neste hospital"; limiar local na escala, na concordância e nos detalhes técnicos.
- **Prints** (`docs/interface_web/prints_7_8c/`, Playwright + Edge, servidor real, caso R02): perfil "serve" (escuro e claro), perfil "não serve" (computador e celular). O primeiro print mostrou o nome longo do hospital alargando a coluna do formulário; o menu passou a usar o mesmo estilo dos campos e a respeitar a largura.
- **Verificação:**
  - 640 testes Python (11 novos), 0 falhas; `ruff` limpo. Os testes conferem:
    - sem hospital, nada muda;
    - perfil "serve" usa o limiar e a probabilidade locais;
    - perfil "não serve" nunca roda o modelo;
    - aviso sem perfil e hospital desconhecido recusado;
    - o monitoramento avisa quando a taxa sai da faixa;
    - perfis de outro modelo recusados;
    - meta fora da faixa recusada;
    - a regra da 7.8c.1 continua igual à congelada;
    - API de ponta a ponta.
  - Interface: 52 testes (3 novos: hospital validado, hospital reprovado, lista vazia), `tsc`, `oxlint` e *build* limpos.
- **Mensagem para o artigo:** a validação local deixa de ser só um relatório e passa a controlar a ferramenta. Num hospital onde o módulo foi validado, valem o limiar e a probabilidade dali; onde foi reprovado, a ferramenta se recusa a dar a leitura. Em operação, a taxa de positivos é vigiada contra o que a validação previa.

### 2.65 Acessibilidade: menu, atalhos e conformidade WCAG 2.2 AA (Etapa 7.9, D7.35)
- **Base:** o manual de identidade (§11) já tinha deixado os tokens prontos: tudo em rem, temas de alto contraste, durações em variáveis, fonte facilitada e variáveis de foco. Faltava a interface para ligar essas opções e a verificação. Piso: WCAG 2.2 AA (W3C 2023); a área da saúde exige acessibilidade.
- **Menu de acessibilidade** (botão na barra ou Alt+0):
  - tamanho do texto de 100% a 200% (1.4.4);
  - alto contraste, com texto ≥ 7:1 (1.4.6, AAA);
  - reduzir movimento;
  - espaçamento amplo, com exatamente os valores do 1.4.12;
  - fonte Atkinson Hyperlegible (Braille Institute);
  - foco reforçado (4 px, com halo);
  - restaurar o padrão.

  Cada preferência vira um atributo no `<html>`, e o CSS reage a ele. Um script no `index.html` aplica as escolhas lembradas antes da primeira pintura, e um teste confere que ele aplica os mesmos atributos que o app. Nada sai do computador (D7.18).
- **Atalhos:** Alt+1 a Alt+4 (as quatro páginas) e Alt+0 (o menu). Sem atalhos de uma tecla (2.1.4), pela tecla física (qualquer layout de teclado), ignorando AltGr, que digita caracteres no teclado brasileiro.
- **Texto grande:** os pontos de quebra do layout estão em rem, mas as media queries são medidas pelo tamanho padrão do navegador, não pelo da raiz. Com o texto a 200% numa tela larga, a barra escondia "Risco cardíaco" e "Modelos". Com 150% ou mais, a página passa a se comportar como numa tela estreita: barra em duas linhas e uma coluna. A folga de rolagem acompanha a altura da barra, para o foco nunca ficar escondido sob ela (2.4.11).
- **Verificação** (`npm run auditar`, com a ferramenta aberta; resultado em `reports/metrics/79_auditoria_acessibilidade.json`):

| verificação | resultado |
|---|---|
| axe-core 4, regras WCAG 2.0/2.1/2.2 A e AA, 9 estados × 9 configurações (4 temas; texto a 200%; 320 px; espaçamento; celular com 200%) | 81 verificações, **0 violações**, 0 erros de console |
| refluxo (320 px; texto a 200% em 1.360 px) | sem rolagem horizontal da página |
| passada de teclado (computador, celular, foco reforçado) | 12 páginas: o Tab volta ao início, foco sempre visível, nunca sob a barra |
| revisão manual das regras incompletas | contraste: símbolos ▲▼ (não são texto) e itens cortados pela rolagem da barra; cores com contraste medido nos tokens |

- **Defeitos achados pela verificação e corrigidos:**
  1. Em telas estreitas, grades de uma coluna cresciam até o conteúdo mais largo: as tabelas das fichas empurravam "Modelos" para 643 px num celular de 320 px. As colunas passaram a ter mínimo zero, e as tabelas rolam dentro do próprio quadro, o que o 1.4.10 permite.
  2. Essas tabelas roláveis não recebiam foco (2.1.1); agora recebem, com nome.
  3. Os campos do risco cardíaco apontavam `aria-describedby` para um elemento que só existia quando havia erro.
  4. O nome do controle de opacidade estava no contêiner do slider, que não pode ter nome.
  5. Um id próprio nas abas das fichas substituía o id gerado pelo Radix e quebrava a ligação entre a aba e o painel.
  6. O nome lido de cada opção do menu incluía a descrição inteira (achado pelo teste da interface).
  7. A rolagem até as fichas era animada mesmo com "reduzir movimento".
  8. Com o texto a 200%, a barra escondia dois destinos (achado nos prints).
- **Tabela critério a critério** (todos os critérios A e AA da 2.2, com "atende" ou "não se aplica" e como foi verificado): `docs/acessibilidade/CONFORMIDADE_WCAG22.md`.
- **Limites:**
  - ferramentas automáticas acham só parte dos problemas;
  - não houve teste com leitor de tela (NVDA) nem com usuários com deficiência;
  - no celular com texto a 200% (195 px equivalentes, além do que o 1.4.10 pede), palavras e números grandes ainda fazem a página rolar na horizontal (T48).
- **Verificação do código:**
  - 56 testes da interface (7 novos: preferências, paridade com o script do `index.html`, atalhos, menu pela tela, atalhos pela tela);
  - `tsc`, `oxlint` e *build* limpos;
  - Python sem mudanças nesta etapa (640 testes na 7.8c.2).
- **Mensagem para o artigo:** a ferramenta atende à WCAG 2.2 AA na verificação automática e por teclado, nos quatro temas e com o texto até 200%, e oferece preferências além do AA (alto contraste 7:1, fonte facilitada, foco reforçado). A própria verificação achou oito defeitos que os testes de unidade não pegavam; a medida na página real fez parte da etapa.

### 2.66 Testes da interface: ponta a ponta, acessibilidade e regressão visual (Etapa 7.10, D7.36)
- **Ferramenta:** Playwright Test sobre a ferramenta de verdade: a API local com os modelos na CPU, a interface compilada e o Edge instalado (`web/playwright.config.ts`; `npm run e2e` compila, sobe o servidor e roda tudo). A CPU é a mesma usada para gerar os resultados esperados de `casos_teste/` (`scripts/build_test_cases.py`, float32).
- **Ponta a ponta com os casos de teste:** os casos são lidos de `casos_teste/resultados_esperados.json`, sem valores copiados para o teste.
  - **Raio-X (21 casos):** envio do arquivo e da idade pela tela; conferem o resultado, o foco no resultado, a probabilidade mostrada, a concordância das 3 redes, cada alerta e nota, o mapa (ou a falta dele) e o domínio nos detalhes. Os 3 arquivos inválidos devem ser recusados na leitura, com a mensagem do servidor. Os 5 casos do RSNA são pulados onde as imagens não existem (não são versionadas).
  - **Risco cardíaco (8 fichas):** preenchidas campo a campo (números, botões de opção e listas); conferem o modelo usado, a probabilidade, a faixa, as três maiores contribuições em ordem e os alertas. A ficha vazia (C08) deve apontar os 11 campos obrigatórios sem chamar o modelo.
  - **Perfis de hospital (2):** "serve" (limiar 84%) e "não serve" (sem leitura).
- **Acessibilidade na suíte (58 testes):**
  - axe-core (WCAG 2.0/2.1/2.2 A e AA) em 9 estados × 4 temas;
  - cada estado a 320 px (refluxo) e com o texto a 200%;
  - o ciclo do Tab em 4 páginas.

  É a auditoria da 7.9 transformada em regressão: qualquer mudança que quebre um critério falha o teste.
- **Regressão visual (23 testes):**
  - capturas de página inteira comparadas com as referências em `web/e2e/prints-referencia/`: 9 estados nos temas escuro e claro, 4 no celular e 1 com texto a 200% e alto contraste;
  - limite de 1% dos pixels; animações e cursor desligados;
  - a segunda execução bateu com todas as referências;
  - só radiografias do Kermany aparecem (CC BY 4.0);
  - uma mudança visual intencional é aceita com `npm run e2e:atualizar-prints`, revisando as imagens.
- **Resultado:** 112 testes ponta a ponta em cerca de 3 minutos, todos passando; 57 testes de unidade e de tela no Vitest (1 novo). O Vitest passou a rodar só `src/`.
- **Defeitos que os testes acharam e foram corrigidos:**
  1. **Mapa vazio:** quando nenhuma das 3 redes tem evidência da classe positiva (R01, R09, R10, R13, R16), a tela mostrava a radiografia com a legenda de um mapa que não estava lá. O texto "Nenhuma evidência localizada…" existia na API e na beta, mas a interface web nunca o usou. Corrigido, com teste de tela.
  2. **Clique perdido:** na ficha cardíaca, ao clicar numa opção logo depois de digitar um valor fora da faixa (C07), o aviso "fora da faixa" aparecia na saída do campo, empurrava a linha de baixo no meio do clique, e o clique se perdia. O mesmo acontece com uma pessoa usando o mouse. Agora o espaço do retorno reserva duas linhas.
- **Mensagem para o artigo:** a interface tem testes ponta a ponta que reproduzem os casos de teste manuais pela tela, como um usuário faria, além da acessibilidade e da aparência como regressão. Os testes acharam dois defeitos que os testes de unidade, com a API simulada, não podiam achar.

### 2.67 Auditoria de UX/UI, resumo imprimível e versão 1.0 (Etapa 7.11, D7.37)
- **Auditoria** (relatório em `docs/auditoria_ux/AUDITORIA_7_11.md`). Método:
  - sondas da skill de auditoria de UX/UI na página real: contraste, alvos, nomes acessíveis, estrutura, carga cognitiva, consistência visual e foco, em 12 estados × 2 larguras;
  - passada de leitura do texto visível;
  - rastreio de cada texto até a origem;
  - leitura da árvore de acessibilidade.

  As sondas pegaram os problemas de estrutura; a leitura pegou os de sentido, que nenhuma ferramenta automática vê.
- **Achados (11, todos tratados):**

| # | gravidade | achado | correção |
|---|---|---|---|
| 01 | grave | sobre um resultado positivo ou inconclusivo, o primeiro alerta se chamava "Resultado negativo não exclui pneumonia" | título "Validado só em um hospital" |
| 02 | grave | o resumo dos módulos, voltado ao clínico, mostrava códigos internos e jargão ("(D5.73)", "5.9b", "metade B", "teste_novo") | limpeza na API (`plain`), com teste; a ficha completa mantém as referências |
| 03 | grave | hospitais de demonstração com nomes internos que quebravam as frases ("A validação local em Demonstração: VinDr-PCXR…") | "Hospital de demonstração Kermany/VinDr", perfis regerados pelo script |
| 04 | acessibilidade | dois links "Ver com um exemplo" com destinos diferentes | nomes acessíveis distintos |
| 05 | acessibilidade | "Trocar arquivo" com 79 × 16 px | altura mínima de 24 px |
| 06 | acessibilidade | o leitor de tela lia o mapa com a legenda e os controles juntos | nome da figura = título |
| 07 | acessibilidade | a ficha em Markdown criava um segundo h1 | títulos da ficha descem dois níveis |
| 08 | nota | no celular, "Modelos e evidências" saía cortado da barra | rótulo curto e sem ícones abaixo de 640 px |
| 09 | nota | plurais com "(s)" ("1 alerta(s)", "11 campo(s)", "0 vaso(s)") | plural certo; "nenhum alerta" |
| 10 | nota | limites dos cartões cardíacos sem padrão de frase | padronizados |
| 11 | nota | faixas de risco diferentes nos modelos completo e reduzido | sem mudança: cada modelo tem a sua zona, e a tela diz qual foi usado |

  Medidas antes → depois (mesmas sondas): telas com dois h1, 2 → 0; links repetidos, 2 → 0; alvo de 16 px, 8 → 0; plurais com "(s)", 16 → 0; códigos internos fora da ficha completa, 24 → 0.
- **Leitor de tela (T48):** não há NVDA nesta máquina. O que foi feito:
  - a árvore de acessibilidade das telas principais foi capturada e lida (`docs/acessibilidade/ARVORE_ACESSIBILIDADE_7_11.md`). Ela confirmou o foco no título do resultado, o anúncio do resultado e "Alerta:" antes de cada alerta, e achou os itens 06 e 07 e o "0 alertas" (agora "nenhum alerta");
  - um roteiro de 10 tarefas com o NVDA ficou pronto para o discente executar (`docs/acessibilidade/ROTEIRO_NVDA.md`).
- **Resumo imprimível:** o botão "Imprimir resumo" (e o Ctrl+P) imprime ou salva em PDF:
  - sai do papel: o formulário, a navegação e os controles;
  - entra: um cabeçalho com data, hora, versão, arquivo, idade e hospital, o resultado, os alertas e o mapa;
  - os detalhes técnicos e as 13 contribuições cardíacas saem abertos, porque registram os valores informados;
  - sempre no tema claro;
  - nada é gravado pela ferramenta (D7.18); os PDFs de exemplo estão em `docs/versao_1_0/`.
- **Empacotamento sem internet:**
  - `iniciar.bat` na raiz: duplo clique sobe a ferramenta e abre o navegador;
  - `web/dist` passa a ser versionado (decisão pendente da D7.26), para rodar sem Node.js. O `npm run build` grava o SHA-256 das 40 fontes da interface em `dist/origem.json`, e `tests/test_web_dist.py` falha se a interface mudou sem recompilar (conferido com uma mudança proposital);
  - sem internet: um teste Python bloqueia qualquer conexão para fora do computador e roda os dois módulos pela API, com zero tentativas; um teste ponta a ponta confere que nenhuma tela pede nada fora do computador;
  - versão 1.0.0.
- **Prints da versão 1.0** (`docs/versao_1_0/`): as mesmas 18 telas da beta, mais 2 novas, e 3 comparações lado a lado. A mais forte é a R04: a beta afirmava "Padrão compatível com pneumonia, 100%" para uma radiografia fora do domínio; a 1.0 diz "inconclusivo".
- **Regressão visual mais rigorosa:** com 1% dos pixels, a troca do título do alerta passava despercebida; além disso, `--update-snapshots` só regrava o que falha e deixava referências velhas. Agora o limite é 0,2%, as referências são regravadas por inteiro, a tela de modelos espera ficha e figuras, e duas rodadas seguidas passam.
- **Verificação:** 649 testes Python (9 novos: limpeza do resumo, `dist` atualizado, `dist` sem endereços externos, ferramenta com a rede bloqueada); 62 testes de unidade e de tela (5 novos); 113 testes ponta a ponta, duas rodadas; `ruff`, `tsc` e `oxlint` limpos. O teste de tokens do próprio projeto pegou duas cores literais no CSS de impressão, trocadas por tokens.
- **Mensagem para o artigo:** a versão 1.0 foi auditada na aplicação pronta. Os achados mais graves eram de sentido: um alerta que contradizia o resultado e textos internos do projeto no resumo para o clínico. Nenhum teste automático os pegaria; foram achados lendo a tela como um usuário e corrigidos na origem. A ferramenta roda com um clique, sem internet e sem instalar Node.js, e imprime um resumo para o prontuário.

### 2.68 Portão "é radiografia de tórax?" (Etapa 7.12, D7.38)
- **Pedido (gate da 7.11):** "se mandar imagem que não seja de uma radiografia (paisagem, veículo, objeto, bicho, planta, etc), a ferramenta aponta que não é possível realizar a análise". Antes, só o detector de domínio (7.8b) agia: uma foto saía "inconclusiva", mas a leitura da rede continuava disponível, fechada e marcada como não validada; um DICOM de tomografia só gerava um alerta.
- **Como funciona agora:** duas barreiras antes de qualquer análise, nesta ordem.
  1. **Cabeçalho DICOM:** modalidade que não é de radiografia (CR, DX, DR, RG, OT, SC) ou região que não é tórax → recusa, dizendo o que o cabeçalho indica ("modalidade CT"). Substitui o alerta de escopo da 7.3.
  2. **Portão:** regressão logística sobre traços que a ferramenta já calcula, a média por canal da saída dos blocos 3 e 4 das 3 redes pediátricas (360 números, os mesmos do detector de domínio). Escore abaixo do limiar → "Não é possível analisar: a imagem não parece uma radiografia de tórax." A ideia de treinar o detector com exemplos de fora, de uma base auxiliar, é a da *outlier exposure* (Hendrycks, Mazeika & Dietterich 2019); a de usar os traços intermediários da rede vem de Lee et al. (2018).
  - A recusa acontece já na escolha do arquivo (a tela mostra "Não foi possível usar este arquivo" com o motivo) e de novo na análise, para quem chama a API direto.
  - Custo: ~61 ms por imagem.
- **Dados (fixados antes de qualquer medida):**
  - radiografias: Kermany, adulto (RSNA) e, a partir da 2.ª rodada, VinDr-PCXR;
  - não radiografias: Caltech-101 (Fei-Fei, Fergus & Perona 2004), 101 categorias de objetos, animais, veículos e plantas, dividida **por categoria** (60/20/20, semente 712): o teste só tem categorias que o portão nunca viu (rostos, bonsai, carro, cadeira, helicóptero, pássaros, instrumentos…). Paisagens da Intel Image Classification (prédios, floresta, geleira, montanha, mar, rua) entram **só no teste**, como tipo de imagem nunca visto. No total, 5.530 fotos no treino, 1.973 na validação e 11.942 no teste.
  - Critérios: C1 aceitar ≥ 99,5% das radiografias de cada fonte do teste; C2 recusar ≥ 99,5% das fotos do teste e ≥ 95% em cada categoria; C3 acertar todos os casos de `casos_teste/`; C4 (3.ª rodada) a mesma decisão em lote na GPU, uma por vez na GPU e uma por vez na CPU.
- **Três rodadas, cada uma congelada antes da medida e aprovada pelo discente:**

| rodada | o que mudou | radiografias aceitas no teste (Kermany B / adulto / VinDr) | fotos recusadas | resultado |
|---|---|---|---|---|
| 1 (11:41) | traços dos blocos 3, 4 e 6 (936); VinDr fora do treino, como hospital novo | 99,0% / 97,9% / **75,5%** | 100% | reprovada em C1 |
| 2 (12:12) | VinDr no treino e na validação (teste dele fora); limiar no ponto médio, em log-odds, entre a foto de maior escore e o quantil de 99,5% das radiografias da validação | 100% / 100% / 99,86% | 99,97% (3 fotos de floresta passaram) | aprovada, **mas não instalada**: traços instáveis |
| 3 (13:14) | só os blocos 3 e 4 (360 traços); C4 de estabilidade | **100% / 99,97% / 99,86%** (312/312, 2.999/3.000, 1.395/1.397) | **100%** (11.942/11.942) | **aprovada e instalada** |

  - Na 3.ª rodada: C = 1; maior escore de foto na validação 0,557; quantil das radiografias 0,931; limiar 0,804. C4: 100% de concordância nos três pares (500 fotos e 500 radiografias), maior diferença de escore 0,0003. Nos casos de teste, as radiografias têm escore ≥ 0,999 e as fotos ≤ 0,001.
  - **O que a 1.ª rodada ensinou:** um portão que nunca viu radiografias do VinDr recusou 1 em cada 4 delas. O "tipo radiografia" que ele aprendeu era o do Kermany e do RSNA; um hospital novo parece "outra coisa" (o mesmo problema de generalização das Fases 5 e 5C, agora no portão). Recusar radiografias verdadeiras seria pior do que o problema que o portão resolve.
  - **O que a integração ensinou (entre a 2.ª e a 3.ª):** a medida foi feita com traços extraídos em lote na GPU; no uso, a ferramenta analisa uma imagem por vez. Para fotos, o bloco 6 dá números enormes e instáveis: a mesma foto teve escore 1,0 em lote e 0,06 sozinha, e os traços diferiram em até 7.630 entre GPU e CPU. Os blocos 3 e 4 não têm esse problema. Daí o C4, que mede a decisão nas três condições.
- **Verificação na ferramenta:**
  - R22–R25 (paisagem, veículo, planta e paisagem em cinza, desenhos sintéticos novos em `casos_teste/`) recusados pelo portão; R17 (DICOM de tomografia) recusado pelo cabeçalho;
  - todas as outras radiografias de `casos_teste/` dão o mesmo resultado de antes (R01–R16, R18);
  - 16 testes Python novos (665 no total) e 4 ponta a ponta (117): funções do portão, artefato adulterado ou de outro módulo recusado, ferramenta sem portão = módulo indisponível, recusa na tela do Streamlit, na API (leitura do arquivo e análise) e nos 4 casos novos ponta a ponta.
  - Nos testes das outras regras, que usam texturas sintéticas "parecidas com tórax", o portão é desligado explicitamente; os testes do próprio portão usam radiografias reais e as fotos de `casos_teste/`.
- **Limites (T51):** o teste já foi visto três vezes (só pelos escores do portão); o portão aprendeu com as redes pediátricas, então um adulto de outro hospital pode ser recusado; não houve teste com radiografias de outras regiões do corpo (mão, coluna) sem cabeçalho DICOM, nem com fotos de tela ou de celular de uma radiografia.
- **Mensagem para o artigo:** pedir a uma rede de pneumonia que "diga quando não é radiografia" é outro problema de generalização: o primeiro portão recusou um quarto das radiografias de um hospital que não conhecia. O conserto foi mostrar ao portão radiografias de mais hospitais e conferir a decisão nas condições de uso, uma imagem por vez e na CPU. A medida em lote, feita para ganhar tempo, escondia uma instabilidade numérica que só apareceu na integração.

### 2.69 Dois ajustes achados no teste manual: desacordo no limiar do módulo e meta 0,95 no perfil de demonstração (Etapa 7.13, D7.39)

- **Origem:** teste manual do discente, depois da 7.12. O R06 (pneumonia que o conjunto erra, com as 3 redes discordando) foi enviado com o "Hospital de demonstração Kermany" escolhido. A tela trocou "1 das 3 redes discorda" por "As 3 redes concordam" e o alerta de desacordo sumiu, justo num erro do modelo.
- **Causa:** a concordância era julgada no limiar em uso. As margens do R06 são −0,64, −4,22 e +1,92:
  - no limiar do módulo (0), uma rede diz "pneumonia" e as outras duas não;
  - no limiar local da época (7,64), as três ficam abaixo.

  O alerta, porém, cita um número medido no limiar do módulo ("erro de 47% quando discordam, contra 9%"; D5.27). No limiar local, essa relação nunca foi medida.
- **Ajuste 1 (desacordo no limiar do módulo):**
  - o serviço julga a discordância sempre no limiar do módulo (`xray_service.py`), e o resultado passa a trazer `module_threshold`;
  - a tela compara o voto de cada rede com a leitura do conjunto nesse limiar e, com hospital escolhido, acrescenta "no limiar do módulo" à frase;
  - com hospital, o alerta ganha uma frase: "Com o limiar do hospital, a discordância continua sendo julgada no limiar do módulo, onde esse erro foi medido."
  - Sem hospital, nada muda: os 31 casos de `casos_teste/` dão o mesmo resultado.
- **Ajuste 2 (meta 0,95 no perfil de demonstração do Kermany):**
  - o perfil foi regerado com `validate_local.py --demo kermany_b --sensibilidade 0.95`, opção prevista no adendo da 7.8c.2 (meta entre 0,80 e 0,99, escolha clínica do hospital);
  - motivo: em pneumonia infantil, perder 1 em cada 10 casos é caro; o perfil anterior trocava sensibilidade por uma especificidade que já era alta.

  | meta | limiar (margem) | limiar (probabilidade) | sensibilidade (VC) | especificidade (VC) | pneumonias perdidas | alarmes falsos |
  |---|---|---|---|---|---|---|
  | 0,90 (7.8c.1) | 7,64 | 84% | 0,90 (IC 0,85–0,94) | 0,97 (IC 0,94–1,00) | 19 de 195 | 3 de 117 |
  | **0,95 (7.13)** | **5,70** | **69%** | **0,95 (IC 0,92–0,98)** | **0,97 (IC 0,93–0,99)** | **10 de 195** | **4 de 117** |

  VC = validação cruzada agrupada por paciente, 5 folds. As contagens são as da amostra inteira. A AUC (0,988) e o veredito ("serve") não mudam. A taxa esperada de alertas sobe de 57% para 61%, e a faixa do monitoramento passa de 45–70 para 48–73 positivos em 100 exames.
- **R06 com o hospital, depois dos ajustes:** continua negativo (o erro do modelo não some com um limiar), mas agora mostra "1 das 3 redes discorda no limiar do módulo" e o alerta de desacordo. Probabilidade local 11%, limiar 69%.
- **Desvio registrado (T52):** o adendo pede que a meta seja escolhida antes de ver o resultado. Aqui ela foi trocada depois de ver o perfil com 0,90.
  - A troca foi decidida pelo discente por um argumento clínico, surgido no teste manual, e não pela busca do melhor número. A meta 0,95 já fora sugerida como "mais defensável" antes de se rodar a validação com ela.
  - Mesmo assim, é uma demonstração sobre o teste do próprio módulo (metade B), que inclui o R06, e não um hospital real.
- **Verificação:** 1 teste Python novo, sobre a regra do desacordo com e sem hospital, e o teste da API preso ao limiar do perfil instalado (666 no total). 1 teste de tela novo e 1 atualizado, com respostas reais regeradas pela API (63 no total), e 1 ponta a ponta novo, o R06 com o hospital Kermany (118 no total). Todos passam. O R06 com o hospital também foi conferido no servidor real na GPU. Print 19 da versão 1.0 refeito com o perfil novo.
- **Guia de uso e de teste manual (pedido do discente, depois do gate):** seção nova no `README.md`, escrita para quem nunca viu a ferramenta. Cobre instalação, arquivos dos modelos, abertura e fechamento, as 4 telas, como ler cada resultado, o roteiro com `casos_teste/`, testes livres e problemas comuns. Ao escrevê-lo, apareceu um defeito: as fichas cardíacas ainda traziam os rótulos e o botão do Streamlit ("Estimar o risco", "PA sistólica em repouso"), diferentes da tela web. Agora o gerador usa a mesma fonte da API (`texts.HEART_FIELDS`), com opções em maiúscula e vírgula decimal; os resultados esperados não mudaram.
- **Teste manual com o hospital escolhido (discente):** R03, R05, R06 e R07 deram números diferentes dos esperados porque os testes foram feitos com o perfil Kermany, e os esperados eram só para "Nenhum". Conferido no serviço: com o perfil, a probabilidade é a recalibrada nos dados do hospital e o limiar cai para 69%. Assim, R03 vai de > 99% para 91%, R06 de 35% para 11% e R07 de 73% para 27% (com o perfil, o R07 deixa de ser falso positivo; o R06 continua falso negativo). O detector de domínio e a concordância das redes não mudam (R04 e R18 seguem inconclusivos). O documento de casos agora traz o hospital de origem de cada imagem e dois testes por radiografia, cada um com a opção a escolher no campo Hospital (o guia do README também). R09–R11 e R16 ganharam arquivo próprio. Conferência: os 25 casos × 2 opções do campo Hospital batem com o gabarito no serviço (50/50), e pela tela, no Edge, a suíte ponta a ponta agora cobre também o Teste 2 de cada caso (45/45 no Raio-X; 135 ponta a ponta no total).
- **Usabilidade, a partir dos testes manuais do discente:** (1) defeito: no cardíaco, o "Limpar ficha" deixava as listas mostrando a opção anterior, embora a ficha estivesse vazia por dentro; quem não mexia nelas recebia "Escolha uma opção.". Causa: a lista (Radix Select) recebia `undefined` ao limpar e passava a guardar o próprio valor, separado do estado da página. Agora é sempre controlada. (2) Botão "Limpar campos" no Raio-X, para emendar exames. Lado a lado com "Analisar", o texto a 200% fazia um botão invadir o outro (axe: tamanho de alvo, WCAG 2.5.8), por isso ficaram empilhados. (3) A busca pelas primeiras letras nas listas já existia (Radix); agora tem teste. 3 testes ponta a ponta novos (138), 6 prints de referência refeitos. Lição para o artigo: o teste manual achou um defeito que 135 testes automáticos não pegavam, porque nenhum deles limpava a ficha e calculava de novo; teste automatizado cobre o que alguém pensou em testar.
- **Registro visual final:** antes da Fase 8, os 21 prints da versão 1.0, os 2 resumos em PDF e as 3 comparações com a beta (`docs/versao_1_0/`) foram refeitos com a versão testada à mão (botão "Limpar campos", perfil com meta 0,95, concordância no limiar do módulo). São estes os prints a usar no artigo; os da beta (`docs/versao_beta_streamlit/`) ficam como estavam. Lição para o artigo: um resultado probabilístico só pode ser conferido junto com a configuração que o produziu (aqui, o perfil do hospital); documentação de teste que omite essa configuração gera falsos alarmes de regressão.
- **Mensagem para o artigo:** um limiar local muda o resultado, mas não pode mudar silenciosamente as regras de incerteza medidas em outro limiar. Cada regra precisa dizer em que ponto foi validada. E a meta de sensibilidade de um hospital é uma escolha clínica explícita, com custo visível nos dois sentidos.

### 2.70 Tabelas finais do TCC: uma fonte só, com IC e origem de cada número (Etapa 8.1, D8.1)
- **Pergunta:** quais números vão para o texto, com que incerteza e de onde vem cada um?
- **Como:** o notebook `14_consolidacao_resultados_tcc.ipynb` monta as 10 tabelas finais lendo só `reports/metrics/` e `reports/tables/`. Nenhum teste é relido e nenhum modelo é executado. Saídas em CSV e em LaTeX (booktabs), com índice e um arquivo longo, `14_valores.csv`, que guarda cada um dos 147 números com IC, método do IC e arquivo de origem.
- **Por que assim:** as diretrizes pedem o IC de toda medida de desempenho (Gardner & Altman 1986; TRIPOD+AI item 23, Collins et al. 2024; CLAIM 2024 item 37, Tejani et al. 2024). Com 80 notebooks, copiar números à mão cria divergência; gerar as tabelas das fontes elimina isso, e um teste (`test_consolidacao.py`) acusa quando uma fonte muda e a tabela fica para trás.
- **IC por método, dito na tabela:**
  - o da etapa de origem (bootstrap por paciente, DeLong, CV corrigida);
  - CV aninhada do cardíaco: IC corrigido de Nadeau & Bengio para **todas** as métricas, recalculado dos 30 folds gravados (antes só a AUC tinha IC); o da AUC confere com o da 2.2 a menos de 10⁻⁹;
  - proporções sem IC gravado: Wilson (Brown, Cai & DasGupta 2001), com a contagem recuperada e conferida (k/n exato);
  - 3 AUCs sem predições gravadas (modelo reduzido na Hungria, VA e Suíça): Hanley & McNeil (1982), marcadas com nota.
- **Achados ao consolidar:**
  - a sensibilidade e a especificidade do cardíaco agora têm IC: LR 0,791 (0,705–0,877) e 0,896 (0,839–0,953);
  - as hipóteses da replicação do vazamento nas imagens (5.7) usam o **conjunto** das 3 sementes, não a média das sementes; a tabela segue o mesmo (Δ acurácia de 8,8 p.p. na divisão por imagem, conferido com o 13b);
  - 11 das 13 metas fixadas antes foram atingidas; as 2 que não foram (acurácia e especificidade no teste oficial do Kermany) são as do atalho de enquadramento (T29) e são atingidas com adaptação local (0,936 e 0,855).
- **F1 na T02 (complemento de 2026-12-12).** Coluna "F1 (média dos 30 folds, sem IC)": média do F1 de cada fold externo, no mesmo limiar das outras métricas da tabela (`tab_folds_*.csv`), sem IC (método "média pontual, sem IC"). LR 0,825; SVM-RBF 0,812; RF 0,808; XGBoost 0,811; LightGBM 0,809; CatBoost 0,816; classe majoritária 0,000. Nenhum outro número mudou; `14_valores.csv` passou de 147 para 154 linhas.
- **LaTeX compatível com pdfLaTeX (abnTeX2):** os símbolos que ele rejeita (Δ, ρ, ≥, ×…) viram comandos; um teste confere que no `.tex` só sobram acentos e travessões. Tabelas largas encolhem até a largura da página (`adjustbox`). Requer `\usepackage{booktabs,adjustbox}`.
- **Mensagem para o artigo:** a reprodutibilidade inclui o caminho do resultado até a tabela. Cada número do texto tem origem e IC rastreáveis, e as tabelas se refazem com um comando.

### 2.71 Figuras do texto: padrão único e as que faltavam (Etapa 8.2, D8.2)
- **Padrão (`tcc_diag.report`):** 16 cm de largura (A4 com as margens da ABNT NBR 14724), PNG a 300 dpi e PDF vetorial, vírgula decimal nos eixos, nenhum título dentro da figura (pela ABNT, o título fica acima, na legenda, e a fonte abaixo).
- **Forma:** posição numa escala comum é o que se lê com mais precisão (Cleveland & McGill 1984). Por isso pontos com IC (gráfico de floresta) e pontos ligados (antes → depois), em vez de barras; regras de Rougier, Droettboom & Bourne (2014): pensar no meio (papel), não aceitar os padrões do programa, cor com propósito.
- **Cor conferida por cálculo, não a olho:** o validador da skill de visualização aprovou `CAT3` (azul `#257de0`, laranja `#e0661f`, verde-azulado `#1a9e77`) em todos os pares para os três tipos de daltonismo e para visão normal, com contraste ≥ 3:1 sobre o branco. O laranja dos notebooks (`#f47230`) tinha contraste 2,88:1 e foi escurecido. A forma do marcador repete o grupo (círculo, quadrado, triângulo), para a impressão em tons de cinza.
- **As 6 figuras novas:** F01 fluxograma do sistema (com as salvaguardas destacadas); F02 protocolo de avaliação (onde as escolhas foram feitas e o que foi lido uma vez); F03 AUC no hospital de origem × fora dele, 12 avaliações com IC lidas de `14_valores.csv`; F04 replicação do vazamento, 15 práticas; F05 e F06 capturas da interface, refeitas com o dobro de pixels para chegar a 300 dpi em 16 cm.
- **A F03 resume o TCC numa imagem:** dentro do hospital de origem, as AUCs ficam entre 0,91 e 0,99; fora dele, sem dados do hospital, caem para 0,70–0,92; com dados do novo hospital no treino, voltam a 0,85–0,98.
- **Inventário das 102 figuras (`15_inventario_figuras.csv`):** 99 a 300 dpi; 3 a 150 dpi (grades de exemplos da 5C); só uma (`5c2d_aumentacao_kermany`) não chega a 300 dpi na largura do texto. As 96 figuras dos notebooks não foram refeitas, porque isso exigiria rodar de novo análises que leem testes; elas usam ponto decimal nos eixos e título interno (T54).
- **Olhar a figura achou o que as verificações não achavam:** texto fora das caixas, nomes do eixo y trocados por números (o formatador da vírgula atuava nos dois eixos), títulos de painel e legenda cortados. Todos corrigidos; a função da vírgula passou a receber o eixo, com teste.
- **Versão para impressão (complemento de 2026-12-12):** o modelo do relatório pede figuras sem fundo escuro. A F05 e a F06 passaram a sair no tema claro (`prints_versao_1_0.py --alta --tema claro`, mesmas telas e casos: R02 e a ficha C01; radiografia só do Kermany); as escuras ficaram como `15_f05_interface_raio_x_escuro` e `15_f06_interface_cardiaco_escuro`. Na F01, as caixas subiram de 1,6 para 2,2 cm e três textos foram quebrados em mais linhas; uma verificação nova mede a folga de cada texto até a borda (mínimo 0,19 cm, critério 0,15 cm). O eixo x da F03 passou a "Área sob a curva ROC (AUC), com IC de 95%". Nenhum número mudou; 11/11 verificações.
- **Figuras da monografia (complemento de 2026-12-12):** sete figuras antigas refeitas no padrão das `15_f0*` por `scripts/gerar_figuras_monografia.py`, como `16_m01` a `16_m07` (16 cm, PNG a 300 dpi e PDF, fundo branco, sem título interno, vírgula decimal, fonte ≥ 8 pt, CAT3, painéis (a), (b)…, RL em vez de LR): calibração por sexo, SHAP da RL, ROC e precisão × sensibilidade no Kermany, atalho de enquadramento, contrafactual, intervenções × Grad-CAM e teste final da 5C. Lê só arquivos gravados (lista em `16_figuras_monografia_resumo.json`); a SHAP da RL é recalculada do artefato gravado (as contribuições por paciente não tinham sido gravadas) e confere com `05_shap_importancia.csv`; cada figura confere 2 a 6 números contra a fonte. Radiografias só da validação do Kermany. Na F01 e na F02, a fonte das caixas passou de 6,5 para 8 pt, com textos requebrados e verificação de folga (mínimo 0,154 e 0,276 cm). Nenhum número mudou.
- **Mensagem para o artigo:** uma figura central (F03) comunica a tese do trabalho, o desempenho medido no hospital de origem não viaja, e torna a afirmação verificável, porque cada ponto tem IC e origem rastreável.

### 2.72 Reprodutibilidade e limitações (Etapa 8.3, D8.3)
- **Três níveis de reprodução** (`REPRODUTIBILIDADE.md`), na linha da lista de reprodutibilidade de Pineau et al. (2021): (1) **conferir** em minutos, sem dados e sem GPU; (2) **refazer as tabelas e figuras** do texto a partir dos resultados gravados; (3) **refazer tudo**, com as 9 fontes de dados (onde obter, acesso, licença, script), a ordem das etapas (o que roda na GPU e o que lê teste) e o que não se repete bit a bit (GPU ~10⁻⁶; CPU × GPU ±1 p.p. na probabilidade; RSNA e VinDr sem redistribuição; BRAX não obtido).
- **Conferência automática** (`scripts/verificar_reprodutibilidade.py`): ambiente igual ao `uv.lock` (191 pacotes), dados com SHA-256 e contagens (4 bases do manifesto), modelos com o SHA-256 do índice, 327 verificações gravadas em 33 resumos e a **ordem dos pré-registros** em 21 leituras de teste (critérios antes da leitura, pelos horários gravados nos próprios resumos). Tudo confere nesta máquina; um teste inverte uma ordem e confirma que a conferência acusa.
- **Limitações** (`LIMITACOES_E_AMEACAS.md`): as 55 ameaças (54 na 8.3; a T55 entrou na 8.4) agrupadas pelos tipos clássicos de validade (Cook & Campbell 1979; Wohlin et al. 2012), com estado: 3 resolvidas (T9, T11, T32), a maioria mitigada e as abertas ligadas a dados e estudos fora do alcance do TCC (hospital real, estudo com médicos, BRAX). As 5 que o texto precisa dizer primeiro: o desempenho não viaja entre hospitais (F03); dados públicos e retrospectivos, sem estudo clínico; atalhos que a validação interna não vê; testes reaproveitados; calibração do cardíaco que não se transporta.
- **Um teste achou ameaças esquecidas:** a conferência de que toda ameaça das NOTAS está no documento acusou T12 e T14 de fora na primeira versão.
- **Mensagem para o artigo:** reprodutibilidade não é só publicar o código. É dizer ao leitor o que ele consegue conferir sem refazer nada, e deixar a ordem pré-registro → leitura verificável por máquina.

### 2.73 Encerramento sem o BRAX (Fase 8 encerrada; D5C.14)
- **Decisão:** no gate da 8.3 (2026-12-11), o discente encerrou a Fase 8 e decidiu que não há tempo
  para obter o BRAX. O acesso pede curso CITI, referência do orientador e análise do PhysioNet, de
  1 a 4 semanas no total.
- **O que deixa de ser feito:**
  - a conferência das crianças na planilha (5C.1b);
  - a leitura 5 do pré-registro da 5C.1c: os dois modelos Lj no BRAX, confirmatória só com
    pelo menos 30 pneumonias;
  - o ciclo de melhoria da 5C.5, que só poderia ser testado no BRAX.
- **O que não muda:** nenhum resultado, tabela ou figura usa o BRAX. A leitura 5 era condicional
  desde o pré-registro, então deixá-la de lado não é desvio do protocolo. As conclusões da 5C.3
  ficam como estão: H1 confirmada (AUC 0,768) e o modelo novo não substitui o `coorte_54c`.
- **O que fica mais fraco:** a evidência de hospital novo continua num só teste pediátrico externo,
  o do VinDr, já lido três vezes por modelos pré-registrados (T45). Sem um conjunto intocado,
  nenhuma melhoria feita depois da 5C.3 pode ser medida sem o viés do reúso (Dwork et al. 2015).
- **Para o artigo:**
  - declarar nas limitações que a confirmação num terceiro hospital, brasileiro, foi planejada e
    pré-registrada, mas não feita por prazo;
  - propor como primeiro trabalho futuro: contar as crianças do BRAX na planilha; ler os dois
    modelos Lj uma vez, pelo pré-registro já congelado; só depois abrir o ciclo de melhoria.

### 2.74 Referências do projeto e README (Etapa 8.4, D8.4)
- **Pedido:** o discente perguntou se havia um documento com todas as referências, links, bases e repositórios usados. Não havia: estavam espalhados no GLOSSÁRIO (§13, sem referência completa), nas NOTAS (§4.3), na REPRODUTIBILIDADE (bases) e no PLANO (links), com ~144 citações autor-ano, 14 links e nenhum DOI.
- **O que foi feito:** `REFERENCIAS.md`, gerado por `scripts/montar_referencias.py` a partir de uma lista-semente (`configs/referencias.json`): 156 entradas (129 bibliográficas, 9 bases, 11 normas, 7 páginas), mais o software com as versões travadas, os modelos pré-treinados e o acervo de `explore/`.
- **Conferência na fonte:** cada DOI da lista-semente foi tratado como hipótese; cada entrada só conta como conferida se a fonte devolver o mesmo primeiro autor e o mesmo ano. Fontes: Crossref (DOIs), DataCite (bases), OpenAlex (NeurIPS, ICML, ICLR, JMLR), Europe PMC, Semantic Scholar, Open Library e páginas oficiais (arXiv, JMLR, ANVISA, ISO, PhysioNet).
- **Achados ao conferir:**
  - a UCI pede a base Heart Disease como **Janosi et al. (1989)**; os casos de teste diziam 1988 (corrigido no LEIA-ME e no script que o gera);
  - **Cinà et al. 2022** (arXiv) foi publicado em 2025 na *Diagnostic and Prognostic Research*: cita-se a versão lida e anota-se a publicada;
  - o Crossref omite o segundo autor de Yeo & Johnson (2000) e o DataCite registra só o primeiro autor da base do Kermany: completados por outras fontes;
  - o OpenAlex atribui o ano do arXiv a artigos de ICLR (Hendrycks, Micikevicius, Loshchilov, Zhang): a publicação no ICLR foi conferida na própria página do arXiv;
  - locais de editora que nenhuma fonte confirmou (Fremont, Oak Brook, Rosslyn, Genebra, Cambridge, MA, Boca Raton) foram retirados;
  - "Altman & Bland" e "Molnar" estavam sem ano no glossário.
- **Teste de cobertura:** toda citação na forma "Autor ano" em documentos, notebooks e código precisa ter referência; uma citação inventada é acusada.
- **README:** reescrito para quem chega ao repositório (banca, orientador, pesquisadores): o que é, fluxos em Mermaid, resultados principais com IC e as figuras F03 e F04, diferenciais, início rápido, o guia de uso e de teste manual (mantido inteiro), fases, estrutura, reprodutibilidade, limitações, documentação e dados. Conferido renderizado no Edge nos temas claro e escuro: os 4 diagramas e as 9 imagens carregam. Só capturas com radiografias do Kermany (CC BY 4.0).
- **Falha intermitente achada:** numa das 4 execuções dos testes de componentes da interface, 1 de 63 falhou e passou nas seguintes; não foi isolada e fica registrada no diário.
- **Testes ao fim da 8.4 (contados, não copiados):** 686 testes Python (`pytest --collect-only`), 63 de componentes (Vitest) e 138 de ponta a ponta (Playwright), 201 na interface.
- **Mensagem para o artigo:** uma lista de referências precisa ser conferida em fonte externa; aqui a conferência é reproduzível e a lista não pode ficar para trás dos documentos, porque um teste a amarra às citações.

---

## 3. Ameaças à validade (lista corrente)

| # | Ameaça | Mitigação / como relatar |
|---|---|---|
| T1 | Cleveland pequeno (n = 303): estimativas com alta variância | CV aninhada repetida; IC; relatar média ± dp |
| T2 | Dados de 1988, população de um único centro (Cleveland Clinic) | Validação externa opcional (Hungarian/VA); discutir generalização temporal e geográfica |
| T3 | Ausência informativa em `ca`/`thal` com só 6 casos | Teste com baixo poder; reportar como inconclusivo se for o caso |
| T4 | Hardware limitado (4 GB VRAM) | Relatar batch/AMP; resultados podem ser melhorados com mais memória |
| T5 | Sem fusão multimodal (pacientes distintos) | Declarar como limitação de dados públicos |
| T6 | ID de paciente inferido do nome do arquivo (sem metadados oficiais) | Relatar a regra; agrupar também por duplicatas exatas (união de grupos) na Fase 4 |
| T7 | 170 IDs de pneumonia coincidem entre treino e teste (320/390 imagens de teste) | Evidência de numeração independente (pHash, p = 0,69); análise de sensibilidade opcional na Fase 5. **5.7:** o teste oficial se comporta como coorte distinta (0,888 × 0,981 na coorte de desenvolvimento; T33) |
| T8 | Duplicatas exatas dentro do teste (12 imagens) | Reportar métricas também no teste deduplicado |
| T9 | Atalho RGB ↔ pneumonia no treino | **Resolvido (D4.1):** as 283 RGB são cinza com 3 canais iguais; conversão exata para cinza na leitura, com teste |
| T10 | Kermany é pediátrico e de um único centro (Guangzhou) | Validação externa no RSNA (adultos, NIH) |
| T11 | RSNA sem ID de paciente real (~2,2 imagens/paciente segundo Shih) | Sem impacto na validação externa; no fine-tuning no RSNA, declarar possível vazamento e interpretar como limite superior. 5.6: IC por imagem; ajuste fino (0,980) relatado como limite superior e não levado à ferramenta. **Resolvida (5.9a):** mapeamento RSNA → NIH dá 12.274 pacientes reais; 36,5% do teste antigo tinha o paciente no treino; ajuste fino limpo 0,967; divisão v2 por paciente; módulo adulto validado sem vazamento (5.9c) |
| T12 | Confundidor de incidência no RSNA: AP 38,3% × PA 9,3% positivos | Métricas e Grad-CAM estratificados por AP/PA; na tarefa principal a incidência sozinha dá AUC 0,795: ajuste fino só no subconjunto equilibrado por incidência (AUC 0,50; D4.9) |
| T13 | Mapeamento do "No Lung Opacity / Not Normal" do RSNA para a tarefa binária | **Decidido (D4.3):** tarefa principal = opacidade × normal; análise secundária = alvo oficial (opacidade × todo o resto) |
| T14 | Erros de registro no RSNA (idades 148–155) | Tratar como ausentes; usados só em análises descritivas |
| T15 | Viés de espectro no Cleveland: população encaminhada para angiografia (prevalência 46%) | Declarar o uso pretendido (pacientes com suspeita clínica); não extrapolar VPP/VPN para triagem |
| T16 | Subgrupo feminino pequeno (97; 25 doentes) | Métricas por sexo com IC; declarar baixo poder. Calibração por sexo corrigida por recalibração aninhada (Platt + sexo; §2.12) |
| T18 | Comparações com a literatura misturam populações e arquivos (Cleveland × `heart.csv` do Kaggle duplicado × junção de 4 centros) | Comparar só com trabalhos que usam o Cleveland-303 (Ahmadian, Detrano); os demais apenas como contexto. O `heart.csv` do Kaggle é o Cleveland duplicado com alvo invertido (§2.16) |
| T19 | Transportabilidade: exames ausentes e outras populações | Teste de estresse (§2.13): sem `ca`/`thal` o risco é subestimado; a interface exige esses exames ou usa o modelo reduzido (2.5b); o model card recomenda recalibração local |
| T17 | EDA feita com o conjunto inteiro | Só descritiva: nenhuma seleção, transformação ou limiar foi decidido com base na associação com o alvo |
| T20 | Explicações *post hoc* dependem do método e da configuração (LIME × SHAP discordam no fator principal em 58% dos pacientes) | SHAP exato como explicação da ferramenta; LIME relatado com configuração, tamanho efetivo e fidelidade (§2.20); explicações descrevem o modelo, não causas |
| T21 | Suposições de forma da LR (linear em `ca` e nas contínuas): a contribuição de 3 vasos é 3× a da CatBoost; a magnitude de PA e colesterol depende do modelo | Probabilidade aninhada dentro do IC por categoria (§2.21); declarar a limitação; `ca` categórica como análise de sensibilidade futura |
| T22 | Atalhos de aquisição no Kermany: compressão JPEG diferente por classe só no treino; tamanho e proporção diferentes por classe no treino **e** no teste | Cache 256 px por área (assinatura de compressão 0,985 → 0,667); diagnósticos na Fase 5 (D4.14); o RSNA (tamanho único) como teste externo; o desempenho interno no Kermany pode estar inflado pelo tamanho |
| T23 | Marcadores e dispositivos (letras, "AP PORTABLE", fios/eletrodos) associados à classe ou à incidência | Sem máscara de pulmão (fora do escopo); auditoria pelo Grad-CAM (D4.4). Kermany (5.5): nos FP, um pouco mais de massa no canto do marcador "R" (1,7 × 1,0 nos VP), qualitativo; RSNA (5.6): massa pequena na faixa do "AP PORTABLE" nas normais AP (0,06 × 0,14 nas PA); o efeito da incidência aparece como evidência pulmonar, não como leitura do texto |
| T24 | A validação do Kermany herda o atalho de compressão: a seleção de época e de modo por ela não o detecta | Mitigação no pré-processamento; diferença de especificidade validação × teste relatada (D4.10) |
| T25 | Dependência da incidência fora do domínio: no RSNA equilibrado, AP normal recebe pontuação maior que PA com opacidade (incidência → margem: AUC 0,89–0,92) | Achado relatado (5.2); **confirmado no teste do RSNA (5.6):** AP × PA nas normais AUC 0,96, especificidade 0,148 em AP no limiar do Kermany; o ajuste fino equilibrado remove (0,44); a interface informa a incidência e restringe o uso a crianças |
| T26 | Validação no teto (AUC ≈ 0,999): baixo poder para distinguir modos de contraste na ablação | Conclusão redigida como "sem ganho mensurável"; RSNA descritivo como segunda leitura |
| T27 | A ordem das arquiteturas muda fora do domínio: empate na validação do Kermany, mas a escolhida (EfficientNet-B0) tem a menor AUC no RSNA (0,745 × 0,78) | Regra fixada antes (D5.17); RSNA só descritivo (D5.19); **confirmada no teste do RSNA (5.6):** referência −0,017/−0,020 (p Holm < 0,001) no zero-shot; após o ajuste fino, empate; referência mantida (D5.46); diferença discutida como limite da validação interna |
| T29 | **Atalho geométrico:** a proporção da imagem original (pneumonias mais largas no desenvolvimento) fica codificada na forma do tórax ao esticar para 256×256; as normais do teste são mais largas e viram falsos-positivos (especificidade 0,92 → 0,42 por tercil de proporção) | Evidência intervencional na validação (§2.26); resultado relatado sem ajuste; duas remediações pré-registradas **não aprovadas** (5.4b: esp. sob recorte 0,87–0,88; 5.4c: 0,68–0,73; mínimo 0,90); dependência geométrica cortada pela metade (deslocamento relativo 0,36 → ~0,2); RSNA melhor; limitação parcialmente mitigável; aviso de fora da distribuição na interface (D5.38); Grad-CAM (5.5) (§2.27–2.28) |
| T31 | **Explicação plausível, decisão por atalho:** o Grad-CAM passa no teste de sanidade, mas mostra evidência pulmonar plausível também quando a decisão foi causada pelo enquadramento (faixas cinza fora dos pulmões: esp. 0,99 → 0,25, massa central 0,20 → 0,69); FP e VP têm mapas parecidos (ρ 0,84) | Legenda fixa na interface (D5.43); intervenções como instrumento de auditoria; localização contra as caixas do RSNA (5.6); não usar o mapa como validação do diagnóstico (§2.29) |
| T30 | **Atalho de bordas lisas (enquadramento):** 40% das normais do treino têm bordas laterais lisas, contra 7,6% das pneumonias; as redes leem região lisa nas laterais como normal e em cima/embaixo como pneumonia (especificidade 0,25 com faixas cinza na referência); o preenchimento preto de um augmentation geométrico reforça o efeito | Diagnóstico intervencional na validação (§2.27); removível: na 5.4c, faixas lisas aleatórias levam a especificidade com faixas a ≥ 0,948 (C6) e a correlação natural nas normais a ~0 (§2.28); o modelo de referência (5.3) ainda tem o atalho → limitação; Grad-CAM deve conferir atenção às bordas (5.5) |
| T32 | O teste do RSNA foi consultado em várias comparações (5.6, 5.7, 5.7b) | Nenhuma escolha de modelo foi feita por ele; comparações por família com Holm; resultados posteriores à 5.6 são descritivos; qualquer escolha futura de modelo exige um conjunto externo novo (D5.55). **Resolvida (5.9a–c):** 3.000 imagens rotuladas nunca lidas (teste novo, leitura tripla adjudicada) confirmam os ganhos das remediações e validam o módulo adulto; o teste antigo passa a dado de seleção |
| T33 | Comparação com a literatura do Kermany mistura perguntas diferentes: redivisão mede a coorte de desenvolvimento; o teste oficial mede uma coorte nova | Decomposição por coorte e controle sem vazamento (§2.31); comparar diretamente só com Kermany 2018 (teste oficial) |
| T34 | O módulo pediátrico da ferramenta (5.9b) foi treinado com metade do teste oficial do Kermany | O resultado principal do artigo continua o da 5.4 (sem adaptação); B relatado como 'com adaptação local'; *model card* declara a composição do treino |
| T35 | Módulo adulto treinado para opacidade × normal; 61% dos 'não normais' ficam acima do limiar | Saída descrita como 'opacidade compatível com pneumonia ou outra anormalidade' (D5.68); alvo oficial (AUC 0,870) relatado |
| T36 | **O módulo pediátrico não generaliza para outro hospital** (VinDr-PCXR: AUC 0,698, sensibilidade 0,088) e o Grad-CAM mostra evidência no abdome, não nas lesões | Relatado como resultado principal de generalização (§2.36); aviso na interface e no *model card* (D5.73); correção só com novo pré-registro (D5.75) |
| T38 | Detector de domínio: o da penúltima camada não reconhece outro hospital (7.8b); a alternativa por camadas intermediárias foi escolhida olhando o VinDr | Regra conservadora (negativo do pediátrico inconclusivo) até um detector passar em conferência pré-registrada com imagens não usadas na escolha (D7.30, D7.31). **Mitigada:** a segunda rodada (blocos 3–4), pré-registrada com a mesma régua e conferida no teste do VinDr e nos adultos do RSNA, foi aprovada (D7.32); restam o Kermany B visto no exploratório e o teste do VinDr já lido para o módulo (§2.51) |
| T39 | O detector de domínio não distingue hospital de processamento: o próprio Kermany relido em 16 bits pela janela de percentis sai 56% "fora do domínio" (7.8b, exploratório depois do veredito) | Erro conservador (mais inconclusivos), num caminho de leitura em que o módulo nunca foi validado; a interface diz "radiografia diferente das usadas no treino", e não "outro hospital"; validação local (7.8c) |
| T40 | A escolha da receita (5C.2) usa só dois hospitais: o que generaliza do Kermany para o VinDr (e vice-versa) pode não generalizar para um terceiro; a escolha em etapas pode perder combinações que só funcionam juntas; vários candidatos na mesma validação favorecem o vencedor por acaso | Poucos candidatos, fixados antes; regra de 1 EP a favor do mais simples; critérios congelados antes da leitura; estimativa final só na terceira base (5C.3), nunca na validação |
| T41 | Recorte do pulmão: a caixa justa (Lj) entrou por um adendo, depois de ver as caixas do treino (não as AUCs); o ganho sobre L é pequeno (0,025) e o IC encosta no zero; a segmentação falha mais nas pneumonias do VinDr (88% contra 97,5% plausíveis), e imagens que entram inteiras podem virar atalho; a caixa justa estica a imagem (a proporção já foi atalho, T29) | Adendo congelado antes de qualquer AUC com recorte e ordem de preferência que põe Lj por último; análise só nas plausíveis mostra o mesmo ganho; estimativa final só na leitura única do teste (5C.3) |
| T42 | Aumentação na sonda linear: o efeito muda de sinal com o sentido (ajuda Kermany → VinDr, prejudica VinDr → Kermany); o sentido do teste principal da D5C.5 é justamente o que favorece La, e a regra da média dos dois sentidos rejeita La | Regra pré-registrada mantida (Lj); o ganho de La no K→V fica só descritivo; a leitura única do teste (5C.3) mede Lj, sem nova escolha |
| T43 | Limiar do modelo final (5C.2e): a margem tem escala diferente em cada hospital (limiar de 90% de sensibilidade +1,55 no Kermany e −3,11 no VinDr); o limiar pré-registrado (o menor) é definido pelo VinDr, com 132 pneumonias (IC do limiar −3,32 a −2,66, sensibilidade 0,84–0,95 nos extremos) e custa especificidade (0,35 no Kermany, 0,42 no VinDr); a sensibilidade de 0,90 é otimista por ter sido escolhida nas mesmas imagens; a CV do C não agrupa pacientes do Kermany | Regra aplicada como congelada; três pontos de operação relatados (limiar final, margem 0, limiar do próprio hospital); AUC sempre por hospital (a somada, 0,960, fica fora; modelo trivial da prevalência 0,794); CV por paciente conferida (C 0,003, AUCs iguais); leitura honesta só no teste (5C.3), com métrica principal sem limiar a fixar na 5C.1c; validação local (7.8c) como condição de uso |
| T55 | Referências (8.4): nas entradas conferidas por DOI, a máquina compara só o primeiro autor e o ano; um DOI trocado por outro trabalho do mesmo autor no mesmo ano passaria; 47 entradas foram montadas à mão a partir de fontes conferidas (23 bibliográficas, além de todas as normas e páginas) | Títulos, revistas e páginas foram lidos um a um no documento gerado; nas buscas por título, o título também precisa bater; as entradas à mão registram a fonte usada |
| T54 | Figuras (8.2): as 96 figuras dos notebooks não seguem o padrão da 8.2 (ponto decimal nos eixos, títulos dentro da figura, laranja com contraste 2,88:1) e 3 estão a 150 dpi | O inventário diz a maior largura a 300 dpi de cada uma; as figuras centrais do texto são as 6 novas; se outra figura antiga entrar no corpo do texto, refazer pelo notebook de origem com `tcc_diag.report` |
| T53 | Consolidação (8.1): os IC de uma mesma tabela vêm de métodos diferentes (bootstrap por paciente, DeLong, CV corrigida, Wilson, Hanley–McNeil) e não são diretamente comparáveis; Wilson ignora o agrupamento por paciente (várias imagens por paciente no RSNA e no Kermany) e fica um pouco estreito; Hanley–McNeil supõe uma forma para os escores; no Cleveland, o IC das predições fora da amostra (10 repetições) é mais estreito que o da CV corrigida; a escolha das 10 tabelas foi feita depois de ver todos os resultados | A tabela diz o método de cada IC; Wilson e Hanley–McNeil só onde não havia IC gravado (11 e 3 valores); a linha principal de cada leitura é a do pré-registro, não escolhida agora; as tabelas são um resumo descritivo, sem teste novo |
| T52 | Ajustes da 7.13: a meta 0,95 do perfil de demonstração do Kermany foi escolhida depois de ver o perfil com 0,90, contra o que pede o adendo da 7.8c.2; a demonstração usa o teste do próprio módulo (metade B), que contém o R06, o caso que motivou a mudança; o desacordo continua validado só no limiar do módulo e no Kermany, e a relação "erro de 47% contra 9%" não foi medida em nenhum hospital com limiar próprio | A troca foi decidida pelo discente por argumento clínico (custo de perder pneumonia em criança), com a meta sugerida antes de rodar a validação; as duas versões do perfil ficam relatadas lado a lado (§2.69); o perfil é rotulado como demonstração na ferramenta; num hospital real, a meta é escolhida antes da validação, como manda o adendo; a frase do alerta diz em que limiar o desacordo é julgado |
| T51 | Portão "é radiografia?" (7.12): o teste foi visto nas três rodadas (só pelos escores do portão, sem relação com o diagnóstico); o portão usa as redes pediátricas, e a 1.ª rodada mostrou que um hospital novo pode parecer "outra coisa" (VinDr 75,5% aceito); não há teste com radiografias de outras regiões do corpo sem cabeçalho DICOM, com radiografia fotografada da tela ou com desenhos que imitam radiografia; as fotos de teste são de duas bases públicas | Rodadas congeladas antes de cada medida e aprovadas pelo discente; radiografias de três hospitais no treino e teste por fonte; categorias da Caltech separadas por conjunto e paisagens da Intel só no teste; C4 de estabilidade nas condições de uso; o detector de domínio continua atrás do portão; recusas de radiografia verdadeira aparecem como mensagem clara, e não como resultado errado; validação local (7.8c) antes do uso num hospital |
| T50 | Auditoria de UX/UI (7.11): feita pelo próprio desenvolvimento, com ferramentas e leitura, sem teste de usabilidade com médicos (tarefas, tempo, erros, SUS) nem com usuários de leitor de tela; o roteiro de NVDA ainda não foi executado; a ferramenta só foi verificada no Windows com Edge | Achados com evidência medida ou citação literal; correção na origem e medida antes/depois; roteiro de NVDA pronto para o discente; teste com usuários registrado como trabalho futuro do caminho até o produto |
| T49 | Testes da interface (7.10): as capturas de referência valem para o Edge no Windows (fontes e antisserrilhado mudam entre sistemas); os testes ponta a ponta rodam os modelos só na CPU, e a GPU fica coberta pela paridade da 6.2; os casos do RSNA só rodam onde as imagens existem; o limite de 1% dos pixels pode deixar passar uma mudança pequena | Referências geradas e conferidas duas vezes nesta máquina; README explica como gerar referências próprias; paridade CPU × GPU já medida (D6.4); os casos do RSNA rodaram aqui (112 de 112) |
| T48 | Acessibilidade (7.9): a conformidade foi verificada por ferramenta automática (axe-core), teclado e inspeção, sem leitor de tela (NVDA, JAWS) e sem usuários com deficiência; ferramentas automáticas acham só parte dos problemas; no celular com texto a 200% a página ainda rola na horizontal | Auditoria reproduzível (`npm run auditar`) e tabela critério a critério; revisão manual das regras incompletas; teste com leitor de tela na auditoria da 7.11; avaliação com usuários como trabalho futuro |
| T47 | Perfil na ferramenta (7.8c.2): a escolha do hospital é do usuário e fica lembrada no navegador, então um hospital errado aplica o limiar errado; o monitoramento zera quando a ferramenta é fechada, e uma sessão curta pode nunca fechar uma janela de 100 exames; os perfis instalados são demonstrações, não hospitais reais | O hospital usado aparece em todo resultado e a ajuda do formulário diz o que vai acontecer; perfil preso ao SHA-256 do modelo; monitoramento sem gravar dados por decisão de privacidade (D7.18), com persistência como trabalho futuro do caminho até o produto; demonstrações nomeadas como tal |
| T46 | Validação local (7.8c.1): as demonstrações não são hospitais reais (a metade B é o teste do próprio módulo, já lido; o VinDr não tem ID de paciente, então cada imagem conta como paciente e o IC fica estreito); o piso de 100/100 vem da literatura de modelos de regressão, não de redes; a sensibilidade-alvo de 0,90 é a mesma para todos os hospitais; o limiar local muda o comportamento do módulo no hospital de origem | Regra congelada antes de qualquer dado; ponto de operação por validação cruzada; demonstrações relatadas como ilustração do procedimento; escolha da sensibilidade-alvo e uso do perfil na ferramenta decididos na 7.8c.2; perfil preso ao SHA-256 do módulo |
| T45 | Leitura única (5C.3): o teste do VinDr já foi lido três vezes (5.9d, 5.9e, 5C.3), sempre por modelos pré-registrados, mas o reúso acumula; o recorte tira o abdome da entrada, então a comparação do Grad-CAM com modelos de imagem inteira não é igual; a segmentação falha mais nas pneumonias (87% contra 98% plausíveis); rótulo de um radiologista; o BRAX (único teste ainda intocado) não foi lido | Cada leitura com pré-registro e SHA-256; o teste do VinDr passa a ser tratado como gasto (nenhuma nova escolha pode usá-lo; Dwork et al. 2015); AUC só nas plausíveis igual; ressalva do recorte registrada junto do Grad-CAM; BRAX fica como única confirmação possível, mas não será usado no TCC (D5C.14): limitação definitiva |
| T44 | Teste final (5C.1c): a condição S4 de substituição foi criada depois de ver o limiar da 5C.2e na validação; o teste do VinDr e a metade B já foram lidos por outros modelos; a régua (aprovado/parcial/reprovado) foi herdada da 5.9d, sem justificativa clínica própria | S4 só torna a substituição mais difícil (conservadora) e foi congelada antes de qualquer leitura de teste; nenhuma escolha da 5C olhou esses testes; régua mantida para comparar com a EfficientNet; desfecho provável registrado antes da leitura |
| T37 | Adaptação ao VinDr: teste já lido na 5.9d (para outros modelos); divisão por imagem sem ID de paciente; rótulo de um radiologista; pHash ≤ 4 com falsos positivos | Resultado relatado como 'com adaptação local' e a 5.9d continua sendo o de generalização; escolhas só na validação; análise sem duplicatas como principal (regra pré-registrada) e com todas as imagens também relatada (§2.37) |
| T28 | Instabilidade de predição: 0,9–1,7% das imagens trocam de classe entre sementes, algumas com p > 0,99 num dos modelos | Calibração e limiar na validação (5.4); ensemble de sementes descritivo; zona de incerteza na interface; declarar que o modelo distribuído é uma de várias realizações possíveis |

---

## 4. Auditoria da literatura (material para Introdução/Discussão)

### 4.1 Pneumonia (Kermany e afins)
| Trabalho | Achado metodológico | Página |
|---|---|---|
| Kermany et al. 2018 (Cell) | Teste usado para selecionar o modelo ("best performing model was kept"). **Replicado (5.7):** época pelo teste +1,8 p.p.; com o limiar também no teste, 0,936 (relatado: 0,928); piora o RSNA (−0,008) | p13 |
| Salehi et al. 2021 (BJR) | SMOTE/augmentation **antes** do split 80/20; os autores admitem o mesmo paciente em treino e teste | p3, p6 |
| Sebastian & Ankayarkanni 2025 | Re-split 70/15/15 **por imagem**, sem agrupar por paciente; a ResNet-50 padrão, **mesmo com** tratamento do desbalanceamento, tem especificidade de 65,4% (Variante 1; corrigido na etapa 5.4: antes estava citado como "sem tratamento") | p6–7; Tab. 6, p. 14 |
| Kundu et al. 2021 (PLOS ONE) | CV 5-fold por imagem; sem conjunto de validação separado. **RSNA (5.6):** "AUC" igual à acurácia em todas as dobras (Tab. 5) — indício de AUC sobre classes previstas; contagens de "Lung Opacity" (20.599) e "No Lung Opacity" (6.002) aparentemente invertidas em relação às 6.012 opacidades do RSNA (Tab. 3) | p13–15 |
| Buriboev et al. 2025 (Sensors) | Splits inconsistentes (4173/624/1066 × 70/20/10); CL do CLAHE em escala [0,1] ≠ `clipLimit` do OpenCV | p4, p20; p5–9 |

### 4.2 Doença cardíaca
| Trabalho | Achado | Observação |
|---|---|---|
| Upadhyayula & Pothugunta 2025 (medRxiv) | Usa o `heart.csv` do Kaggle (1025 linhas = Cleveland com 723 duplicatas, alvo invertido; §2.16) | RF/XGBoost com 0,97 e AUC 0,99 (p. 11–12); **reproduzidos** pelo split aleatório do arquivo duplicado (etapa 2.6(d): 0,997) |
| Alsabhan & Alfadhly 2025 (Sci Rep) | Diz usar a junção dos 4 centros (p. 3); o teste de 204 sugere o `heart.csv` do Kaggle (~1.020 linhas), mas a RF com 0,878 é incompatível com duplicatas não removidas → **origem incerta**; SMOTE antes do split; split único 80/20 | Tab. 2, p. 6: LR 0,848, RF 0,878, LightGBM 0,882, CatBoost 0,897. **Não comparar diretamente** |
| Nissa et al. 2024 (Computation) | Não usa o Cleveland (Kaggle, 8763 linhas) | Não comparável |
| Ahmadian et al. 2025 (Algorithms) | Hold-out de 60 linhas: 93,3%; **CV 10-fold: 86,2%**; LR em CV 10-fold: 0,798–0,835 (Tab. 8, p. 14) | Usar o número de CV como referência; o *k* da seleção ANOVA foi escolhido olhando a própria CV |

**Faixa honesta no Cleveland-303:** ~77–87% de acurácia (Detrano 1989: 77–81% externo; Ahmadian 2025: 86,2% em CV).

### 4.3 Referências a incluir que não estão na pasta `explore/`
- **Tabular / XAI:** Diamond & Forrester 1979 (probabilidade pré-teste; NEJM 300:1350); Apley & Zhu 2020 (ALE); Ribeiro, Singh & Guestrin 2016 (LIME; está em `explore/`, arXiv 1602.04938); Kish 1965 (tamanho efetivo da amostra).
- **Ablação e atalhos (etapa 5.2):** Geirhos et al. 2020 (*Shortcut learning in deep neural networks*, Nature Machine Intelligence); Zech et al. 2018 (PLOS Medicine; CNNs de raio-X de tórax que generalizam mal entre hospitais). Conferir as referências antes de citar.
- **Avaliação e calibração (etapa 5.4):** Guo et al. 2017 (*On calibration of modern neural networks*, ICML; temperature scaling e ECE); Ewald 2006 (limiar *post hoc*; citado em Kuhn p. 425); Holm 1979; DeLong et al. 1988. Conferir antes de citar.
- **Explicabilidade de imagens (etapa 5.5):** Selvaraju et al. 2017 (Grad-CAM, ICCV); Adebayo et al. 2018 (*Sanity checks for saliency maps*, NeurIPS); Zeiler & Fergus 2014 (oclusão, ECCV); Ghorbani et al. 2019 e Kindermans et al. 2019 (fragilidade dos mapas; citados por Molnar). Conferir antes de citar.
- **Augmentation (etapas 5.4b e 5.4c):** Zhong et al. 2020 (*Random erasing data augmentation*, AAAI; citado por Shorten & Khoshgoftaar 2019, p. 15); DeVries & Taylor 2017 (*Cutout*; p. 15); Goodfellow et al. 2016, §7.4 (dataset augmentation). Conferir antes de citar.
- **Arquiteturas e variabilidade (etapa 5.3):** Milani Fard et al. 2016 (*Launch and iterate: reducing prediction churn*, NeurIPS); Summers & Dinneen 2021 (*Nondeterminism and instability in neural network optimization*, ICML). Conferir antes de citar.
- **Treino de redes (etapa 5.1):** Goodfellow, Bengio & Courville 2016 (*Deep Learning*, MIT Press; §7.8 early stopping, §11.5 depuração; a pasta tem só os links); Zhang et al. 2017 (*Understanding deep learning requires rethinking generalization*, ICLR; rótulos aleatórios); Kolesnikov et al. 2020 (BiT, ECCV; cabeça zerada); Loshchilov & Hutter 2019 (AdamW, ICLR); Micikevicius et al. 2018 (precisão mista, ICLR).
- **Visão / XAI:** Breiman 2001b (*Statistical Modeling: The Two Cultures*, efeito Rashomon); Selvaraju 2017 (Grad-CAM); Adebayo 2018 (sanity checks); Guo 2017 (temperature scaling).
- **Estatística e validação:** Hastie, Tibshirani & Friedman 2009 (ESL, §7.2–7.3, viés-variância); Peduzzi et al. 1996 e Riley et al. 2020 (eventos por variável / tamanho amostral); Hawkins et al. 2003 (holdout × CV); DeLong 1988; Sun & Xu 2014 (DeLong rápido); Nadeau & Bengio 2003; Bouckaert & Frank 2004; Corani & Benavoli 2015; Benavoli et al. 2017 (JMLR, testes bayesianos/ROPE); Holm 1979; Demšar 2006; Varma & Simon 2006; Cawley & Talbot 2010; Yeo & Johnson 2000; Akiba et al. 2019 (Optuna); Bergstra et al. 2011 (TPE).
- **Diretrizes e interação humano-IA:** Collins 2024 (TRIPOD+AI); CLAIM 2024; Amershi 2019 (Human-AI guidelines).
- **Recorte do pulmão (etapa 5C.2c):** DeGrave, Janizek & Lee 2021 (*AI for radiographic COVID-19 detection selects shortcuts over signal*, Nature Machine Intelligence); Zhao et al. 2017 (PSPNet, CVPR); Lian et al. 2021 (ChestX-Det / SAR-Net, IEEE TMI). Conferir antes de citar.
- **Aumentação que imita outros aparelhos (etapa 5C.2d):** Shorten & Khoshgoftaar 2019 (p. 8, 9 e 11); Zhang et al. 2020 (*Generalizing deep learning for medical image segmentation to unseen domains via deep stacked transformation*, IEEE TMI 39(7); aumentação empilhada); Gulrajani & Lopez-Paz 2021; Gelman & Loken 2013 (*The garden of forking paths*; escolha depois de ver os dados, T42). Conferir antes de citar.
- **Modelo final e limiar (etapa 5C.2e):** Zech et al. 2018 (*Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs*, PLOS Medicine 15(11): e1002683): limiar pela sensibilidade-alvo em cada conjunto, p. 6; AUC somada 0,931 contra 0,805 e 0,733 por hospital e modelo trivial da prevalência 0,861, p. 8; explicação pela calibração à prevalência, p. 11 (páginas conferidas no PDF em 2026-12-05).
- **Auditoria de UX/UI (etapa 7.11):** Nielsen (1994), *10 Usability Heuristics for User Interface Design* (Nielsen Norman Group); W3C (2023), WCAG 2.2; NV Access, *NVDA* (leitor de tela). Conferir antes de citar.
- **Acessibilidade (etapa 7.9):** W3C (2023), *Web Content Accessibility Guidelines (WCAG) 2.2* e *Understanding WCAG 2.2* (critérios 1.4.4, 1.4.10, 1.4.12, 2.1.4, 2.4.11, 2.5.8 e as exceções de 1.4.10 e 3.1.2); Deque Systems, *axe-core* 4; Braille Institute, *Atkinson Hyperlegible Next*.
- **Validação local (etapa 7.8c.1):** Youssef et al. 2023 (*External validation of AI models in health should be replaced with recurring local validation*, Nature Medicine 29: 2686–2687); Vergouwe et al. 2005 (*Substantial effective sample sizes were required for external validation studies of predictive logistic regression models*, J Clin Epidemiol 58(5): 475–483); Collins et al. 2016 (*Sample size considerations for the external validation of a multivariable prognostic model: a resampling study*, Stat Med 35(2): 214–226); Steyerberg 2019 (*Clinical Prediction Models*, 2.ª ed., cap. 20, atualização e recalibração); Van Calster et al. 2019 (*Calibration: the Achilles heel of predictive analytics*, BMC Medicine 17: 230); Sculley et al. 2015, p. 7. Conferir páginas antes de citar.
- **Consolidação da Fase 5C (etapa 5C.4):** Cherian et al. 2005 (*Standardized interpretation of paediatric chest radiographs for the diagnosis of pneumonia in epidemiological studies*, Bulletin of the WHO 83(5): 353–359; concordância entre leitores); Zech et al. 2018, p. 11 (calibração e limiar dependem do hospital). Conferir antes de citar.
- **Leitura única do teste final (etapa 5C.3):** Selvaraju et al. 2017 (Grad-CAM na margem da sonda); DeLong et al. 1988 e Sun & Xu 2014 (comparação pareada de AUCs); Holm 1979; Dwork et al. 2015 (*The reusable holdout: preserving validity in adaptive data analysis*, Science 349(6248): 636–638; reúso de um conjunto de teste, T45). Conferir antes de citar.
- **Portão "é radiografia?" (etapa 7.12):** Hendrycks & Gimpel 2017 (ICLR; detecção de entradas fora da distribuição como linha de base); Hendrycks, Mazeika & Dietterich 2019 (ICLR; *outlier exposure*, treinar com exemplos de fora tirados de uma base auxiliar); Lee et al. 2018 (traços intermediários); Fei-Fei, Fergus & Perona 2004 (CVPR Workshop; Caltech-101); Bansal 2018 (Intel Image Classification, Kaggle); NEMA PS3.3 (DICOM: *Modality*, *Body Part Examined*); Goldberg 1991 (aritmética de ponto flutuante: somas em ordem diferente dão resultados diferentes).
- **Domínio e generalização (etapas 7.8b e 5C):** Lee et al. 2018 (NeurIPS; Mahalanobis, combinação de camadas); Ledoit & Wolf 2004; Youssef et al. 2023 (validação local); Cohen et al. 2022 (TorchXRayVision; conjuntos do pré-treino); Reis et al. 2022 (BRAX, *Scientific Data* 9:487); Gulrajani & Lopez-Paz 2021 (generalização de domínio; o método de escolha do modelo faz parte do algoritmo); Goodfellow et al. 2016, §15.2 (transferência e adaptação de domínio; livro em `explore/1.`, por links). Conferir antes de citar.
- **Regulação (caminho até o produto):** ANVISA RDC 657/2022 (SaMD) e RDC 751/2022 (dispositivos médicos); ISO 13485; IEC 62304; ISO 14971; IEC 62366. Conferir o texto vigente antes de citar (a RDC 657 está em revisão para IA).

---

## 5. Figuras e tabelas planejadas
- [x] Fluxograma do sistema → `15_f01_sistema` (etapa 8.2)
- [x] Diagrama do protocolo de avaliação → `15_f02_protocolo` (etapa 8.2); figura central nova: `15_f03_auc_dentro_fora` (AUC no hospital de origem × fora); vazamento num só gráfico: `15_f04_vazamento`
- [x] **Candidata ao artigo:** AUC dos 6 modelos + diferença pareada para a LR (`03b_auc_modelos.png`); otimismo/sobreajuste por modelo (`03b_otimismo_sobreajuste.png`); convergência e sentinelas (`03b_convergencia_busca.png`, `03b_sentinelas.png`): suplementar
- [x] **Candidata ao artigo:** probabilidades bayesianas de equivalência com a LR (`04_bayes_rope_vs_lr.png`); diagrama de diferença crítica (`04_diferenca_critica.png`): suplementar
- [x] **Candidatas ao artigo:** calibração por sexo antes/depois (`04a_calibracao_sexo.png`); zona equívoca (`04a_zona_equivoca.png`); calibração dos 6 modelos e curvas de aprendizado (`04a_calibracao_modelos.png`, `04a_curvas_aprendizado.png`): suplementar
- [x] **Candidatas ao artigo:** coeficientes da LR com IC bootstrap (`04c_coeficientes_lr.png`); teste de estresse com exames ausentes e outros centros (`04c_estresse_ausentes_centros.png`)
- [x] **Candidatas ao artigo:** curvas de validação viés × variância (`04e_curvas_validacao.png`); decomposição (`04e_decomposicao_vies_variancia.png`); holdout único × CV aninhada (`04e_holdout_unico.png`) — esta última é forte para Métodos/Discussão
- [x] **Candidatas ao artigo:** valor de `ca` + `thal` e CatBoost × LR sem eles (`04d_valor_ca_thal.png`); três faixas do modelo reduzido (`04d_zona_equivoca_reduzido.png`)
- [x] AUC nos 30 folds + busca × avaliação (`03_auc_folds_externos.png`); convergência e hiperparâmetros (`03_lr_busca_hiperparametros.png`); sentinela aninhada (`03_sentinela_aninhada.png`): suplementar
- [x] Tabela 1: características dos datasets → `14_t01_bases` (etapa 8.1); as 10 tabelas finais, em CSV e LaTeX, estão em `reports/tables/14_t*.csv` e `reports/tables/latex/` (§2.70)
- [x] Tabela 1 clínica do Cleveland por classe → `reports/tables/01_tabela1_caracteristicas.csv` (etapa 1.1)
- [x] Figuras da EDA (300 dpi) → `reports/figures/01_*.png`; candidatas ao artigo: `01_categoricas_prevalencia` e `01_associacao_univariada`
- [x] **Figura central (parte tabular pronta):** "protocolo da literatura × protocolo correto" → `reports/figures/04b_vazamento_protocolos.png` (etapa 2.6); a parte de imagens está em `13b_vazamento.png` e `13b_controle.png` (etapas 5.7–5.7b)
- [x] **Candidatas ao artigo:** importância SHAP LR × CatBoost (`05_shap_importancia.png`); beeswarm da LR recalibrada (`05_shap_beeswarm_lr.png`); estabilidade entre folds (`05_shap_estabilidade.png`); interações e dependência (`05_shap_interacoes_dependencia.png`): suplementar
- [x] **Candidatas ao artigo:** concordância global entre os 6 modelos (`05b_shap_concordancia_global.png`) e local por paciente (`05b_shap_concordancia_local.png`)
- [x] **Candidata ao artigo:** os 5 estudos de caso em cascata (`05c_casos_waterfall.png`); a tabela do perfil dos falsos-negativos (§2.19) é forte para Resultados/Discussão
- [x] **Candidatas ao artigo:** LIME × SHAP (`06_lime_shap_concordancia.png`) e o exemplo das 10 repetições (`06_lime_exemplo.png`); estabilidade por largura e N (`06_lime_estabilidade.png`) para o suplementar
- [x] **Candidatas ao artigo:** inversão da idade (`06b_idade_ajuste.png`) e efeitos por categoria (`06b_efeitos_categorias.png`); ALE das contínuas (`06b_ale_continuas.png`) para o suplementar; tabela de síntese esperado × modelo (§2.21) para a Discussão
- [x] Sentinela de rótulos embaralhados (`02_rotulos_embaralhados.png`) e controle positivo (`02_controle_positivo_selecao.png`): suplementar ou Métodos
- [x] Figura/tabela: prevalência por incidência AP/PA no RSNA (confundidor): tabela em `07_img_inspecao_datasets` §5 e figura `07b_divisoes.png` (completo × equilibrado)
- [x] **Candidatas ao artigo (Fase 4):** compressão por classe e parte (`07_kermany_compressao.png`), sonda de metadados (`07_sonda_metadados.csv`), atalho residual × domínio (`08_atalho_dominio.png`), divisões (`07b_divisoes.png`); suplementar: `07_kermany_geometria.png`, `07_amostras.png`, `07_rsna_caixas.png`, `08_contraste_modos.png`, `08b_augmentation.png`
- [x] Tabela comparativa com a literatura, com coluna "protocolo de validação" (`11_literatura.csv`)
- [x] Ablação (`09b_ablacao_validacao.png`) e curvas treino × validação (`09b_curvas_treino_val.png`): Resultados/fundamentos (viés × variância)
- [x] Kermany × RSNA por configuração (`09b_rsna_descritivo.png`): suplementar; tabela de margem por incidência × rótulo na Discussão
- [x] Comparação das arquiteturas na validação (`10_validacao_arquiteturas.png`) e curvas treino × validação (`10_curvas_treino_val.png`): Resultados (viés × variância, excesso de confiança)
- [x] RSNA por arquitetura e incidência (`10_rsna_incidencia.png`): Discussão (T25, T27); tabela de instabilidade entre sementes: Resultados/Discussão
- [x] Teste de sanidade do loop: decorar 1 lote com rótulos reais, sorteados e backbone congelado (`09_overfit_lote.png`): suplementar ou seção de fundamentos
- [x] ROC/PR no teste com o ponto de Kermany 2018 (`11_roc_pr_teste.png`) e matriz de confusão + confiabilidade (`11_confusao_calibracao.png`): Resultados
- [x] **Atalho geométrico** (`11_atalho_geometria.png`) e exemplo contrafactual (`11_contrafactual_exemplo.png`): figura central da Discussão de visão
- [x] Remediação 5.4b: forma aparente por classe (`11b_forma_aparente.png`), invariância às intervenções (`11b_contrafactual.png`) e **atalho das bordas lisas** (`11b_faixas.png`): Resultados/Discussão de visão; exemplos e curvas (`11b_augmentation_exemplos.png`, `11b_curvas.png`): suplementar
- [x] Remediação 5.4c: invariância das 5 versões a recorte e faixas (`11c_invariancia.png`): figura-resumo das remediações para a Discussão; exemplos e curvas (`11c_augmentation_exemplos.png`, `11c_curvas.png`): suplementar
- [x] SHAP beeswarm + waterfall (etapas 3.1 e 3.3); estabilidade do LIME (etapa 3.4)
- [x] Grad-CAM no Kermany (5.5): sanidade em cascata (`12_sanidade_cascata.png`), galeria VP/FP/VN/FN (`12_galeria_teste.png`), mapas médios (`12_mapas_medios.png`), **mapa sob intervenções** (`12_intervencoes.png`, candidata a figura central da Discussão de XAI), Grad-CAM × oclusão (`12_gradcam_oclusao.png`)
- [x] **Figura central (parte de imagens):** replicação do vazamento (`13b_vazamento.png`: próprio teste × RSNA) e controle das coortes (`13b_controle.png`: acurácia por coorte × RSNA) — etapas 5.7–5.7b; par natural de `04b_vazamento_protocolos.png`
- [x] **5.9:** pacientes reais e auditoria de T11 (`13c_rsna_nih.png`, suplementar); adaptação à coorte (`13d_adaptacao.png`, Resultados/Discussão); **módulo adulto** (`13e_modulo_adulto.png`: ROC por incidência, calibração, Grad-CAM × caixas; Resultados)
- [x] RSNA (5.6): AUC geral e por incidência de todos os modelos (`13_rsna_auc.png`, figura central da validação externa), margem por classe × incidência (`13_incidencia.png`), Grad-CAM × caixas (`13_gradcam_caixas.png`), curvas do ajuste fino (`13_ajuste_fino_curvas.png`, suplementar)
- [x] Captura da interface → `15_f05_interface_raio_x` e `15_f06_interface_cardiaco` (300 dpi em 16 cm; etapa 8.2)

---

## 6. Diário por etapa
| Etapa | Data | Nota para o artigo |
|---|---|---|
| 0.1 | 2026-11-10 | Ambiente e versões (§2.1) |
| 0.2 | 2026-11-10 | Sementes, caminhos, versionamento (§2.2) |
| 0.3 | 2026-11-25 | Cleveland verificado contra a documentação oficial (§2.3) |
| 0.4 | 2026-11-25 | Kermany: cópia duplicada no .zip, IDs de paciente, duplicatas, atalho RGB (§2.4; T6–T10) |
| 0.5 | 2026-11-26 | RSNA: rótulos coerentes, confundidor AP/PA, sem ID de paciente real (§2.5; T11–T14) |
| 0.6 | 2026-11-26 | Benchmark de GPU; batch 32; ≤4 h de protocolo; bugs channels_last e Sysmem Fallback (§2.6) |
| 1.1 | 2026-11-27 | EDA: amostra = Detrano Tab. I; viés de espectro; sem ausência informativa; decisões D1.1–D1.9 (§2.7; T15–T17); correção 4/2 em §2.3 |
| 1.2 | 2026-11-28 | Pipelines por família; sentinela de rótulos embaralhados ≈ 0,50; controle positivo 0,71 × 0,49; custo das TS da CatBoost (§2.8) |
| 2.1 | 2026-11-28 | CV aninhada 3×10/5 + Optuna 50; LR AUC 0,913 (IC corrigido 0,874–0,951); otimismo ≈ 0; sentinela aninhada nula; alerta de calibração nas mulheres (§2.9) |
| 2.2 | 2026-11-28 | 5 modelos: nenhum supera a LR (0,903–0,911); otimismo e gap crescem com a flexibilidade; Ordered não ajuda; faixas ampliadas sem efeito; correção sobre Alsabhan (§2.10; T18) |
| 2.3 | 2026-11-28 | Nenhuma diferença de AUC (t corrigido, Bayes/ROPE, Friedman, DeLong); campeão = LR; RF com Brier pior; CatBoost como árvore de referência (§2.11) |
| 2.4 | 2026-11-28 | Curvas em platô (teto = informação); L2 superestima o risco feminino → Platt + sexo corrige; limiar 0,5 calibrado; zona equívoca com 23% indeterminados (§2.12) |
| 2.5 | 2026-11-28 | Modelo final reprodutível (≤ 1e-12) + model card; sem `ca`/`thal` o risco é subestimado (CITL +1,18); outros centros como teste de estresse; propõe a 2.5b (§2.13; T19) |
| 2.5c | 2026-11-28 | Viés-variância confirmado; ótimo depende da métrica (RF: AUC × Brier); holdout único de 61 pacientes varia de 0,81 a 0,99; LR com 0,8% de variância; EPV 6,3 justifica L2 (§2.14) |
| 2.5b | 2026-11-28 | Modelo reduzido sem `ca`/`thal` (`slope` mantido): AUC 0,877, calibrado, 6% dos doentes em baixo risco contra 20% da imputação; `ca` + `thal` valem +0,035 de AUC; regra da interface (§2.15; contribuição 10) |
| 2.6 | 2026-11-28 | Replicação do vazamento: duplicatas +17–19 p.p. (RF/XGBoost), split único de 0,67 a 0,95, SMOTE +1,5–2,5, seleção +1,0–1,7, não aninhada +0,003–0,010 de AUC; todos favorecem os modelos flexíveis; `heart.csv` do Kaggle = Cleveland duplicado com alvo invertido (§2.16) |
| 3.1 | 2026-11-28 | SHAP exato (erro ~1e-15) da LR recalibrada e da CatBoost; top-3 `ca`/`thal`/`cp` = literatura; estável (ρ 0,91–0,92); interações = 11,7%; sexo inclui o termo de recalibração; idade como exemplo de não causalidade (§2.17) |
| 3.2 | 2026-11-29 | Concordância: global alta (W 0,92; top-3 `ca`/`thal`/`cp` em 5 de 6), local moderada (top-1 igual em 63–73% nos boostings), direções robustas; RF afetada pela codificação one-hot com `mtry` = 1 (§2.18) |
| 3.3 | 2026-11-29 | 5 casos fora-da-amostra; FN = doença de 1 vaso com exames normais (100% dos 8), FP dominado por cálcio coronário; completo × reduzido; textos de interface (§2.19) |
| 3.4 | 2026-11-29 | LIME estável (Jaccard 0,94) mas quase global (tamanho efetivo 99%) e de fidelidade moderada (R² 0,65); concorda com o SHAP em direção (100%) e ranking global (ρ 0,94), não no fator principal (42%); LIME fora da tela do paciente (§2.20; T20) |
| 3.5 | 2026-11-29 | Direções plausíveis; paradoxo da dor assintomática (encaminhamento); idade inverte de sinal ao ajustar por FC máxima e vasos; forma do efeito depende do modelo; `ca` linear extrapola a explicação, não a probabilidade; paginação de Detrano corrigida (§2.21; T21) |
| 4.1 | 2026-11-29 | Atalho de compressão no treino do Kermany (normais ~q95, pneumonias ~q75; teste todo ~q75): sonda de metadados com AUC 1,00 no treino × 0,38 no teste; atalho de tamanho em treino e teste; incidência do RSNA com AUC 0,795 (§2.22; T22–T23) |
| 4.2 | 2026-11-29 | Divisão por paciente (validação 747; 0 sobreposição); a divisão por imagem vaza 56% do teste; RSNA 60/10/30 e subconjunto equilibrado por incidência (AUC 0,795 → 0,50) (§2.22) |
| 4.3 | 2026-11-29 | Cache 256 px por área reprodutível; reduz a assinatura de compressão (0,985 → 0,667); recompressão inútil; HE aproxima os histogramas dos domínios; bug do OpenCV com caminho não-ASCII corrigido (§2.22) |
| 4.4 | 2026-11-29 | DataLoader reprodutível, augmentation sem espelhamento, pesos 1,94/0,67, 4 workers (~700–950 img/s) (§2.22) |
| 5.1 | 2026-11-29 | Loop em dois estágios; perda inicial = ln 2 (cabeça zerada; N(0; 0,01²) falhou pela norma das características); decora 1 lote, inclusive com rótulos sorteados; reprodutível bit a bit na GPU; ≤ 4,7 h para 5.2 + 5.3 (§2.23) |
| 5.2 | 2026-11-29 | 20 treinos (2,1 h): rede inteira > linear probe (ΔAUC 0,006); contraste sem ganho mensurável → rede inteira sem realce; regra 1 EP (o IC pareado não é monotônico); RSNA: AP normal > PA com opacidade (T25); AUC sobre a margem (§2.24) |
| 5.3 | 2026-11-29 | 9 treinos (2 copiados, 7 novos, 1,2 h): EfficientNet-B0 = DenseNet-121 (0,9991) > ResNet-50 (0,9984) → referência EfficientNet-B0; viés baixo, variância e excesso de confiança crescem com o tamanho; 0,9–1,7% das predições mudam com a semente (T28); no RSNA a ordem se inverte (T27); glossário criado (§2.25) |
| 5.4 | 2026-11-29 | Teste oficial, avaliação única pré-registrada: AUC 0,974, sens 0,992, esp 0,714 (meta não atingida); ResNet-50 com AUC maior no teste (Δ 0,008), escolha mantida; intervenções na validação: compressão neutralizada, **atalho geométrico** (proporção) explica a especificidade baixa (T29); desacordo entre sementes como sinal de incerteza; citação de Sebastian corrigida (§2.26) |
| 5.4b | 2026-11-29 | Remediação pré-registrada (critérios às 20:18:25, antes dos treinos): 2 braços de estiramento × 3 sementes; **nenhum aprovado** (C1 0,870/0,881 < 0,90) → fica a 5.3 e o teste não é relido; efeito parcial (recorte 0,55 → 0,88; RSNA 0,750 → 0,796); diagnóstico revela o **atalho das bordas lisas** (T30), reforçado pelo preenchimento preto (§2.27) |
| 5.4c | 2026-11-29 | Segunda remediação pré-registrada (22:25:03): sem preenchimento + faixas lisas aleatórias, C1–C5 + C6; **nenhum aprovado** (C1 0,725/0,679), C6 aprovado (0,948); dependência geométrica cortada pela metade nas duas tentativas, C1 piora por menor confiança nas normais; ρ natural nas normais ≈ 0; fim das tentativas, referência da 5.3 mantida, aviso de fora da distribuição na interface (§2.28) |
| 5.5 | 2026-11-30 | Grad-CAM pré-registrado (23:53:17): sanidade em cascata **aprovada** (Spearman final ≤ 0,003); VP e FP com evidência nos pulmões e mapas médios parecidos (ρ 0,84); faixas cinza fora dos pulmões viram a decisão e movem o mapa para dentro dos pulmões (**explicação plausível, decisão por atalho**, T31); oclusão concorda moderadamente; mapas variam entre arquiteturas (§2.29) |
| 5.6 | 2026-11-30 | RSNA pré-registrado (00:30:18), teste lido uma vez: zero-shot 0,922 geral e 0,86 dentro das incidências; rede = detector de incidência em adultos (T25); referência é a pior arquitetura fora do domínio (T27) e as remediações a superam (+0,009 a +0,018); ajuste fino 0,980 sem ganho do pré-treino pediátrico; Grad-CAM localiza só após o ajuste; auditoria de Kundu 2021 (§2.30) |
| 5.7 | 2026-11-30 | Replicação do vazamento pré-registrada (02:17:22): divisão por imagem e augmentation antes reproduzem a literatura (0,976/0,975 × 0,888); seleção + limiar pelo teste 0,936 (Kermany: 0,928); no RSNA, seleção pelo teste piora (−0,008), augmentation antes empata e divisão por imagem melhora (+0,016, H2 refutada); decomposição por coorte: o correto já tem 0,981 na coorte de desenvolvimento (§2.31) |
| 5.7b | 2026-11-30 | Subetapa criada para o confundidor da 5.7 (pré-registro 03:36:45): controle misturado sem vazamento mantém 96% do ganho interno (H3) e supera o correto no RSNA (+0,019), +0,003 acima da divisão por imagem (H4 formalmente refutada); inflação = redivisão/mistura de coortes, não vazamento de paciente; T32–T33 (§2.31) |
| 5.8 | 2026-11-30 | Consolidação da Fase 5 (sem GPU): síntese para o artigo (§2.32), metas do plano conferidas (AUC e sensibilidade atingidas; acurácia e especificidade não, explicadas por T29/T33), correções de consistência (contribuições 3 e 12, T7, T23, plano), suíte completa de testes |
| 5.9a | 2026-11-30 | A pedido do discente: mapeamento RSNA → NIH e anotações adjudicadas; 12.274 pacientes reais; 36,5% do teste antigo vazava paciente (ajuste fino limpo 0,967); teste novo de 3.000 imagens nunca lidas; divisão v2 (§2.33) |
| 5.9b | 2026-11-30 | Adaptação à coorte do teste oficial pré-registrada (09:54:58): metade B lida uma vez; adaptação + aug. 5.4c atinge as 4 metas (0,988/0,985/0,855/0,936) e vira o módulo pediátrico; só o limiar local também atinge; teste novo do RSNA confirma as remediações (T32) (§2.34) |
| 5.9c | 2026-11-30 | Módulo adulto pré-registrado (10:53:50), pacientes reais, teste novo lido uma vez: AUC 0,976 (AP 0,976; PA 0,974), sens/esp 0,902/0,952, ECE 0,019, sem dependência da incidência → aprovado; roteamento pela idade; 'não normais' 61% positivos (T35) (§2.35) |
| VinDr-PCXR | 2026-11-30 | Termo de uso do PhysioNet assinado pelo discente (https://physionet.org/sign-dua/vindr-pcxr/1.0.0/); rótulos baixados em `data/raw/vindr-pcxr/` e conferidos: teste com 170 pneumonias e 907 sem achados, leitura única; script de download dos DICOMs do teste com SHA-256 (§2.35) |
| 5.9d | 2026-11-30 | Teste pediátrico externo no VinDr-PCXR pré-registrado (20:42:15), lido uma vez: módulo pediátrico **reprovado** (AUC 0,698; sens 0,088; esp 0,989); todos os modelos do Kermany ≈ 0,70; módulo adulto 0,677 com erro oposto; Grad-CAM com pico no abdome (pointing game 0/162) (§2.36, T36) |
| 5.9e | 2026-12-01 | Adaptação ao VinDr-PCXR executada de forma autônoma a pedido do discente: critérios 00:11:40, teste de fumaça, download (7.728) conferido, 6 treinos, pontos de operação 07:56:24 e leitura única: `kermany_vindr` **parcial** (AUC 0,846; sens 0,917; esp 0,521; +0,154 sobre o coorte_54c), Kermany B 0,987; Grad-CAM nas lesões (pointing game 0,42); não substitui o módulo da ferramenta (§2.37, T37) |
| Termo de uso | 2026-12-01 | Radiografias do VinDr retiradas do histórico público do git pelo discente (filter-repo + push forçado; conferido em 43 commits); hashes novos: 5.9d a7609db, 5.9e 000d387 (§2.37, D5.82) |
| Fase 5 | 2026-12-01 | Gate: "Aprovado, mantém o coorte_54c, podemos avançar para a etapa 6.1" (D5.83) |
| 6.1 | 2026-12-01 | Caminho único arquivo → modelo (`vision/prepare.py`) com paridade bit a bit em 4 fontes; achado: o `pylibjpeg` (5.9d) mudava a decodificação do RSNA (±1 tom) → Pillow fixado em `read_rsna` (D6.2); `report.py` e `median_params` saem dos notebooks; 329 testes, cobertura 72% (§2.38) |
| 6.2 | 2026-12-01 | Módulos de raio-X empacotados (`models/xray/pediatrico`, `adulto`): pesos com SHA-256, manifesto, predições de referência, *model card* gerado do manifesto (10 itens de Abgrall), índice `models/manifest.json` com os 4 módulos; paridade de 100% com o experimento; inferência em float32 (D6.4: 2/2.209 decisões trocadas); card cardíaco com hash desatualizado corrigido (D6.5); 353 testes (§2.39) |
| 6.3 | 2026-12-01 | Replay da Fase 5 (34 testes: protocolo, números publicados e decisões refeitos pelo `src/`, diferença ≤ 10⁻¹²; divisão v2 refeita dos arquivos brutos); orquestradores sem GPU (14); `val_ensemble` deixou de ser copiado em 3 scripts (D6.8); a suíte passa sem `data/` (280 aprovados, 125 pulados, 0 falhas; D6.11); 405 testes, cobertura 72% → 86% (§2.40) |
| Fase 6 | 2026-12-01 | Gate: "Aprovado, podemos avançar para a etapa 7.1"; D6.7 decidida pela recomendação (*release* na publicação) |
| 7.1 | 2026-12-01 | Serviços cardíaco e de raio-X + esquemas Pydantic + exceções + textos fixos; faixa de entrada por módulo (pediátrico 0,93–1,65; aviso em 22% das pneumonias por causa do atalho geométrico); referência do SHAP versionada; correção da D6.4 (CPU × GPU ≤ 0,024 de margem); 433 testes (§2.41) |
| 7.2 | 2026-12-01 | App Streamlit (Início, Raio-X, Risco cardíaco, Sobre os modelos) sobre os serviços da 7.1; aviso de geometria do pediátrico como nota com a direção do atalho (D7.8: na validação, o aviso não marcava maior erro); rampa do Grad-CAM corrigida após renderizar (D7.9); 448 testes (§2.42) |
| 7.3 | 2026-12-01 | Entradas difíceis: PNG de 16 bits, DICOM colorido e de vários quadros, mensagens em português, alerta de escopo para tomografia e outras regiões (D7.10–D7.13); ponta a ponta na tela com `AppTest`; latência p95 0,15–0,16 s na CPU e 0,09 s na GPU (metas 5 s e 2 s); 489 testes (§2.43) |
| 7.3 (complemento) | 2026-12-01 | Pasta `casos_teste/` para testes manuais (8 fichas cardíacas, 21 casos de raio-X, resultados esperados calculados pelos serviços); idade DICOM em número puro (RSNA) passou a ser lida (D7.14) (§2.44) |
| 7.4 | 2026-12-03 | Fase 7B criada a pedido do discente (interface profissional antes da Fase 8); versão beta (Streamlit) registrada em 18 prints (§2.45) |
| 7.5 | 2026-12-03 | Descoberta de UX: personas e jornadas como hipóteses, avaliação heurística da beta (14 problemas), 5 princípios, inventário de 46 funcionalidades rastreáveis, métricas sem telemetria (D7.17–D7.18) (§2.46) |
| 7.6 | 2026-12-03 | Tecnologia decidida (React + FastAPI, D7.15); API local com erros em português e camada do mapa; API passou a responder em 1,8 s em vez de 8,4 s (D7.19) (§2.47) |
| 7.8 | 2026-12-04 | Aplicação web com as 4 telas sobre a API local; alertas com nível (D7.24); erro 500 da pré-visualização corrigido (D7.25); defeitos de layout no celular e no painel estreito achados ao renderizar; 44 testes da interface (§2.49) |
| 7.8b | 2026-12-04 | Detector de radiografia fora do domínio (Mahalanobis na penúltima camada) pré-registrado e **reprovado** (VinDr 0,4% marcado, AUC 0,576; crianças no adulto 7,1%); regra pré-registrada aplicada: negativo do pediátrico vira inconclusivo (D7.30); exploratório: blocos 3–4 separam os hospitais (AUC 0,98), a última camada não (0,50) (§2.50) |
| 7.8b (2ª rodada) | 2026-12-04 | Detector nos blocos 3–4 pré-registrado com a mesma régua e conferido em imagens fora da escolha: **aprovado** nos dois módulos (teste do VinDr 92,9% marcado, AUC 0,978; falsos negativos marcados 95,5%; adultos do RSNA 95,5%; Kermany B 4,2%; crianças no adulto 93,9%; RSNA no adulto 7,9%); instalado e decidindo (D7.32): pneumonias do VinDr mostradas como negativo caem de 91% para 4,1%; o negativo dentro do domínio volta; exploratório: o detector também reage à leitura do arquivo (Kermany em 16 bits 56% marcado, T39) (§2.51) |
| 8.4 | 2026-12-11 | Referências (D8.4): `REFERENCIAS.md` com 156 entradas em ABNT, cada uma conferida em fonte externa (primeiro autor e ano), mais software, modelos e acervo; achados: a base da UCI se cita como de 1989, Cinà publicado em 2025, ICLR com ano do arXiv no OpenAlex, locais de editora não conferidos retirados; teste de cobertura das citações; README reescrito com fluxos, resultados, figuras e o guia preservado, conferido renderizado; uma falha intermitente em 1 de 63 testes de componentes da interface (1 em 4 execuções) (§2.74; T55) |
| Fase 8 encerrada | 2026-12-11 | Gate da 8.3 aprovado. O BRAX fica fora do TCC por prazo (D5C.14): a 5C.1b, a 5C.5 e a leitura 5 do pré-registro não são feitas, e a T45 vira limitação definitiva. Perguntas e respostas de 2026-12-10 registradas em `PERGUNTAS_E_RESPOSTAS.md` (sessão 2) (§2.73) |
| 8.3 | 2026-12-11 | Reprodutibilidade em três níveis e conferência automática (ambiente, dados, modelos, 327 verificações, 21 pré-registros em ordem); limitações por tipo de validade, com estado, cobertura das 54 ameaças conferida por teste (§2.72; D8.3) |
| 8.2 | 2026-12-10 | Figuras (D8.2): padrão único (16 cm, 300 dpi + PDF, vírgula, paleta validada por cálculo); 6 figuras novas, entre elas a F03 (AUC dentro × fora do hospital de origem) e as capturas da interface em alta resolução; inventário das 102 figuras (§2.71; T54) |
| 8.1 | 2026-12-10 | Tabelas finais (D8.1): 10 tabelas em CSV e LaTeX geradas dos resumos gravados, 147 números com IC, método e origem; IC corrigido para todas as métricas da CV do cardíaco; Wilson e Hanley–McNeil só onde faltava IC; 11 de 13 metas atingidas (§2.70; T53) |
| 7.13 | 2026-12-10 | Teste manual do discente: o R06 com o hospital Kermany perdia o alerta de desacordo. (1) Desacordo das 3 redes julgado sempre no limiar do módulo, onde o erro de 47% × 9% foi medido, na regra e na tela, com frase própria quando há hospital; (2) perfil de demonstração do Kermany regerado com meta de sensibilidade 0,95: limiar 84% → 69%, sensibilidade 0,90 → 0,95, especificidade 0,97 → 0,97 (pneumonias perdidas 19 → 10; alarmes falsos 3 → 4); desvio do adendo registrado (T52); 666 testes Python, 63 da interface e 118 ponta a ponta; D7.39 |
| 7.12 | 2026-12-06 | Gate da 7.11 aprovado, com o pedido de recusar o que não é radiografia. Recusa pelo cabeçalho DICOM (no lugar do alerta) e portão aprendido sobre os traços das redes pediátricas; 3 rodadas congeladas: 1.ª reprovada (VinDr 75,5% aceito), 2.ª aprovada mas instável (bloco 6), 3.ª aprovada e instalada (blocos 3 e 4; aceita 100%/99,97%/99,86%, recusa 100% de 11.942 fotos; C4 100%); R17 recusado e R22–R25 novos; 665 testes Python, 16 novos (§2.68; D7.38) |
| 7.11 | 2026-12-06 | Gate da 7.10 aprovado. Auditoria de UX/UI na aplicação pronta: 11 achados tratados (alerta contraditório, códigos internos no resumo, nomes internos dos hospitais, links repetidos, alvo pequeno, nome do mapa, h1 duplicado, barra cortada no celular, plurais); árvore de acessibilidade lida e roteiro de NVDA; resumo imprimível; `iniciar.bat`, `web/dist` versionado com carimbo, funcionamento sem internet testado; versão 1.0.0; prints da 1.0 × beta; 649 testes Python, 62 de unidade e 113 ponta a ponta (§2.67; D7.37) |
| 7.10 | 2026-12-05 | Gate da 7.9 aprovado. Playwright Test sobre a ferramenta real (CPU, Edge): 31 casos de `casos_teste/` pela tela, 2 perfis de hospital, 58 testes de acessibilidade (axe × 4 temas, 320 px, 200%, Tab) e 23 de regressão visual; 112 testes, todos passando; 2 defeitos achados e corrigidos (mapa vazio sem o texto próprio; clique perdido pelo aviso que empurrava a linha) (§2.66; D7.36) |
| 7.9 | 2026-12-05 | Gate da 7.8c.2 aprovado. Menu de acessibilidade (tamanho 100–200%, alto contraste, reduzir movimento, espaçamento do 1.4.12, fonte facilitada, foco reforçado), atalhos Alt+0…4, layout de tela estreita com texto ≥ 150%; `npm run auditar`: 81 verificações axe, 0 violações, teclado em 12 páginas sem problema, 320 px sem rolagem; 8 defeitos achados e corrigidos; tabela WCAG 2.2 AA critério a critério; 56 testes da interface (§2.65; D7.35) |
| 7.8c.2 | 2026-12-05 | Gate da 7.8c.1 aprovado com as quatro recomendações. Adendo congelado às 20:01:57 (sensibilidade-alvo do hospital entre 0,80 e 0,99); serviço, API e tela de Raio-X com o hospital: perfil "serve" → limiar e probabilidade locais; "não serve" → o modelo não roda; sem perfil → como antes, com aviso; detector de domínio inalterado; monitoramento da taxa de positivos só na memória; 4 prints; 640 testes Python (11 novos) e 52 da interface (§2.64; D7.34) |
| 7.8c.1 | 2026-12-05 | Gate da 5C.4 aprovado. Validação local pré-registrada (19:31:33): amostra ≥ 100/100, AUC, limiar local por sensibilidade 0,90 medido por validação cruzada agrupada, recalibração logística, régua da 5.9d, perfil do hospital preso ao SHA-256 do módulo; Kermany B **serve** (0,988; 0,90/0,97), VinDr treino + validação **não serve** (0,689; 0,90/0,22; 93% fora do domínio); 629 testes (8 novos) (§2.63; D7.33) |
| Caminho até o produto | 2026-12-04 | Pergunta do discente registrada como trabalho futuro: dados de muitos hospitais, validação clínica (leitores, prospectivo), regulação (ANVISA RDC 657/2022, ISO 13485, IEC 62304, ISO 14971, IEC 62366), integração e monitoramento; Fase 5C antecipada para antes da 7.8c (D5C.1) (§2.52) |
| 5C.1a | 2026-12-04 | Busca da terceira base pediátrica: PadChest e NIH pediátrico descartados por estarem no pré-treino da TorchXRayVision; candidata BRAX (Albert Einstein, São Paulo; rótulo Pneumonia por NLP; acesso credenciado); falta contar as crianças na planilha (D5C.2) (§2.53) |
| 5C.2a | 2026-12-04 | TorchXRayVision 1.5.7 instalada; peso densenet121-res224-all com SHA-256 registrado (resnet50-res512-all excluído por incluir o VinDr-CXR, D5C.3); adaptador no mesmo cache e laço de treino; protocolo deixando um hospital de fora (K→V e V→K; nota = média das AUCs; 1 EP; etapas rede → recorte → aumentação → Kermany + VinDr; D5C.4); fumaça só no treino: entrada igual à da biblioteca (r = 0,9987), AUC sem treino 0,751, ajuste fino em 2,2 GB; 590 testes (7 novos) (§2.54) |
| 5C.1a (alternativas) | 2026-12-04 | O discente não tem semanas para o BRAX; mapeamento de alternativas: nenhuma base aberta é pediátrica, de outro hospital, fora do pré-treino da TorchXRayVision e imediata; crianças do RSNA (1.276, já no disco) servem se o vencedor não for da TorchXRayVision; PERCH e OMS só por pedido; proposta D5C.5 aguardando o discente (§2.55) |
| 5C.2b | 2026-12-04 | Critérios congelados às 17:06:49; 6 ajustes finos da TorchXRayVision (F) com pausas; nota = média das AUCs no hospital de fora: Z 0,627, **L 0,816 (escolhido)**, R 0,722 (receita atual), F 0,812 (equivalente; L mais simples); no hospital de origem os treinados empatam (0,99 e 0,83), fora dele R perde 0,09; a saída 'Pneumonia' sem treino fica no acaso no VinDr (0,54) (§2.56; D5C.6) |
| 5C.2c | 2026-12-05 | D5C.5 decidida (combinação recomendada). Recorte do campo pulmonar: PSPNet da TorchXRayVision (SHA-256 registrado); regras congeladas antes de segmentar; controle aprovado (99,0% Kermany, 96,1% VinDr); o quadrado pré-registrado quase não recortava, e um adendo antes de qualquer AUC acrescentou a caixa justa (D5C.7); nota: L 0,816, Lc 0,803, **Lj 0,842 (escolhido, D5C.8)**, IC da diferença para L encostando no zero; 600 testes (8 novos) (§2.57) |
| 5C.2d | 2026-12-05 | Pedido do discente: seguir a opção de mais qualidade. Aumentação que imita outros aparelhos adaptada à sonda linear (4 cópias por imagem de treino, 3 sementes, CV agrupada por imagem); critérios congelados às 10:43:22 depois de conferir as cópias do treino do Kermany; nota: **Lj 0,842 (continua escolhido, D5C.9)**, La 0,820 (IC da diferença 0,006–0,036); La ganha no K→V (0,781 contra 0,759) e perde no V→K (0,860 contra 0,924); 605 testes (5 novos) (§2.58) |
| 5C.2e | 2026-12-05 | Lj aprovado no gate da 5C.2d. Leitura da regra congelada às 12:50:09; Lj com Kermany + VinDr (9.906 imagens, C 0,01); AUC por hospital 0,987 e 0,819, igual aos modelos de um hospital só; limiar de 90% de sensibilidade +1,55 no Kermany e −3,11 no VinDr; a regra escolhe −3,11 (esp. 0,35 no Kermany, 0,42 no VinDr); artefatos `lj_kermany_vindr` e `lj_kermany` com SHA-256; 610 testes (5 novos) (§2.59; D5C.10) |
| 5C.4 | 2026-12-05 | Gate da 5C.3 aprovado depois da pergunta sobre S3 e S4. S4 é de limiar (limiar do próprio Kermany: 0,90/0,92 na metade B) e vai para a 7.8c como limiar por hospital; S3 é de discriminação: no VinDr, nem o limiar ideal dá esp. 0,70 com sens. 0,85 (0,55 no modelo final, 0,67 na EfficientNet adaptada; *post hoc*); `coorte_54c` mantido, *model card* regerado (pesos e referências idênticos); defeito antigo da exportação corrigido; 5C.5 condicional ao BRAX; 621 testes (§2.62; D5C.13) |
| 5C.3 | 2026-12-05 | Gate da 5C.1c aprovado. Leitura única: margens sem rótulos congeladas às 16:31:40, rótulos às 16:32:05; 13/13 conferências. Leitura 1 `lj_kermany` AUC **0,768** (0,729–0,806), **H1 confirmada** (+0,070 sobre o `coorte_54c`, p = 0,001), reprovado (sens. 0,088 no limiar do Kermany); leitura 2 `lj_kermany_vindr` **0,823**, parcial, empata com a EfficientNet adaptada; metade B 0,980/0,984; RSNA 0,895/0,923 (descritivo); Grad-CAM 0,296/0,451; S1 ✅ S2 ✅ S3 ❌ S4 ❌ → **não substitui**; 620 testes (7 novos) (§2.61; D5C.12) |
| 5C.1c | 2026-12-05 | Pré-registro do teste final congelado às 13:40:10: AUC como métrica principal; leitura 1 (`lj_kermany` no teste do VinDr, H1 contra o `coorte_54c`), 2 (modelo final, adaptação local, sem duplicatas), 3 (metade B), 4 (RSNA, descritivo), 5 (BRAX, condicional); régua da 5.9d/5.9e; limiar do Kermany +1,866; substituição S1–S4; desfecho provável pela validação registrado; 613 testes (3 novos) (§2.60; D5C.11) |
| 7.7 | 2026-12-04 | Identidade visual "Segunda Leitura" (nome provisório): tokens em OKLCH numa fonte única com 4 temas e contraste medido; verde fora dos resultados clínicos; paleta clara corrigida após reprovar no daltonismo; fontes embutidas; guia renderizado (D7.20–D7.23) (§2.48) |
