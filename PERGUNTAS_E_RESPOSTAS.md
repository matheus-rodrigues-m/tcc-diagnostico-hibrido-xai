# Perguntas e respostas sobre as escolhas do projeto

Este arquivo registra dúvidas do discente sobre os fundamentos de *machine learning* e as respostas
dadas com base no que foi feito no projeto. Cada resposta indica a etapa, o notebook ou o arquivo
com a evidência.

---

## Sessão 1 — 2026-11-28 (após a etapa 2.5; módulo tabular)

Análise complementar feita para responder às perguntas 7 e 10: **etapa 2.5c**, notebook
`notebooks/04e_tab_vies_variancia.ipynb`. Os números detalhados estão em
`NOTAS_ARTIGO.md` §2.14.

### Separação de dados e tipo de aprendizagem

**1. Estamos deixando uma parte do dataset separada para testes, de forma que o modelo não tenha
acesso a ela durante o treinamento?**

Sim, em toda avaliação.
- **Como:** na validação cruzada aninhada, cada uma das 30 partições de teste (~31 pacientes) fica
  fora de tudo: treino, escolha de hiperparâmetros, imputação, padronização, recalibração e limiares.
- **Prova:**
  - a sentinela de rótulos embaralhados dá AUC ≈ 0,5 (etapas 1.2, 2.1, 2.2);
  - um teste unitário confirma que o laço interno nunca toca o teste
    (`tests/test_nested_cv.py::test_inner_loop_never_sees_outer_test`).
- **Imagens:** haverá um teste fixo, o oficial do Kermany (624 imagens, intocado), mais o RSNA como
  teste externo.

**2. Que tipo de aprendizagem estamos usando? Supervisionada, não supervisionada, por reforço?**

Supervisionada, definida desde o plano.
- **Tabular:** classificação binária com rótulos reais (doença confirmada por angiografia).
- **Imagens:** também supervisionada, com *transfer learning* (redes pré-treinadas e depois
  ajustadas com rótulos).
- **Não supervisionada ou por reforço:** não se aplicam, porque temos o rótulo verdadeiro e não há
  um agente tomando decisões sequenciais.

**3. Estamos usando técnicas de pré-processamento como *feature engineering*, *feature scaling*,
redução de dimensionalidade, *data cleaning*, *data augmentation*?**

Só as que fazem sentido para estes dados:

| Técnica | Uso |
|---|---|
| Limpeza de dados | `?` vira ausente; conferência contra a Tabela I de Detrano; checagem de duplicatas e plausibilidade clínica; outliers mantidos com justificativa (etapa 1.1); `chol = 0` tratado como ausente nos outros centros (etapa 2.5) |
| Imputação | Mediana ou moda, calculada só no treino de cada partição (etapa 1.2) |
| Engenharia de variáveis | Alvo binarizado (`num > 0`), one-hot nas categóricas, `ca` ordinal. Não foram criadas variáveis novas: seria seleção com risco de vazamento, e o teto de desempenho é a informação dos dados (2.5c) |
| Escala | Padronização ou Yeo-Johnson só para LR e SVM; árvores não precisam (etapa 1.2) |
| Redução de dimensionalidade | **Não usada.** São só 13 variáveis, a maior correlação entre elas é 0,59, e PCA destruiria a interpretabilidade |
| Aumento de dados | **Não no tabular:** classes já equilibradas (54/46), e SMOTE antes do split é um vazamento da literatura (etapa 2.6). **Sim nas imagens** (Fase 4), sempre depois do split |

**4. As *features*, os *targets* e os *labels* estão bem definidos?**

Sim.
- **Features:** 13 variáveis clínicas, com tipos definidos na etapa 1.2.
- **Alvo:** doença coronariana angiográfica, isto é, estenose acima de 50% em pelo menos um vaso
  (`num > 0`).
- **Rótulos:** os valores desse alvo, 139 positivos e 164 negativos.
- **Imagens:** rótulos NORMAL/PNEUMONIA (Kermany) e *Target* + caixas de opacidade (RSNA).

### Modelo e parâmetros

**5. A regressão logística é mesmo a melhor escolha? A regressão linear é simples, enviesada e com
variância alta demais; a logística é muito melhor? E está desempenhando melhor que as outras opções?**

Antes, uma correção de conceito.
- Regressão logística não é regressão linear. A linear não serve para classificar, porque não
  produz probabilidades. A logística é o modelo padrão para desfechos binários.
- Modelos simples costumam ter **viés alto e variância baixa**, e não variância alta.

Quanto ao desempenho (etapas 2.2–2.3 e 2.5c):
- **Discriminação:** a LR teve a maior AUC média (0,913), mas a diferença para os outros cinco
  modelos não é estatisticamente significativa. A probabilidade de algum deles superá-la por mais de
  0,01 de AUC é de no máximo 6%.
- **Onde ela ganha de fato:** menor sobreajuste (0,018), probabilidades melhores e maior MCC (0,695).
- **Estabilidade:** a variância da LR é só 0,8% do erro, metade da dos modelos de *boosting* (2.5c).
- **Conclusão:** "melhor" aqui quer dizer equivalente na discriminação e superior em simplicidade,
  estabilidade e calibração. Abgrall et al. (2024, p. 6) observam o mesmo em dados clínicos
  estruturados.

**6. Quantos parâmetros estamos usando? É uma quantidade que faz sentido?**

- **Coeficientes:** 23 (22 + intercepto), mais 3 da recalibração e 2 limiares.
- **Hiperparâmetros:** 3 (força da regularização, tipo de penalidade, transformação Yeo-Johnson).
- **Sobre a quantidade:** há 139 casos para 22 coeficientes, cerca de 6,3 por coeficiente, abaixo
  da regra clássica de 10 (Peduzzi et al. 1996). É por isso que usamos penalização L2.
- **Alternativas testadas:**
  - a penalização L1, que zera coeficientes, perdeu para a L2 em 29 de 30 partições;
  - remover variáveis olhando o alvo introduziria viés de seleção;
  - o modelo reduzido da etapa 2.5b é a alternativa legítima com menos variáveis.

**7. Foi usado o compromisso viés-variância (*bias-variance tradeoff*) para escolher a melhor
estratégia? Se não, faça essa validação antes de seguir.**

Sim, e está demonstrado explicitamente na etapa 2.5c (`04e_tab_vies_variancia.ipynb`).
- **Curvas de validação:** para LR, SVM e os três boostings, o hiperparâmetro escolhido está no vale
  da curva de erro de validação, a no máximo 0,0035 de Brier do mínimo.
- **LR ao longo da regularização:** com regularização forte, o viés domina; com regularização fraca,
  a variância triplica. O valor escolhido está no mínimo.
- **Exceção, a RF:** aumentar o tamanho mínimo das folhas **sobe** a AUC (0,909 → 0,919), mas
  **piora** o Brier (0,127 → 0,162). O ponto ótimo depende da métrica. Isso explica as
  probabilidades ruins da RF, já corrigidas pela recalibração na etapa 2.4.
- **O que domina o erro:** em todos os modelos, é viés mais ruído irredutível. O limite é a
  informação das 13 variáveis, e nem modelos mais complexos nem mais pacientes resolveriam.

**8. Foi possível determinar o que é ruído e o que é relevante nos dados?**

Sim, por vários caminhos:
- a análise univariada da etapa 1.1 (`chol`, `trestbps` e `fbs` são fracos);
- o bootstrap dos coeficientes da etapa 2.5 (idade, colesterol, pressão e glicemia são instáveis);
- a sentinela com ruído puro (etapa 1.2).

As variáveis não foram removidas, porque isso causa viés de seleção; a regularização encolhe as
ruidosas. O SHAP e o LIME da Fase 3 vão aprofundar essa análise.

**9. Como garantimos que não há *underfitting* nem *overfitting*?**

| Indicador | O que mostra | Resultado |
|---|---|---|
| Diferença treino − teste | Sobreajuste | 0,018 (etapa 2.2) |
| Inclinação de calibração | < 1 = sobreajuste; > 1 = subajuste | 0,94 (etapa 2.4) |
| Curvas de aprendizado | Se mais dados ajudariam | Platô alto, em 0,91 (etapa 2.4) |
| Curvas de validação | Posição no compromisso viés-variância | No vale (etapa 2.5c) |
| Modelos flexíveis | Se a LR está sendo simples demais | Eles não a superam, então a LR não está subajustada (etapa 2.3) |

**10. Estamos dividindo o dataset só em treino e teste, ou em treino, validação e teste? Se não,
estude a possibilidade e os ganhos para o nosso caso.**

Já fazemos treino, validação e teste, numa forma mais robusta.
- **Como:** a CV aninhada é treino (4/5 do treino externo), validação (1/5 do treino externo, para
  hiperparâmetros, recalibração e limiares) e teste (a partição externa), repetidos 30 vezes.
- **Holdout fixo testado na etapa 2.5c:** separando 20% (61 pacientes) em 200 sorteios diferentes,
  a AUC relatada iria de **0,81 a 0,99** e a acurácia de 0,74 a 0,97, conforme o sorteio.
- **Na literatura:** Kuhn & Johnson (p. 67) dizem que, com amostras pequenas, um teste fixo deve ser
  evitado (Hawkins et al. 2003). Isso também explica a dispersão dos números de outros trabalhos
  (Ahmadian: 93,3% num holdout de 60 contra 86,2% em CV).
- **Decisão:** no tabular, manter a CV aninhada. Nas imagens, com 5.856 radiografias, o teste fixo é
  o adequado e será usado.

**11. Estamos ponderando o uso de outras técnicas, como regularização?**

Sim, em todos os modelos:
- **LR:** L1 ou L2, com a força escolhida pela busca;
- **SVM:** o parâmetro C;
- **RF:** tamanho mínimo das folhas e número de variáveis por divisão;
- **Boosting:** termo de penalização, profundidade, subamostragem e *learning rate* pequeno;
- **Redes neurais (Fase 5):** *weight decay*, *dropout* e parada antecipada.

**12. Os parâmetros e hiperparâmetros são determinados com técnicas já validadas?**

Sim (etapas 2.1–2.2):
- otimização bayesiana (Optuna/TPE) dentro da validação interna;
- faixas de busca tiradas de Kuhn & Johnson;
- verificação de que o ótimo não encosta no limite da faixa (as faixas da RF e da CatBoost foram
  ampliadas);
- curvas de convergência da busca;
- regra de 1 erro-padrão.

**13. Estamos usando redes neurais? Por quê?**

- **Tabular, não:** com 303 pacientes e dados estruturados, redes neurais costumam perder para
  modelos lineares e de árvores. E nem as árvores superam a LR.
- **Imagens, sim:** redes convolucionais (ResNet-50, DenseNet-121, EfficientNet-B0) na Fase 5,
  porque imagens exigem que o próprio modelo aprenda as características.

### Otimização e avaliação

**14. O pré-processamento é robusto o bastante para termos algo confiável?**

Sim. Tudo roda dentro de cada partição, com 19 testes contra vazamento
(`tests/test_tabular_preprocessing.py`), sentinelas de rótulos embaralhados e controle positivo
(etapa 1.2).

**15. Estamos usando técnicas de ajuste como o *gradient descent*?**

- **LR:** usa descida por coordenadas (`liblinear`). O problema é convexo e tem um único ótimo, então
  não há taxa de aprendizado a ajustar.
- **Boosting:** é descida de gradiente no espaço de funções.
- **Redes neurais (Fase 5):** AdamW, uma variante da descida de gradiente estocástica.

**16. Estamos validando o *learning rate* para garantir que os ajustes acontecem devidamente?**

- **LR:** convergiu em 5 a 6 iterações em todos os ajustes, sem avisos (etapa 2.5c).
- **Boosting:** o *learning rate* foi escolhido pela busca, entre 0,010 e 0,021. Ele tem correlação
  negativa com o número de árvores (ρ de −0,27 a −0,52), o compromisso que a teoria prevê
  (Kuhn & Johnson, p. 206).
- **Redes neurais (Fase 5):** teste de sobreajuste de 1 lote, curvas de perda e *warmup* + cosseno.

**17. Temos um bom processo de avaliação mapeado?**

- **Métricas:**
  - AUC como métrica principal, MCC, Brier e calibração geral e por sexo;
  - sensibilidade, especificidade, valor preditivo positivo e negativo, todos com intervalo de
    confiança corrigido.
- **Comparação entre modelos:** os testes estatísticos da etapa 2.3.
- **Robustez:** sentinelas, análise por subgrupo, teste de estresse e o *model card* (etapa 2.5).
- **Imagens:** teste intocado, bootstrap, DeLong, McNemar, validação externa no RSNA e validação do
  Grad-CAM.

---

## Sessão 2 — 2026-12-10 (depois dos testes manuais da versão 1.0; antes e durante a etapa 8.1)

Respostas dadas no dia, com a fonte de cada número. Os termos estão no `GLOSSARIO.md`.

### Os dois módulos de raio-X

**18. Por que há um módulo pediátrico e um adulto? O que é opacidade pulmonar?**

- **Dados diferentes:** só existem bases separadas.
  - O Kermany tem crianças de 1 a 5 anos, rotuladas como "pneumonia".
  - O RSNA tem adultos, rotulados como "opacidade pulmonar".
- **Anatomia diferente:** o tórax da criança não é o do adulto.
- **Cada modelo falha fora da sua população:**
  - o módulo adulto aplicado a crianças acertou só 29% das sadias (especificidade 0,290);
  - o pediátrico aplicado a adultos passou a separar as imagens pela incidência (AP ou PA), e não
    pela doença.
- **Opacidade pulmonar** é uma área do pulmão mais branca que o normal. Pneumonia causa opacidade,
  mas edema, tumor e atelectasia também causam. Por isso o positivo do adulto diz "pneumonia ou
  outra anormalidade".

**19. Como as 3 EfficientNet-B0 "votam"? Por que essa rede?**

- **Não é voto por maioria.** É a mesma rede treinada 3 vezes, com sementes diferentes:
  - a ferramenta tira a média das 3 margens e converte essa média em probabilidade
    (`src/tcc_diag/vision/artifact.py`);
  - a concordância das 3 aparece à parte, como sinal de incerteza.
- **Por que a EfficientNet-B0 (etapa 5.3, `reports/tables/10_escolha_arquitetura.csv`):**

  | rede | AUC de validação |
  |---|---|
  | EfficientNet-B0 | 0,9991 |
  | DenseNet-121 | 0,9991 (empate estatístico) |
  | ResNet-50 | 0,9984 (abaixo do limiar de 1 EP) |

- **Desempate:** pela regra de simplicidade, venceu a de menos parâmetros (EfficientNet 4,0 M;
  DenseNet 7,0 M). Também é a mais leve para a GPU de 4 GB.

**20. O que é o detector de domínio? É ver se a radiografia tem a formatação do hospital do treino?**

- É mais do que formatação. O detector olha o que a própria rede "vê" nas camadas intermediárias
  (blocos 3 e 4).
- Mede a distância de Mahalanobis entre essas características e as das imagens de treino.
- Se a distância passa do percentil 95 da validação, a imagem sai como **fora do domínio**, e o
  resultado, como inconclusivo.
- Assim ele capta aparelho, contraste, processamento, posicionamento e população, inclusive o que o
  olho não vê. No VinDr, 93% das imagens saíram como fora do domínio (etapas 7.8b, D7.32).

**21. O que é probabilidade calibrada?**

- É uma probabilidade que vale como frequência: quando o modelo diz 30%, cerca de 30% desses casos
  são positivos.
- As redes tendem a ser confiantes demais. A correção (*temperature scaling*) foi ajustada na
  validação.
- Vale só na população onde foi medida. Em outro hospital pode não valer, e a tela avisa.

### Métricas

**22. O que significam AUC, sensibilidade e especificidade? Um exemplo curto.**

Imagine 100 crianças: 40 com pneumonia e 60 sadias.

- **Sensibilidade: dos doentes, quantos o modelo pega?** Acusou pneumonia em 36 das 40:
  36 ÷ 40 = 0,90. Sensibilidade baixa é doente mandado para casa. No VinDr foi 0,088: de cada 100
  pneumonias, o modelo pegou 9.
- **Especificidade: dos sadios, quantos ele libera corretamente?** Disse "sem pneumonia" para 51
  das 60: 51 ÷ 60 = 0,85. Especificidade baixa é alarme falso, com exames e antibióticos
  desnecessários.
- **A troca entre as duas:** o limiar decide a partir de que nota a resposta é "pneumonia". Com o
  limiar baixo, o modelo pega todos os doentes e dá muitos alarmes falsos; com o alto, o contrário.
  No caso R06 com o hospital Kermany, o limiar local subiu: a especificidade foi de 0,855 para 0,97
  e a sensibilidade caiu de 0,985 para 0,90. Esse era o perfil com meta 0,90; depois da 7.13, com
  meta 0,95, a sensibilidade é 0,95 e a especificidade continua 0,97 (NOTAS §2.69).
- **AUC: o modelo sabe separar doentes de sadios, qualquer que seja o limiar?** Sorteie uma criança
  doente e uma sadia: a AUC é a chance de a doente receber a nota maior.
  - Com 0,99, o modelo ordena quase perfeitamente, e basta escolher bem o limiar.
  - Com 0,50, é cara ou coroa.
  - No VinDr foi cerca de 0,70: nenhum limiar dá, ao mesmo tempo, boa sensibilidade e boa
    especificidade.

### Módulo cardíaco

**23. Há dados que comprovem a escolha da regressão logística? Estão registrados?**

Sim, versionados: `reports/tables/03b_cv_aninhada_modelos.csv` (tabela principal),
`04_teste_t_corrigido_pares.csv` e `04_bayes_rope_vs_lr.csv` (comparações), `reports/metrics/tab_*`
(por partição) e os notebooks 03b e 04. Validação cruzada aninhada, 10 partições × 3 repetições:

| modelo | AUC média |
|---|---|
| Regressão logística | 0,913 |
| Random forest | 0,910 |
| CatBoost | 0,908 |
| SVM | 0,906 |
| XGBoost | 0,906 |
| LightGBM | 0,903 |
| Dummy (referência) | 0,500 |

- **Ressalva:** a logística não "ganhou de lavada". Os modelos são estatisticamente equivalentes
  (diferenças de AUC abaixo de 0,01, com IC que cruza zero).
- Ela foi escolhida por ter a maior média e ser a mais simples e interpretável. Na análise
  bayesiana, a chance de outro modelo superá-la por mais de 0,01 de AUC é de no máximo 6%.

**24. A validação só no Cleveland e a queda da AUC em outras bases estão registradas?**

Sim: `reports/tables/04c_estresse_ausentes_centros.csv`, `models/heart/model_card.md` e o notebook 04c.

| base | AUC |
|---|---|
| Cleveland | 0,913 |
| Hungria | 0,893 |
| VA Long Beach | 0,705 |
| Suíça | 0,729 |

- **Ressalva:** nessas bases quase sempre faltam os exames mais importantes. A fluoroscopia falta
  em 96–99% dos pacientes, e a cintilografia em 42–90%. A prevalência também muda muito (Suíça 93%).
  Parte da queda vem disso, não só da mudança de hospital.

### Metas

**25. "11 das 13 metas foram atingidas": o que faltou e que atalho foi esse?**

Faltou a rede errar menos as crianças **sem** pneumonia do teste oficial do Kermany (624 imagens:
390 pneumonias, 234 normais). As pneumonias ela acertou quase todas.

- **Sensibilidade 0,992:** 387 de 390, acima da meta de 0,95.
- **Especificidade 0,714:** 167 de 234 normais; chamou 67 crianças saudáveis de pneumonia. A meta,
  0,80, pedia 188 acertos: faltaram cerca de 21.
- **Acurácia 0,888:** 554 de 624. A meta, 0,90, pedia 562: faltaram 8, pelos mesmos falsos
  positivos.

**O atalho de enquadramento (T29).** A rede recebe as radiografias esticadas para um quadrado.
- Ao esticar, a proporção original fica gravada na forma do tórax: uma imagem larga vira um tórax
  "achatado".
- No treino do Kermany, as pneumonias eram em geral mais largas que as normais. A rede aprendeu
  "tórax achatado = pneumonia".
- No teste oficial, as normais vieram mais largas que as normais do treino, e a rede chamou muitas
  delas de pneumonia.
- **A prova é por intervenção:**
  - recortar as normais da validação até a proporção das pneumonias derrubou a especificidade de
    0,99 para 0,55;
  - no próprio teste, a especificidade cai de 0,92 nas normais mais estreitas para 0,42 nas mais
    largas.
- A validação interna não mostrava nada disso (especificidade 0,99): treino e validação tinham o
  mesmo enquadramento. Havia um segundo atalho parecido, o das bordas laterais lisas (T30).

**Como as metas foram atingidas.**
- Duas remediações com aumentação (5.4b e 5.4c) reduziram a dependência pela metade, mas não
  passaram no critério pré-registrado.
- O que funcionou foi a adaptação local (5.9b): a metade A do teste oficial entrou no treino. Na
  metade B, nunca vista, a especificidade foi 0,855 e a acurácia 0,936. É o módulo pediátrico da
  ferramenta.
- **Ressalva:** isso é adaptação ao mesmo hospital, não generalização. No VinDr o módulo continua
  reprovado; por isso existe o detector de domínio.
