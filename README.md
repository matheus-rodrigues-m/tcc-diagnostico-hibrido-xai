# tcc-diagnostico-hibrido-xai

Ferramenta híbrida de apoio ao diagnóstico médico (TCC Eng. Mecatrônica – UFSJ): detecção de pneumonia em raio-X com Transfer Learning (ResNet-50, DenseNet-121, EfficientNet-B0) e predição explicável de risco cardíaco (RF, SVM, XGBoost, LightGBM, CatBoost) com SHAP, LIME e Grad-CAM.

**Discente:** Matheus Rodrigues Silva Maia · **Orientador:** Prof. Matheus Wanderley Romão

> ⚠ Projeto acadêmico. Ferramenta de **apoio à decisão**, não substitui avaliação médica.

## Guia de uso e de teste manual (versão 1.0)

Este guia é para quem nunca usou a ferramenta. Ao final dele, você consegue instalar, abrir,
usar as quatro telas, entender cada resultado e testar a ferramenta com os casos prontos.

### 1. O que é a "Segunda Leitura"

Uma aplicação que roda **só no seu computador**, no navegador, com dois módulos independentes:

- **Raio-X:** recebe uma radiografia de tórax e a idade do paciente.
  - Em crianças, aponta padrão compatível com pneumonia.
  - Em adultos, aponta opacidade pulmonar.
  - Mostra onde a rede encontrou evidência (mapa) e os limites do resultado.
- **Risco cardíaco:** recebe 13 dados clínicos e estima a probabilidade de doença coronariana,
  com os fatores que mais pesaram.

É **apoio à decisão, não diagnóstico**. Funciona **sem internet**: nenhuma imagem ou dado sai da
máquina, e nada é gravado em disco.

### 2. O que você precisa

| item | detalhe |
|---|---|
| Sistema | Windows 10 ou 11 (foi testado no Windows 11 com o Microsoft Edge) |
| Navegador | Edge, Chrome ou Firefox atualizado |
| Placa de vídeo | opcional. Com uma GPU NVIDIA, a análise de raio-X é mais rápida; sem ela, tudo roda na CPU |
| Internet | só na instalação |
| Arquivos dos modelos | os pesos das redes **não estão no git** (tamanho e licença dos dados); veja o passo 3.3 |

### 3. Instalação (uma vez só)

**3.1 Instale o `uv`** (gerenciador do Python do projeto). No PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Feche e abra o terminal de novo depois de instalar.

**3.2 Crie o ambiente.** Na pasta do projeto (a que tem este `README.md`):

```powershell
uv sync                              # cria a pasta .venv com o Python 3.12 e as bibliotecas
uv run python scripts/check_env.py   # confere as bibliotecas e diz se achou a GPU
```

**3.3 Coloque os arquivos dos modelos.** Copie a pasta `models/` de uma máquina onde os modelos
foram treinados (a do autor), por cima da pasta `models/` do projeto. Confira se existem:

| módulo | arquivos que precisam estar lá |
|---|---|
| Raio-X pediátrico | `models/xray/pediatrico/efficientnet_b0_s42.pt`, `_s43.pt`, `_s44.pt` e `dominio.npz` |
| Raio-X adulto | `models/xray/adulto/efficientnet_b0_s42.pt`, `_s43.pt`, `_s44.pt` e `dominio.npz` |
| Portão "é radiografia?" | `models/xray/portao/portao.npz` |
| Risco cardíaco | `models/heart/heart_lr.joblib` e `heart_lr_reduced.joblib` |

Cada arquivo é conferido pelo SHA-256 gravado no manifesto do módulo. Se um deles faltar ou for
diferente do treinado, a parte correspondente aparece como **indisponível** e não roda:
- qualquer arquivo de raio-X (inclusive o portão) desliga a página Raio-X inteira;
- um arquivo cardíaco desliga a página Risco cardíaco.

A outra página continua funcionando.

A interface já vem pronta em `web/dist/`, então **não é preciso instalar o Node.js** para usar.

### 4. Abrir e fechar

- **Abrir:** dê **duplo clique em `iniciar.bat`**. Abre uma janela preta (o servidor) e, em
  seguida, o navegador em `http://127.0.0.1:8000`. Se o navegador não abrir, digite esse endereço.
- **Esperar os modelos:** no canto superior direito há um selo de estado.
  - **"Carregando modelos…"**: aguarde alguns segundos (até cerca de 1 minuto na primeira vez).
  - **"Modelos prontos (GPU)"** ou **"(CPU)"**: pronto para usar.
  - **"… indisponível"**: falta algum arquivo do passo 3.3. Clique no selo para ver qual.
- **Fechar:** feche a janela preta. Fechar só a aba do navegador deixa o servidor ligado.
- **Opções** (pelo terminal, na pasta do projeto):

  ```powershell
  .venv\Scripts\python.exe -m tcc_diag.web --cpu          # não usar a GPU
  .venv\Scripts\python.exe -m tcc_diag.web --porta 8080   # se a porta 8000 estiver ocupada
  ```

  O mesmo vale para o `iniciar.bat`, por exemplo: `iniciar.bat --cpu`.

### 5. As telas

A barra superior tem os quatro destinos, o botão de tema (claro ou escuro) e o menu de
acessibilidade. Atalhos de teclado: **Alt+1** Início, **Alt+2** Raio-X, **Alt+3** Risco
cardíaco, **Alt+4** Modelos e evidências, **Alt+0** menu de acessibilidade.

**Início.** Um cartão por módulo, com o botão para usar e o link "Ver com um exemplo", que abre
o módulo já preenchido com um caso público. Mostra também como usar, em 3 passos, e os limites,
que valem a pena ler antes do primeiro uso.

**Raio-X**, passo a passo:
1. **Arquivo:** arraste a radiografia para a área indicada ou clique em **Escolher arquivo**.
   - Aceita JPEG, PNG (inclusive de 16 bits) e DICOM, com até 50 MB e pelo menos 64 px em cada lado.
   - A ferramenta lê o arquivo na hora e mostra a miniatura.
   - Se não for uma radiografia de tórax, recusa já aqui, com o motivo. Isso vale para foto,
     paisagem, objeto e para um DICOM de tomografia ou de outra parte do corpo.
2. **Idade:** anos e, se quiser, meses. A idade escolhe o módulo: **pediátrico** abaixo de 18
   anos, **adulto** de 18 em diante. Num DICOM com idade no cabeçalho, aparece o botão
   **Usar esta idade**.
3. **Hospital:**
   - deixe **"Nenhum (limiar do treino)"** para usar o modelo como foi validado;
   - um hospital de demonstração aplica o limiar e a probabilidade medidos na validação local
     daquele hospital (veja a seção 6).
4. Clique em **Analisar radiografia**. Para o próximo exame, **Limpar campos** (logo abaixo) tira o
   arquivo, a idade e o resultado; o hospital escolhido fica, porque é da instalação.

Sem arquivo próprio, abra **"Experimentar com um exemplo público (Kermany)"**, no fim da coluna
da esquerda.

**Risco cardíaco**, passo a passo:
1. Preencha a ficha, organizada em 4 grupos. Cada campo tem a unidade ao lado, a faixa vista no
   treino e um botão **?** que explica o que é. Números aceitam vírgula (por exemplo, `2,3`).
2. **Vasos na fluoroscopia** e **cintilografia** podem ficar como **"Não informado"**. Nesse caso,
   a ferramenta usa um modelo reduzido, um pouco menos preciso, e avisa.
3. Clique em **Calcular risco**. Um campo obrigatório vazio ou um valor impossível é apontado no
   próprio campo, e o foco vai para o primeiro problema.
4. **Limpar ficha** esvazia todos os campos, inclusive as listas, que voltam a "Escolha…".

Nas listas, digite as primeiras letras da opção: com a lista fechada, a opção é escolhida na hora;
aberta (Enter ou espaço), as letras levam até a opção e o Enter confirma.

**Modelos e evidências.** Um resumo dos 4 modelos (o que fazem, onde foram validados, os
limites) e as fichas completas (*model cards*) em abas. Mostra também as figuras que sustentam
as explicações: SHAP × LIME no cardíaco e mapas Grad-CAM no raio-X.

### 6. Como ler os resultados

**Raio-X.** O resultado é um destes três:

| resultado | significado |
|---|---|
| **Padrão compatível com pneumonia** (adulto: **opacidade compatível com pneumonia ou outra anormalidade**) | a probabilidade passou do limiar |
| **Sem padrão de pneumonia detectado** (adulto: **sem opacidade detectada**) | ficou abaixo do limiar. **Não exclui a doença** |
| **Inconclusivo: radiografia diferente das usadas no treino** | a imagem é diferente demais das do treino (outro aparelho ou hospital, enquadramento incomum). A ferramenta prefere não opinar; a leitura da rede fica escondida em "Ver a leitura da rede (não validada)" |

Ao redor do resultado:
- **Probabilidade e escala:** a probabilidade, calibrada na população de validação, e a marca do
  limiar de decisão na escala.
- **Concordância:** o módulo tem 3 redes, treinadas com sementes diferentes. "1 das 3 redes
  discorda" é sinal de caso incerto: na validação, o erro foi de 47% nesses casos, contra 9%
  quando concordam. Com um hospital escolhido, a frase diz "no limiar do módulo", porque é lá que
  esse número foi medido.
- **Mapa de evidência:** mostra onde a rede encontrou evidência, com opacidade ajustável e o botão
  "Ver só a radiografia". Mostra *onde* a rede olhou, **não confirma** o diagnóstico.
- **Alertas:**
  - **vermelhos** são limites de validade, por exemplo "Validado só em um hospital", que aparece
    em todo resultado pediátrico de propósito;
  - **âmbar** pedem atenção: redes discordam, idade fora da faixa validada, enquadramento incomum.
- **Notas e "Detalhes técnicos":** informações de apoio (calibração, margens de cada rede,
  distância do treino).
- **Imprimir resumo** (ou Ctrl+P): versão da tela própria para papel; no diálogo do navegador
  também dá para salvar em PDF.

**Hospital.**
- **"Nenhum"**: o limiar e a probabilidade são os do treino.
- **Hospital de demonstração Kermany**: a validação local aprovou o módulo ali, com meta de
  sensibilidade 0,95. A ferramenta usa o limiar de 69% e a probabilidade recalibrada daquele
  hospital.
- **Hospital de demonstração VinDr**: a validação local **reprovou** o módulo, por isso o modelo
  **nem roda**. Aparece só o motivo.

Para um hospital real, a validação é feita antes do uso: `python scripts/validate_local.py
--hospital ID --amostra lista.csv` (ver o *model card* do módulo).

**Risco cardíaco.**
- **Probabilidade e faixa:**
  - **baixo risco** (abaixo de cerca de 18%);
  - **indeterminado**: a decisão volta ao julgamento clínico;
  - **alto risco** (acima de cerca de 54%).

  Os limites exatos aparecem na escala e mudam um pouco no modelo reduzido.
- **Os 3 fatores que mais pesaram** neste paciente, com a direção em texto ("aumenta o risco",
  "diminui o risco"). As 13 contribuições completas ficam em "Ver as 13 contribuições".
  Descrevem o modelo, **não são causas**.
- **Alertas:** valor fora da faixa do treino (extrapolação), modelo reduzido, "baixo risco não
  exclui doença leve".

### 7. Roteiro de teste manual (cerca de 40 minutos)

A pasta [`casos_teste/`](casos_teste/) tem os arquivos e o gabarito
[`RESULTADOS_ESPERADOS.md`](casos_teste/RESULTADOS_ESPERADOS.md). O gabarito traz o resultado, a
probabilidade, os alertas e as notas esperados de cada caso. Cada radiografia tem dois testes, e
cada um diz a opção do campo **Hospital**: o Teste 1 com "Nenhum (limiar do treino)" e o
Teste 2 com "Hospital de demonstração Kermany (Guangzhou, China)", em que o limiar e a
probabilidade mudam. O gabarito foi gerado na CPU; na GPU, a probabilidade pode variar ±1 ponto
percentual, e os textos são idênticos.

Para cada caso: envie o arquivo (ou preencha a ficha), use a idade indicada, compare a tela com o
gabarito e marque ok ou divergente.

**Raio-X** (arquivos em `casos_teste/raio_x/`; faça o Teste 1 e o Teste 2 de cada caso):

| bloco | casos | o que conferir |
|---|---|---|
| Acertos | R01, R02, R03 | resultado e probabilidade; R01 sem mapa ("Nenhuma evidência localizada"), R02 e R03 com o mapa sobre a lesão |
| Erros do modelo, de propósito | R04, R06, R07 | R04 sai **inconclusivo**; R06 e R07 mostram que as redes discordam |
| Enquadramento incomum | R05, R08 | a nota diz se o enquadramento empurra para o resultado obtido ou para o oposto |
| Idade | R09 (0 anos e 6 meses), R10 (12 anos) e R11 (45 anos), cópias da imagem do R01 | aviso de idade fora da faixa; com 45 anos, troca para o módulo adulto |
| Adultos (só existem na máquina do autor) | R12 a R16 | R14 positivo "ou outra anormalidade"; R16 avisa que a idade digitada difere da do DICOM |
| Arquivos com problema | R18 a R21 | R18 (PNG de 16 bits) é lido; R19 a R21 dão mensagem clara, sem travar |
| Não é radiografia de tórax | R17, R22 a R25 | "Não é possível analisar…" já ao escolher o arquivo |

**Hospital** (campo Hospital):
- "Hospital de demonstração Kermany" com o R02 (4 anos): limiar de 69% e nota da validação local;
- o mesmo hospital com o R06 (3 anos): continua negativo, com "1 das 3 redes discorda no limiar
  do módulo" e o alerta de desacordo;
- "Hospital de demonstração VinDr" com o R02: cartão de módulo reprovado, sem probabilidade.

**Risco cardíaco** (fichas em `casos_teste/cardiaco/`, com os nomes dos campos como na tela):

| ficha | o que conferir |
|---|---|
| C01 a C04 | probabilidade, faixa e os 3 fatores do gabarito |
| C05, C06 | "Não informado" em vasos e/ou cintilografia → modelo reduzido, com aviso |
| C07 | alertas de valor fora da faixa do treino (85 anos, colesterol 600) |
| C08 | ficha em branco → "Informe o valor." em cada campo obrigatório, foco no primeiro |

**Resto da ferramenta:**
- Início → "Ver com um exemplo" nos dois cartões;
- Modelos e evidências: abra as abas das fichas;
- menu de acessibilidade: tamanho do texto até 200%, alto contraste, reduzir movimento;
- tema claro e escuro;
- navegue só com **Tab** e **Enter**;
- **Imprimir resumo**;
- janela estreita, como num celular;
- **desligue a internet** e use normalmente.

**Testes livres.** São os que mais revelam problemas, porque os testes automáticos não cobrem:
- fotos suas (paisagem, objeto, animal, documento, print de tela): devem ser recusadas;
- radiografia de **outra parte do corpo** (mão, joelho, coluna) em JPEG ou PNG, e **foto de uma
  radiografia na tela**: o portão nunca foi testado com isso (ameaça T51 em `NOTAS_ARTIGO.md`);
  anote o que acontecer;
- radiografias de tórax de outras fontes: devem ser aceitas, e quase sempre saem inconclusivas
  (outro hospital).

**Como relatar:** para cada divergência, anote **arquivo ou ficha → o que esperava → o que
apareceu**, com um print da tela.

### 8. Problemas comuns

| sintoma | o que fazer |
|---|---|
| "Ambiente Python não encontrado em .venv" | rode `uv sync` na pasta do projeto (passo 3.2) |
| Selo "… indisponível" | clique no selo: ele diz qual arquivo do passo 3.3 falta ou foi alterado |
| O navegador não abriu | acesse `http://127.0.0.1:8000` |
| Erro de porta em uso | outra cópia já está aberta (feche a janela preta antiga) ou use `--porta 8080` |
| Análise lenta | sem GPU, cada radiografia leva alguns segundos; é normal |
| Mudei um perfil de hospital e nada mudou | os perfis são lidos ao abrir: feche a janela preta e abra o `iniciar.bat` de novo |

## Andamento
Ver [`PLANO_DESENVOLVIMENTO.md`](PLANO_DESENVOLVIMENTO.md).

## Ambiente (resumo)
```bash
uv sync                              # cria .venv com Python 3.12 e dependências travadas (uv.lock)
uv run python scripts/check_env.py   # verifica bibliotecas e GPU
uv run pytest                        # testes
```
- **Reprodutibilidade** (conferir, refazer as tabelas e figuras, refazer tudo a partir dos dados):
  [`REPRODUTIBILIDADE.md`](REPRODUTIBILIDADE.md). Conferência em um comando:
  `uv run python scripts/verificar_reprodutibilidade.py`.
- **Limitações e ameaças à validade:** [`LIMITACOES_E_AMEACAS.md`](LIMITACOES_E_AMEACAS.md).
- **Para escrever o texto:** [`NOTAS_ARTIGO.md`](NOTAS_ARTIGO.md) (métodos e resultados por etapa,
  ameaças, diário), [`PERGUNTAS_E_RESPOSTAS.md`](PERGUNTAS_E_RESPOSTAS.md) (dúvidas do discente e
  respostas, com a fonte de cada número) e [`GLOSSARIO.md`](GLOSSARIO.md).
