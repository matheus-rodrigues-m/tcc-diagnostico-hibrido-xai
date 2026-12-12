<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/identidade_visual/marca/simbolo-sobre-escuro.svg">
  <img src="docs/identidade_visual/marca/simbolo-sobre-claro.svg" alt="Símbolo da Segunda Leitura: dois círculos sobrepostos" width="88">
</picture>

# Segunda Leitura

**Ferramenta híbrida de apoio ao diagnóstico: pneumonia em radiografias de tórax e risco de
doença coronariana, com explicações e limites à vista.**

Trabalho de Conclusão de Curso · Engenharia Mecatrônica · UFSJ

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11%20·%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/interface-React%2019-61DAFB?logo=react&logoColor=black)
![Testes](https://img.shields.io/badge/testes-686%20Python%20·%20201%20interface-2ea44f)
![WCAG 2.2 AA](https://img.shields.io/badge/acessibilidade-WCAG%202.2%20AA-5b4bdb)
![Versão 1.0](https://img.shields.io/badge/versão-1.0-555)

**Discente:** Matheus Rodrigues Silva Maia · **Orientador:** Prof. Matheus Wanderley Romão

</div>

> [!WARNING]
> Projeto acadêmico, sem registro na ANVISA. A ferramenta é **apoio à decisão, não
> diagnóstico**: a decisão clínica é sempre do profissional que interpreta o exame.

<p align="center">
  <img src="reports/figures/15_f05_interface_raio_x.png" alt="Tela de resultado do raio-X: padrão compatível com pneumonia, probabilidade acima de 99%, as 3 redes concordam, alerta 'Validado só em um hospital' e mapa de evidência sobre a radiografia" width="820">
  <br><sub>Resultado de uma radiografia pediátrica pública (Kermany, CC BY 4.0): probabilidade calibrada, concordância das 3 redes, o limite de validade em destaque e o mapa de evidência (Grad-CAM).</sub>
</p>

## Sumário

- [O que é](#o-que-é)
- [Como funciona](#como-funciona)
- [Resultados principais](#resultados-principais)
- [O que o projeto faz diferente](#o-que-o-projeto-faz-diferente)
- [Começar rápido](#começar-rápido)
- [Guia de uso e de teste manual](#guia-de-uso-e-de-teste-manual-versão-10)
- [Como o trabalho foi feito](#como-o-trabalho-foi-feito)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Reprodutibilidade](#reprodutibilidade)
- [Limitações](#limitações)
- [Documentação](#documentação)
- [Dados, licenças e referências](#dados-licenças-e-referências)

## O que é

A **Segunda Leitura** é uma aplicação que roda só no computador do usuário, no navegador e sem
internet. Ela junta dois módulos independentes:

| | Raio-X de tórax | Risco cardíaco |
|---|---|---|
| **Entrada** | radiografia (JPEG, PNG ou DICOM) e idade | 13 dados clínicos do paciente |
| **Saída** | padrão compatível com pneumonia (criança) ou opacidade pulmonar (adulto), ou **inconclusivo** | probabilidade de doença coronariana em 3 faixas |
| **Modelo** | EfficientNet-B0, 3 redes treinadas com sementes diferentes, por faixa de idade | regressão logística calibrada (e um modelo reduzido se faltarem exames) |
| **Explicação** | mapa de evidência (Grad-CAM) e concordância entre as redes | os fatores que mais pesaram (SHAP) |
| **Proteções** | portão "é radiografia de tórax?", detector de imagem fora do treino, validação local por hospital | alertas de valor fora da faixa do treino e de modelo reduzido |
| **Dados de treino** | Kermany (crianças, China) e RSNA/NIH (adultos, EUA) | Cleveland (UCI, EUA) |

Nenhuma imagem ou dado sai da máquina, e nada é gravado em disco.

## Como funciona

### Raio-X: do arquivo ao resultado

```mermaid
flowchart TD
    A["Radiografia + idade"] --> B{"É radiografia<br/>de tórax?"}
    B -- "não (portão)" --> R1["Recusa com o motivo<br/>(foto, outro exame, DICOM de TC)"]
    B -- sim --> C{"Idade"}
    C -- "menos de 18 anos" --> P["Módulo pediátrico<br/>(pneumonia)"]
    C -- "18 anos ou mais" --> D["Módulo adulto<br/>(opacidade pulmonar)"]
    P --> E["3 EfficientNet-B0<br/>média das margens"]
    D --> E
    E --> F{"Parece com<br/>o treino?"}
    F -- "não (detector de domínio)" --> R2["Inconclusivo<br/>(a ferramenta prefere não opinar)"]
    F -- sim --> G["Probabilidade calibrada<br/>e limiar do módulo ou do hospital"]
    G --> H["Resultado + concordância das redes<br/>+ mapa Grad-CAM + alertas de validade"]
```

### Risco cardíaco: da ficha ao resultado

```mermaid
flowchart LR
    A["Ficha com 13 campos<br/>validados um a um"] --> B{"Exames de imagem<br/>informados?"}
    B -- "sim (fluoroscopia e cintilografia)" --> C["Modelo completo<br/>AUC 0,913"]
    B -- não --> D["Modelo reduzido<br/>AUC 0,877, com aviso"]
    C --> E["Probabilidade calibrada<br/>(Platt)"]
    D --> E
    E --> F["Faixa: baixo risco,<br/>indeterminado ou alto risco"]
    E --> G["3 fatores que mais pesaram<br/>e as 13 contribuições (SHAP)"]
```

### Arquitetura: tudo local

```mermaid
flowchart LR
    subgraph PC["Computador do usuário (sem internet)"]
        direction LR
        N["Navegador<br/>React + TypeScript"] <-->|"HTTP em 127.0.0.1"| API["API local<br/>FastAPI"]
        API --> S["Serviços<br/>tcc_diag.inference"]
        S --> M[("Modelos e manifestos<br/>conferidos por SHA-256")]
    end
```

Os pesos dos modelos são conferidos pelo SHA-256 ao abrir. Se um arquivo faltar ou estiver
diferente do treinado, o módulo aparece como **indisponível** em vez de rodar com o modelo errado.

## Resultados principais

Números das tabelas finais (`reports/tables/14_*`), com intervalo de confiança de 95%.

| Módulo | Onde foi medido | Resultado |
|---|---|---|
| Cardíaco | Cleveland, validação cruzada aninhada (10 × 3) | AUC **0,913** (0,874–0,951); MCC 0,695 |
| Cardíaco | outros centros (Hungria; VA Long Beach; Suíça) | AUC 0,893; 0,706; 0,729 |
| Raio-X pediátrico | Kermany, teste oficial (624 imagens) | AUC **0,974** (0,960–0,985); sensibilidade 0,992; especificidade 0,714 |
| Raio-X pediátrico | Kermany, metade B, módulo adaptado (o da ferramenta) | AUC **0,988** (0,973–0,997); sensibilidade 0,985; especificidade 0,855 |
| Raio-X pediátrico | VinDr-PCXR (Vietnã), hospital nunca visto | AUC 0,698 (0,652–0,742); sensibilidade 0,088: **reprovado** |
| Raio-X adulto | RSNA/NIH, teste novo (pacientes reais) | AUC **0,976** (0,970–0,981); sensibilidade 0,902; especificidade 0,952 |
| Detector de domínio | VinDr-PCXR | 92,9% das imagens saem como inconclusivas, em vez de um resultado não validado |
| Portão | radiografias de 3 hospitais × fotos e paisagens nunca vistas | 99,9–100% aceitas; 100% das não radiografias recusadas |
| Ferramenta | tempo de raio-X + Grad-CAM (p95) | 0,16 s na CPU; 0,09 s na GPU |
| Ferramenta | acessibilidade (axe-core, WCAG 2.2 AA) | 0 violações em 81 verificações |

**A mensagem central:** dentro do hospital de origem, os modelos vão muito bem; fora dele, caem.
O projeto mede essa queda, mostra-a na tela e faz a ferramenta dizer "não sei" quando a imagem
foge do treino.

<p align="center">
  <img src="reports/figures/15_f03_auc_dentro_fora.png" alt="Gráfico de AUC com intervalo de confiança por conjunto: os pontos do mesmo hospital do treino ficam acima de 0,9; os de outro hospital sem dados dele no treino caem para 0,70 a 0,77 no raio-X pediátrico e no cardíaco da VA e da Suíça" width="720">
  <br><sub>AUC no hospital de origem (azul), em outro hospital sem dados dele no treino (laranja) e em outro hospital depois de adaptar com dados dele (verde).</sub>
</p>

O projeto também **replicou os vazamentos de dados comuns na literatura** e mediu quanto eles
inflam o resultado: cópias do mesmo paciente no Kaggle, SMOTE antes da divisão, escolha do
modelo pelo teste, divisão por imagem em vez de por paciente.

<p align="center">
  <img src="reports/figures/15_f04_vazamento.png" alt="Gráfico de halteres: a acurácia com a prática da literatura fica acima da do protocolo correto em todos os casos, chegando a quase 1,0 com cópias do paciente no heart.csv" width="720">
  <br><sub>Acurácia com o protocolo correto (círculo) e com a prática da literatura (losango). Com cópias do paciente, a random forest passa de 0,83 para 0,997.</sub>
</p>

## O que o projeto faz diferente

- **Pré-registro antes de cada leitura de teste.** Critérios, limiares e hipóteses foram gravados
  com data e SHA-256 antes de olhar o teste. Um script confere a ordem dos 21 pré-registros.
- **Validação sem vazamento.** Validação cruzada aninhada no cardíaco e divisão por paciente nas
  radiografias, com sentinelas de rótulos embaralhados (AUC ≈ 0,5).
- **Atalhos procurados de propósito.** A rede pediátrica aprendeu o formato da imagem, e não só o
  pulmão. Isso foi provado por intervenção e mostrado ao usuário em vez de escondido.
- **Explicações testadas.** SHAP e LIME comparados entre si, e o Grad-CAM passou no teste de
  sanidade (o mapa muda quando a rede é embaralhada).
- **Falha visível.** Portão, detector de domínio e validação local por hospital transformam
  "fora do que foi validado" em mensagem clara.
- **Engenharia de software.** 686 testes Python e 201 da interface (componentes, ponta a ponta,
  acessibilidade e regressão visual), modelos com *model card* e hash, e tudo funcionando sem
  internet.

## Começar rápido

> [!TIP]
> O passo a passo completo, com os arquivos dos modelos e a solução de problemas, está no
> [guia de uso](#guia-de-uso-e-de-teste-manual-versão-10).

```powershell
# 1. ambiente (uma vez): Python 3.12 e bibliotecas nas versões travadas
uv sync

# 2. coloque os pesos dos modelos em models/ (não vão para o git; ver o passo 3.3 do guia)

# 3. abrir a ferramenta
.\iniciar.bat              # abre http://127.0.0.1:8000 no navegador
```

---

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

<table>
  <tr>
    <td width="50%"><img src="docs/versao_1_0/01_inicio.png" alt="Tela Início: um cartão para a radiografia de tórax, outro para o risco cardíaco, os 3 passos de uso e os limites antes de usar"></td>
    <td width="50%"><img src="docs/versao_1_0/20_novo_menu_acessibilidade.png" alt="Menu de acessibilidade aberto: tamanho do texto, alto contraste, tema e reduzir movimento"></td>
  </tr>
  <tr>
    <td align="center"><sub>Início</sub></td>
    <td align="center"><sub>Menu de acessibilidade (Alt+0)</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/versao_1_0/19_novo_hospital_validado.png" alt="Raio-X com o hospital de demonstração Kermany: limiar local de 69% e nota da validação local"></td>
    <td width="50%"><img src="docs/versao_1_0/21_novo_foto_recusada.png" alt="Raio-X recusando um arquivo que não é radiografia de tórax, com a mensagem do motivo"></td>
  </tr>
  <tr>
    <td align="center"><sub>Hospital com validação local aprovada</sub></td>
    <td align="center"><sub>Arquivo que não é radiografia: recusado com o motivo</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/versao_1_0/14_cardiaco_resultado.png" alt="Risco cardíaco: ficha preenchida, risco indeterminado de 38% na escala com as três faixas e os fatores que mais pesaram"></td>
    <td width="50%"><img src="docs/versao_1_0/05_raio_x_falso_positivo_nota.png" alt="Raio-X inconclusivo: radiografia diferente das usadas no treino, com a leitura da rede fechada e marcada como não validada"></td>
  </tr>
  <tr>
    <td align="center"><sub>Risco cardíaco: faixa e fatores que mais pesaram</sub></td>
    <td align="center"><sub>Radiografia fora do treino: inconclusivo</sub></td>
  </tr>
</table>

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

Todas as telas da versão 1.0, comparadas com a versão beta, estão em
[`docs/versao_1_0/`](docs/versao_1_0/README.md).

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

---

## Como o trabalho foi feito

Cada etapa seguiu o mesmo ciclo: explicação com a literatura, implementação, verificações
automáticas, registro e aprovação do discente antes da próxima. O plano completo, com cada
decisão e cada aprovação, está em [`PLANO_DESENVOLVIMENTO.md`](PLANO_DESENVOLVIMENTO.md).

```mermaid
flowchart TB
    subgraph A["Cardíaco"]
        direction LR
        F0["0 · Ambiente<br/>e dados"] --> F1["1 · Dados<br/>tabulares"] --> F2["2 · Modelos"] --> F3["3 · SHAP<br/>e LIME"]
    end
    subgraph B["Radiografias"]
        direction LR
        F4["4 · Dados<br/>de imagem"] --> F5["5 · Redes, Grad-CAM,<br/>validação externa"] --> F5C["5C · Outros<br/>hospitais"]
    end
    subgraph C["Ferramenta e texto"]
        direction LR
        F6["6 · Código<br/>e testes"] --> F7["7 · Ferramenta<br/>beta e 1.0"] --> F8["8 · Tabelas, figuras,<br/>reprodutibilidade"]
    end
    A --> B --> C
```

| fase | o que entregou | onde ver |
|---|---|---|
| 0–1 | ambiente travado, ingestão com hash, análise exploratória e pipelines sem vazamento | notebooks `01`, `02` |
| 2 | 6 modelos na validação cruzada aninhada, escolha estatística, calibração, modelo reduzido e replicação dos vazamentos | notebooks `03`–`04e` |
| 3 | SHAP, LIME, concordância entre modelos e leitura clínica | notebooks `05`–`06b` |
| 4–5 | divisão por paciente, treino de 3 redes, avaliação única no teste, Grad-CAM, RSNA, VinDr-PCXR | notebooks `07`–`13g` |
| 5C | rede pré-treinada em radiografias e recorte dos pulmões, com teste pré-registrado | `scripts/run_5c2.py`, `run_5c3.py` |
| 6–7 | pacote `tcc_diag`, API local, interface web, acessibilidade, portão, validação local | `src/`, `web/` |
| 8 | 10 tabelas e 6 figuras finais, reprodutibilidade, limitações e referências | notebooks `14`, `15` |

## Estrutura do repositório

```text
.
├── src/tcc_diag/        pacote Python: dados, modelos, explicações, serviços, API e conferências
├── notebooks/           35 notebooks, um por etapa (01 a 15), com as verificações de cada uma
├── scripts/             treino, avaliação, ingestão dos dados, prints e conferências
├── tests/               686 testes Python
├── web/                 interface React + TypeScript (dist/ já compilado) e testes da interface
├── models/              model cards e manifestos (os pesos ficam fora do git)
├── configs/             manifesto dos dados, perfis de hospital e lista de referências
├── reports/             métricas (JSON), tabelas (CSV e LaTeX) e figuras (PNG 300 dpi e PDF)
├── casos_teste/         casos e gabarito do teste manual
├── docs/                identidade visual, UX, acessibilidade e registros da versão beta e 1.0
└── iniciar.bat          abre a ferramenta
```

## Reprodutibilidade

| nível | o que faz | precisa de | tempo |
|---|---|---|---|
| 1. Conferir | ambiente igual ao `uv.lock`, dados e modelos pelo SHA-256, 327 verificações gravadas e a ordem dos 21 pré-registros | só o repositório | minutos |
| 2. Refazer o texto | as 10 tabelas e as 6 figuras finais, a partir dos resultados gravados | só o repositório | ~1 min |
| 3. Refazer tudo | cada experimento, do download dos dados à ferramenta | dados, GPU e horas de execução | horas por fase |

```powershell
uv run python scripts/verificar_reprodutibilidade.py   # nível 1: diz "tudo confere" ou o que diverge
uv run pytest                                          # 686 testes
```

Detalhes, fontes de dados e a ordem das etapas em [`REPRODUTIBILIDADE.md`](REPRODUTIBILIDADE.md).

## Limitações

1. **O desempenho não se mantém em outro hospital.** O módulo pediátrico foi reprovado no VinDr-PCXR
   (Vietnã); por isso a ferramenta marca essas imagens como inconclusivas.
2. **Dados públicos e retrospectivos.** Não houve estudo clínico nem teste com médicos usando a
   ferramenta.
3. **As redes aprendem atalhos** de aquisição que a validação interna não mostra.
4. **Os testes foram reaproveitados** por modelos diferentes, sempre com pré-registro. O BRAX,
   que seria o teste intocado, ficou fora por prazo.
5. **No cardíaco, a calibração não se transporta** para outros centros.

As 55 ameaças à validade, por tipo e com o estado de cada uma, estão em
[`LIMITACOES_E_AMEACAS.md`](LIMITACOES_E_AMEACAS.md).

## Documentação

| documento | para quê |
|---|---|
| [`PLANO_DESENVOLVIMENTO.md`](PLANO_DESENVOLVIMENTO.md) | etapas, decisões (com a justificativa) e aprovações |
| [`NOTAS_ARTIGO.md`](NOTAS_ARTIGO.md) | métodos e resultados por etapa, ameaças e diário, para escrever o texto |
| [`REPRODUTIBILIDADE.md`](REPRODUTIBILIDADE.md) | como conferir e refazer cada resultado |
| [`LIMITACOES_E_AMEACAS.md`](LIMITACOES_E_AMEACAS.md) | limitações e ameaças à validade |
| [`REFERENCIAS.md`](REFERENCIAS.md) | todas as referências em ABNT, conferidas, mais bases, software e normas |
| [`GLOSSARIO.md`](GLOSSARIO.md) | termos técnicos explicados em linguagem simples |
| [`PERGUNTAS_E_RESPOSTAS.md`](PERGUNTAS_E_RESPOSTAS.md) | dúvidas do discente e respostas, com a fonte de cada número |
| [`models/`](models/) | *model cards* dos 4 modelos |
| [`docs/`](docs/) | identidade visual, descoberta de UX, acessibilidade e telas das versões |

## Dados, licenças e referências

| base | uso | acesso |
|---|---|---|
| UCI Heart Disease (Janosi et al., 1989) | módulo cardíaco | aberto, CC BY 4.0 |
| Chest X-Ray, Kermany et al. (2018) | módulo pediátrico | aberto, CC BY 4.0 |
| RSNA Pneumonia Detection Challenge e NIH ChestX-ray14 | módulo adulto e validação externa | regras da competição; **imagens não podem ser redistribuídas** |
| VinDr-PCXR (Pham et al., 2022) | hospital novo do pediátrico | PhysioNet, termo de uso; **imagens e predições por imagem fora do git** |
| Caltech-101 e Intel Image Classification | não radiografias do portão | aberto |

Os dados não estão no repositório: cada base é baixada por script, e o SHA-256 dos arquivos é
conferido. As capturas de tela deste README usam só radiografias do Kermany.

Todas as referências do projeto (156, conferidas no Crossref, no DataCite, no OpenAlex ou na
página oficial) estão em [`REFERENCIAS.md`](REFERENCIAS.md), no formato da ABNT NBR 6023:2025.
