# Manual de identidade visual — Segunda Leitura

**Etapa 7.7 (Fase 7B)** · versão 1.0 · 2026-12-04
**Base:** descoberta de UX (`docs/ux-discovery/2026-12-03-ferramenta-apoio-diagnostico-discovery.md`, §6 princípios, §10 inventário, §11 arquitetura).

**Arquivos desta pasta**

| Arquivo | O que é |
|---|---|
| `tokens.json` | **Fonte única** das cores (em OKLCH), fontes, tamanhos, raios, sombras, durações e layout |
| `tokens.css` | Variáveis CSS dos 4 temas, **geradas** (não editar à mão) |
| `TOKENS_GERADOS.md` | Hex de cada token por tema e **contraste medido** de cada par, também gerados |
| `guia_visual.html` | Guia renderizado (marca, cores, tipografia, componentes, resultados, ícones), com troca de tema |
| `prints/` | O guia nos 4 temas (escuro, claro e os dois de alto contraste) |
| `marca/` | Símbolo em SVG (sobre escuro, sobre claro) e ícone da aba |
| `fontes/` | Fontes embutidas (subconjunto latino) e as licenças SIL OFL 1.1 |
| `exemplos/` | Radiografia R02 (Kermany, pública) e a camada real do mapa de evidência |

Regenerar e conferir: `python scripts/build_design_tokens.py` (grava) ou `--check` (só confere).
Testes: `tests/test_design_tokens.py`.

---

## 1. Leitura do projeto e direção

**Leitura:** ferramenta de apoio à decisão clínica · plantonista sem radiologista (P1), clínico com dor torácica (P2), avaliador técnico (P3) · calma, precisa, confiável · uso em computador de hospital, sem internet.

**Restrição que manda (contexto acima da estética):** área da saúde, com acessibilidade obrigatória. Isso exige WCAG 2.2 AA como piso, nunca trocar legibilidade por estilo e evitar estéticas da moda (vidro fosco, neon, gradientes decorativos).

**Ajustes da direção:**

| Ajuste | Posição | Por quê |
|---|---|---|
| Criatividade | segura → equilibrada | confiança vem do familiar; a distinção fica nos detalhes (marca, escalas, dados) |
| Densidade | equilibrada | uma decisão por tela (princípio 2), mas o formulário cardíaco tem 13 campos |
| Variação | uniforme | uma só gramática visual; ferramenta clínica não é peça de marketing |
| Movimento | quase estático | 120–200 ms só para mudança de estado; zero com "reduzir movimento" |

**Tema:** *calmo, preciso, instrumento clínico.*
Uma decisão é aceita se couber num monitor de sala de laudo e rejeitada se lembrar um aplicativo de consumo. Exemplos: cantos de 6 a 10 px (não 24 px); profundidade por tom e borda fina (não sombras grandes); um único acento; números grandes e tabulares.

**Por que escuro por padrão.**
- Foi pedido do discente.
- As estações de visualização de imagens médicas usam fundo escuro para não ofuscar a leitura de uma imagem em tons de cinza. A radiografia é o conteúdo principal da tela de raio-X.
- A preferência por tema escuro é hipótese da descoberta (§7), a confirmar no teste de usabilidade. O tema claro tem a mesma qualidade e fica a um clique, com a preferência lembrada no computador.

## 2. Nome e marca

**Nome: Segunda Leitura** (provisório; confirmar no gate).
- Em radiologia, "segunda leitura" é a revisão de um exame por outro leitor. O nome diz exatamente o que a ferramenta é: uma segunda opinião, nunca a primeira.
- Isso aplica o princípio "honesto" e o aviso fixo "apoio à decisão, não diagnóstico".
- O nome é descritivo e serve aos dois módulos (radiografia e risco cardíaco).
- Fica num lugar só na interface (constante), então trocar é barato.

**Assinatura:** "Segunda Leitura — apoio à decisão em raio-X de tórax e risco cardíaco".

**Símbolo: duas leituras que se sobrepõem.**
- Dois círculos de traço iguais (a leitura do profissional e a do modelo); a interseção (uma *vesica*) é preenchida com a cor da marca.
- A mensagem: a decisão está onde as duas leituras se encontram, e uma não substitui a outra.
- Evita os clichês da saúde (cruz, caduceu, coração, pulmão): o próprio guia de contexto da área recomenda pular esses ícones.

**Construção** (grade de 32 × 32):
- círculos de raio 9 com centros em (12, 16) e (20, 16), traço de 2;
- interseção de x = 16, y = 7,94 a 24,06.

**Uso do símbolo:**

| Regra | Valor |
|---|---|
| Tamanho mínimo | 20 px (abaixo disso, a interseção some) |
| Área livre | metade da altura do símbolo, nos quatro lados |
| Cores | traço = `--cor-texto`; interseção = `--cor-marca-fundo`. Sobre fotos ou radiografias, nunca |
| Proibido | sombra, contorno extra, rotação, outra cor na interseção, deformar, animar |

Arquivos: `marca/simbolo-sobre-escuro.svg`, `marca/simbolo-sobre-claro.svg` e `marca/favicon.svg` (com fundo próprio, legível em qualquer aba). Na interface, o símbolo é um componente com `currentColor`, para trocar de tema sem arquivo novo.

**Logotipo:** símbolo + "Segunda Leitura" em IBM Plex Sans 600, espaçamento −0,01 em, distância de 0,625 em entre os dois. Fica na barra superior, à esquerda, e leva ao Início.

## 3. Princípios visuais

Saem dos 5 princípios da descoberta (§6):

1. **O limite vem junto com o resultado.** Probabilidade sempre sobre uma escala com o limiar ou as faixas, mais a concordância das redes e o alerta principal no mesmo cartão, nunca numa página separada. É a recomendação de explicitar limitações e incerteza junto do resultado (Abgrall et al. 2024, Tab. 1, p. 5).
2. **Calma por padrão.** Um acento, cores de significado só onde há significado, detalhes recolhidos. Excesso de informação gera confiança indevida (Abgrall et al. 2024, p. 4); o mesmo vale para excesso de ênfase.
3. **Cor nunca sozinha.** Toda cor que carrega significado vem com ícone, texto ou posição (▲/▼, rótulo da faixa, título do alerta), conforme o critério 1.4.1 da WCAG 2.2.
4. **Honestidade numérica.** Nunca "0%" nem "100%": abaixo de 1% aparece "< 1%"; acima de 99%, "> 99%". Um modelo não tem certeza; a beta mostrava "100%" no caso R02.
5. **Beleza sem sedução.** O acabamento (tipografia, alinhamento, ritmo) transmite cuidado; nada de efeitos que façam o resultado parecer mais certo do que é (risco "interface bonita aumentar a confiança indevida", descoberta §7).

## 4. Cor

### 4.1 Arquitetura

As cores ficam em três camadas, e nenhum componente usa a primeira diretamente:

1. **Primitivos** (`tokens.json → primitivos`), definidos em **OKLCH**, um espaço perceptualmente uniforme: passos iguais de luminosidade parecem iguais (Ottosson 2020).
   - `ardosia`: neutros levemente azulados, matiz 255;
   - `marca`: verde-azulado, matiz 195;
   - `vermelho`, `ambar`, `verde` e `azul`: os semânticos;
   - `viz`: passos da paleta de dados já validada na D7.9.
2. **Semânticos** (`temas`): o papel de cada cor (`fundo`, `texto`, `alerta-texto`…), um conjunto por tema.
3. **Variáveis CSS** (`tokens.css`): `--cor-<papel>`, geradas. O tema muda só os valores; os componentes não mudam.

### 4.2 Papéis

| Papel | Uso | Regra |
|---|---|---|
| `fundo` | plano da página | — |
| `superficie` | cartões, barra superior | profundidade por tom: no escuro, o que está acima é mais claro |
| `superficie-elevada` | campos, menus, diálogos | — |
| `superficie-realce` | *hover*, faixa de texto | — |
| `borda` | divisórias decorativas | sem exigência de contraste |
| `borda-forte` | contorno de campos e controles | ≥ 3:1 (WCAG 1.4.11) |
| `texto`, `texto-secundario`, `texto-terciario` | hierarquia de texto | **todos ≥ 4,5:1**; o terciário (ajuda, faixa do treino) também passa |
| `marca`, `marca-fundo`, `marca-texto`, `marca-suave` | botão primário, item ativo, seleção | **um** botão primário por tarefa (no Início, um por módulo) |
| `foco` | contorno de foco | ≥ 3:1 sobre qualquer superfície; âmbar no escuro de alto contraste |
| `alerta-*` | erro demonstrado, limite de validade | vermelho; título + ícone de triângulo |
| `atencao-*` | modelo reduzido, desacordo, extrapolação | âmbar; ícone de círculo com exclamação |
| `nota-*` | notas discretas (calibração, qualidade) | só a borda esquerda é azul; o fundo é transparente |
| `sucesso-*` | estado do sistema (modelos prontos, integridade) | **verde nunca num resultado clínico** (§4.3) |
| `zona-baixo`, `zona-indeterminado`, `zona-alto` | as 3 faixas do risco cardíaco | azul · âmbar · vermelho, sempre com rótulo |
| `viz-diminui`, `viz-aumenta` | barras divergentes do SHAP | azul × vermelho, com ▼/▲ e texto |
| `viz-neutro`, `viz-grade`, `viz-eixo` | estrutura dos gráficos | discretos |
| `veu` | fundo atrás de diálogos | — |

### 4.3 Regras de significado

- **Verde é só do sistema.**
  - Um "baixo risco" não exclui doença de um vaso (D3.10), e um raio-X negativo não exclui pneumonia (no teste externo, o pediátrico deixou passar 91%).
  - Pintar esses resultados de verde passaria uma segurança que o modelo não tem.
  - Por isso a faixa baixa é **azul** (a mesma cor de "diminui o risco" no gráfico).
  - O teste `test_no_clinical_color_is_green` impede regressão.
- **Azul = menor, vermelho = maior, âmbar = indeterminado**, nas faixas e nas contribuições: o mesmo código em toda a ferramenta.
- **O acento da marca não se confunde com significado.**
  - O verde-azulado (matiz 195) fica a mais de 25° de matiz do azul dos dados, do verde de sistema e do vermelho de alerta (`test_brand_does_not_collide_with_meaning`).
  - O botão principal nunca é vermelho; na beta, era (descoberta §9).
- **Alerta × nota (D7.8):** o alerta tem fundo, borda e título; a nota é uma linha discreta. Os alertas nunca somem do resultado.
- **Inconclusivo (D7.29, D7.30):** quando o resultado não tem validade conhecida, o título diz "Inconclusivo: …" com o motivo, e o número grande da probabilidade **não aparece**. A leitura da rede (frase, escala, concordância e mapa) fica num `<details>` fechado, com o rótulo "não validada". Um número em destaque seria lido como resultado, mesmo com o aviso ao lado. Desde a D7.32, o motivo em uso é "radiografia diferente das usadas no treino", com o alerta de domínio em primeiro lugar na lista. "Um negativo deste módulo não descarta pneumonia" fica como salvaguarda, para o caso de o detector instalado ser um reprovado.

### 4.4 Temas e contraste

São quatro temas, todos gerados da mesma fonte:

| Tema | Ativação | Mínimo para texto | Mínimo para componentes |
|---|---|---|---|
| Escuro | padrão (`:root`) | 4,5:1 (WCAG 1.4.3) | 3:1 (1.4.11) |
| Claro | `data-tema="claro"` | 4,5:1 | 3:1 |
| Escuro, alto contraste | `data-contraste="alto"` | 7:1 (1.4.6, AAA) | 4,5:1 |
| Claro, alto contraste | `data-tema="claro" data-contraste="alto"` | 7:1 | 4,5:1 |

- **42 pares** de cor são medidos em cada tema; os valores estão em `TOKENS_GERADOS.md`.
- Menores contrastes de texto: no escuro, 6,68:1 (terciário sobre campo); no claro, 4,83:1 (link sobre seleção).
- Nos temas de alto contraste, o menor contraste de texto é 10,86:1.
- **Marcas gráficas** (faixas, barras) exigem 3:1 em todos os temas, sempre com rótulo de texto. A WCAG não tem nível AAA para elementos não textuais, e escurecer mais o âmbar o tornaria indistinguível do vermelho (§4.5).

### 4.5 Daltonismo

Os pares que precisam ser distinguidos (aumenta × diminui; as 3 faixas, duas a duas) são medidos de duas formas, com distância em OKLab × 100:
- **visão comum:** mínimo 15;
- **protanopia e deuteranopia simuladas:** mínimo 8, pela simulação de Machado, Oliveira & Fernandes (2009), severidade 1.

São os mesmos limites do validador da skill dataviz usado na D7.9. **As duas implementações concordam** (o teste `test_delta_e_agrees_with_independent_validator` compara os números).

| Conjunto | Tema | Pior par | Visão comum | Daltonismo |
|---|---|---|---|---|
| Faixas | escuro | alto × indeterminado | 18,5 | 13,1 |
| Faixas | claro | alto × indeterminado | 19,1 | 16,6 |
| Divergente | escuro | aumenta × diminui | 30,7 | 20,7 |
| Divergente | claro | aumenta × diminui | 34,0 | 21,0 |

**Achado no caminho:**
- A primeira versão do tema claro reprovou: o âmbar `#c4781d` e o vermelho `#ec4647` ficavam com ΔE 2,6 para daltônicos, porque tinham a mesma luminosidade.
- A correção foi separar pela luminosidade: o vermelho da faixa alta ficou mais escuro (`#a5292b`).
- No escuro, o âmbar claro (`#f5ae42`) saía da faixa de luminosidade; com o âmbar `#d48e00`, o vermelho foi para `#cf4040`.
- O vermelho do gráfico divergente continua o da D7.9.

### 4.6 Rampa do mapa de evidência

- A rampa vai de `#519ced` a `#0e3d7e`, com transparência 0,65·m^1,5 (D7.9).
- É a **única cor fixa**, igual em todos os temas, porque fica sobre a radiografia, não sobre a interface.
- A legenda mostra a rampa sobre cinza, como ela aparece na imagem.

## 5. Tipografia

| Papel | Fonte | Por quê | Licença |
|---|---|---|---|
| Interface (tudo) | **IBM Plex Sans** (variável, pesos 100–700) | desenhada para interfaces técnicas; formas abertas e algarismos claros; números tabulares para alinhar resultados; acentos completos do português | SIL OFL 1.1 |
| Códigos (SHA-256, margens) | **IBM Plex Mono** 400/500 | mesma família, o que mantém a unidade | SIL OFL 1.1 |
| Fonte facilitada (menu de acessibilidade) | **Atkinson Hyperlegible Next** (variável) | criada pelo Braille Institute para baixa visão; distingue Il1 e O0 | SIL OFL 1.1 |

**Instalação e recuo:**
- As fontes ficam **embutidas** (`fontes/`, subconjunto latino, ~110 KB). Na interface (7.8), vêm dos pacotes `@fontsource` pelo npm.
- Nada é baixado da internet.
- Se a fonte não carregar, entra Segoe UI, que existe em todo Windows.

**Escala** (proporção ~1,25, ajustada à mão, em `rem` para respeitar o zoom do navegador; 7 tamanhos):

| Token | Tamanho | Papel | Entrelinha |
|---|---|---|---|
| `--tamanho-xs` | 12 px | legendas, rodapé, eixos | 1,35 |
| `--tamanho-sm` | 14 px | ajuda, rótulos, botões, mensagens | 1,35–1,5 |
| `--tamanho-base` | 16 px | texto | 1,5 |
| `--tamanho-lg` | 20 px | título de grupo do formulário | 1,2 |
| `--tamanho-xl` | 24 px | título de seção; frase do resultado | 1,2 |
| `--tamanho-2xl` | 32 px | título da página | 1,2 |
| `--tamanho-destaque` | 48 px | o número do resultado ("38%") | 1,0 |

**Regras:**
- Pesos 400, 500 e 600; nunca abaixo de 400.
- Hierarquia por peso e cor antes de tamanho.
- Linhas de leitura com no máximo 65 caracteres.
- CAIXA-ALTA só em rótulos de até 3 palavras acima de um bloco (espaçamento +0,06 em).
- Números sempre tabulares.

## 6. Espaço, grade e layout

- **Unidade de 4 px**, a escala do Tailwind: 4, 8, 12, 16, 24, 32, 48, 64.
- **Proximidade com significado:** espaço menor dentro de um grupo e maior entre grupos.
- **Largura máxima** de 1280 px, centralizada; margens de 24 px.
- **Barra superior** de 56 px, fixa, com marca, navegação, estado dos modelos, tema e acessibilidade (descoberta §11).
- **Alvos de clique ≥ 40 px** de altura, acima do mínimo de 24 px da WCAG 2.5.8.

**Composição por tela:**

| Tela | Padrão | Comportamento |
|---|---|---|
| Início | dois cartões (um por módulo) + "como usar" em 3 passos + limites + exemplos | cartões lado a lado a partir de 1024 px |
| Raio-X | **lado a lado**: envio e idade à esquerda (estreito); resultado e mapa à direita (largo) | empilha abaixo de 1024 px; o resultado entra no lugar do envio, com "Nova análise" |
| Risco cardíaco | formulário em 4 grupos (largo) + resultado fixo à direita (estreito) | o resultado acompanha a rolagem; empilha abaixo de 1024 px |
| Modelos e evidências | 4 cartões + ficha completa por módulo (abas) | — |

Pontos de quebra: 640 / 768 / 1024 / 1280 px. O alvo é o monitor; no celular, a tela funciona, mas não é o desenho principal (descoberta §8).

## 7. Forma, profundidade e movimento

| Token | Valor | Uso |
|---|---|---|
| `--raio-controle` | 6 px | botões, campos, menus |
| `--raio-cartao` | 10 px | cartões, mensagens, área de envio |
| `--raio-pilula` | 999 px | estado dos modelos, trilhos das escalas |
| `--sombra-flutuante` | sombra suave | **só** menus, dicas e diálogos (o que flutua) |
| `--duracao-rapida` / `--duracao-padrao` | 120 / 200 ms | *hover* / abrir e fechar |
| `--curva-padrao` | `cubic-bezier(0.2, 0, 0, 1)` | desaceleração natural |

- Cartões não têm sombra: profundidade por tom de superfície e borda de 1 px.
- O movimento só informa: algo abriu ou um estado mudou.
- Com "reduzir movimento" (menu ou `prefers-reduced-motion`), as durações vão a zero.
- Nada pisca nem se move sozinho.

## 8. Ícones

- **Lucide** (licença ISC), embutidos.
- Traço de 1,75; 20 px nos controles e 16 px dentro do texto; cor do texto ao lado.
- **Ícone nunca sozinho numa ação:** sempre com texto ou com rótulo acessível e dica.

| Significado | Ícone | Significado | Ícone |
|---|---|---|---|
| Início | `house` | Alerta | `triangle-alert` |
| Raio-X | `scan-line` | Atenção / erro de campo | `circle-alert` |
| Risco cardíaco | `heart-pulse` | Nota | `info` |
| Modelos e evidências | `book-open-check` | Rede concorda | `circle-check` |
| Enviar arquivo | `upload` | Integridade | `shield-check` |
| Ajuda do campo | `circle-help` | Nova análise | `rotate-ccw` |
| Imprimir | `printer` | Acessibilidade | `accessibility` |
| Tema escuro / claro | `moon` / `sun` | Detalhes recolhidos | `chevron-down` |

## 9. Componentes

Base: primitivas acessíveis do **Radix UI** (D7.15), estilizadas com os tokens. Todos têm estado de foco visível, *hover*, desabilitado (sem transparência no texto) e funcionam por teclado.

| Componente | Primitiva | Regras |
|---|---|---|
| Botão primário / secundário / discreto | `button` | verbo + objeto ("Analisar radiografia"); um primário por tarefa; desabilitado diz o motivo ao lado |
| Campo numérico com unidade | `input` + rótulo | rótulo visível em cima; unidade à direita; faixa do treino embaixo; erro ao sair do campo |
| Opções exclusivas (sexo, sim/não) | `RadioGroup` | todas as opções à vista; selecionado com fundo, peso e sublinhado |
| Lista de categorias (dor torácica, ECG…) | `Select` | nomes, nunca códigos (D3.19) |
| Ajuda do campo | `Popover` (clique, também pelo teclado) | o que é e onde encontrar |
| Área de envio | `input type=file` + arrastar | formatos, limite e "a imagem não sai deste computador" à vista |
| Escala de probabilidade | próprio | trilho + preenchimento neutro + limiar marcado e rotulado + extremos 0 e 100% |
| Escala de faixas | próprio | 3 segmentos com rótulo e limites; marcador com o valor; faixa ativa em negrito |
| Concordância das redes | próprio | 3 ícones + frase ("As 3 redes concordam" / "Uma rede discorda") |
| Visualizador com mapa | próprio | imagem + camada + controle de opacidade + legenda fixa; "nenhuma evidência localizada" quando nulo |
| Contribuições | próprio | barras divergentes a partir do zero; nome, valor, ▲/▼ e "aumenta/diminui" em texto |
| Mensagem: alerta / atenção / nota / sucesso | `role="note"` / `"status"` | título curto + frase; o alerta não pode ser dispensado |
| Estado dos modelos | `role="status"` | pílula na barra: carregando, prontos (GPU/CPU) ou indisponível, com instrução |
| Detalhes técnicos, todas as contribuições, exemplos | `<details>` nativo (7.8: acessível sem script extra) | recolhidos por padrão |
| Abas das fichas | `Tabs` | — |
| Menu de acessibilidade | `Popover`/`Dialog` | 7.9 |
| Rodapé | — | "Apoio à decisão, não diagnóstico" + versão, sempre visível |

O `guia_visual.html` mostra os componentes com dados reais: C01 (38%, indeterminado) e R02 (> 99%, as 3 redes concordam, mapa real).

## 10. Tom de voz e escrita

**Voz** (constante):

| Característica | É | Não é |
|---|---|---|
| Clínica | "as 3 redes concordam", "vasos na fluoroscopia" | "margens de mesmo sinal", "ca = 0" |
| Honesta | "estimativa", "padrão compatível com", "não exclui" | "diagnóstico", "detectou pneumonia", "garantido" |
| Direta | frases de 8 a 14 palavras; o essencial primeiro | parágrafos de aviso empilhados |
| Respeitosa | o profissional decide | "o sistema recomenda que você…" |

**Tom** (muda com o contexto):
- **Resultado:** sóbrio, sem adjetivos.
- **Erro:** calmo e prático, no formato o que houve + por quê + o que fazer.
- **Alerta de limite:** sério e específico (números, população).
- **Primeiro uso:** acolhedor e breve.

**Regras de escrita:**
1. **Caixa de frase em tudo**, inclusive títulos e menus. É a convenção do português, e por isso substitui o *title case* do guia de escrita em inglês.
2. **Botões:** verbo no infinitivo + objeto, de 2 a 4 palavras ("Analisar radiografia", "Calcular risco", "Usar um exemplo", "Nova análise"). Nunca "OK", "Enviar" ou "Clique aqui".
3. **Erros de campo:** dizem o que fazer, não o que está errado ("Informe uma idade entre 18 e 100 anos").
   - As mensagens dos serviços (`inference/texts.py`, `prepare.MESSAGES`) são a fonte única e já seguem esse formato.
   - Ajustes de redação entram lá, nunca só na interface.
4. **Erros de sistema:** o que falhou + causa provável + próximo passo. Exemplo: "Não foi possível ler o arquivo. Ele não parece uma imagem. Envie um JPEG, PNG ou DICOM."
5. **Sem culpa nem jargão:** nada de "inválido", "erro 422" ou "exception" na tela.
6. **Números no padrão brasileiro:**
   - vírgula decimal ("2,3 mm");
   - porcentagem sem casas ("38%");
   - "< 1%" e "> 99%" nos extremos;
   - faixas com travessão curto ("94–200 mmHg");
   - unidade sempre visível.
7. **Datas por extenso:** "4 de dezembro de 2026".
8. **Estados vazios:** dizem o que fazer ("Envie uma radiografia ou use um exemplo para começar").
9. **Textos fixos de segurança** (aviso, legenda do mapa, legenda das contribuições) vêm de `inference/texts.py` sem edição: são o conteúdo validado nas fases 3 e 5.

## 11. Acessibilidade (base para a 7.9)

O sistema já nasce preparado para o menu de acessibilidade:

| Preferência | Como os tokens atendem |
|---|---|
| Tamanho do texto 100–200% | tudo em `rem`; o menu muda o tamanho da raiz |
| Alto contraste | `data-contraste="alto"` (temas próprios, texto ≥ 7:1) |
| Reduzir movimento | durações em variáveis → 0 ms |
| Espaçamento de texto | entrelinhas em variáveis (WCAG 1.4.12) |
| Fonte facilitada | `--fonte-leitura` (Atkinson Hyperlegible Next) |
| Foco reforçado | `--foco-largura` e `--cor-foco` |
| Cor não é o único meio | regra §3.3, verificada em cada componente da §9 |

## 12. Validação

| O quê | Como | Resultado |
|---|---|---|
| Contraste de 42 pares × 4 temas | `build_design_tokens.py` + teste | todos acima do mínimo (`TOKENS_GERADOS.md`) |
| Daltonismo nas faixas e no divergente | simulação de Machado et al. (2009) + validador dataviz | todos os pares passam; as implementações concordam (±0,1) |
| Verde fora dos resultados clínicos | teste por matiz (OKLCH 115–175°) | passa nos 4 temas |
| Marca × significado | distância de matiz ≥ 25° | passa nos 4 temas |
| Paleta da D7.9 preservada | teste | passa |
| Guia só usa tokens existentes | teste (variáveis e cores literais) | passa |
| Fontes embutidas e licenças | teste | 4 arquivos, 3 licenças OFL, nenhum endereço da internet |
| Símbolo | teste (SVG válido, mesma geometria nos 3 arquivos) | passa |
| Renderização | `guia_visual.html` no Edge, nos 4 temas (`prints/`) | sem erros de console; as 3 fontes carregadas |

## Referências

- Abgrall, G. et al. (2024), *Critical Care*. Tabela 1 (p. 5) e p. 4. [`explore/Referências na Proposta de Trabalho/13054_2024_Article_5005.pdf`]
- Machado, G. M.; Oliveira, M. M.; Fernandes, L. A. F. (2009). *A physiologically-based model for simulation of color vision deficiency*. IEEE TVCG 15(6).
- Ottosson, B. (2020). *A perceptual color space for image processing* (OKLab).
- Sculley, D. et al. (2015). *Hidden technical debt in machine learning systems*, p. 5 (fonte única). [`explore/7`]
- W3C (2023). *Web Content Accessibility Guidelines (WCAG) 2.2*: 1.4.1, 1.4.3, 1.4.6, 1.4.11, 1.4.12, 2.4.7, 2.5.8.
- Nielsen, J. (1994). *10 usability heuristics* (avaliação da beta, descoberta §9).
- Fontes: IBM Plex (IBM, OFL 1.1); Atkinson Hyperlegible Next (Braille Institute, OFL 1.1). Ícones: Lucide (ISC).
