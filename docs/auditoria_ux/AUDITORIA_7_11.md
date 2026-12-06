# Segunda Leitura: auditoria de UX/UI (etapa 7.11)

Escopo: a aplicação web pronta (versão 1.0.0-dev no início da auditoria), servida pela API local.
Páginas: Início, Raio-X (vazio, positivo R02, inconclusivo R04, desacordo R06, arquivo inválido
R19, hospital reprovado), Risco cardíaco (vazio, ficha em branco, C01, C05) e Modelos e
evidências. Larguras: computador (1.360 px) e celular (390 px). Navegador: Edge (Playwright).
Data: 2026-12-05/06.

**Método.**
- **Sondas:** as da skill de auditoria de UX/UI (`probe-core`, `probe-heuristics`, `probe-perception`, `probe-ltr`, `probe-focus`, `probe-routes`), executadas na página real em 12 estados × 2 larguras.
- **Passada de leitura:** o texto visível de cada tela, lido como um usuário cético leria.
- **Origem dos dados:** cada achado de texto foi rastreado até onde o texto nasce (API, manifesto, script).
- **Árvore de acessibilidade:** o que o navegador entrega ao leitor de tela.
- **Base dos julgamentos:**
  - critérios da WCAG 2.2 para acessibilidade;
  - heurísticas de Nielsen para usabilidade;
  - o manual de identidade visual do projeto (`docs/identidade_visual/`), que prevalece sobre convenções gerais;
  - a gravidade e a ordem por impacto ÷ esforço são convenções da skill, não normas.

## Resumo

| gravidade | achados | corrigidos |
|---|---|---|
| Grave (o produto se contradiz) | 3 | 3 |
| Acessibilidade | 4 | 4 |
| Nota | 4 | 4 |

Falsos positivos das sondas, conferidos e descartados:
- contraste de 1,74:1 no "limiar 50%": a sonda mediu contra a barrinha do marcador, que é o pai no DOM, e não contra o fundo real; o axe passa;
- `<input type=file>` sem nome: é oculto do leitor de tela e acionado pelo botão "Escolher arquivo";
- selects "sem ajuda": são os selects nativos ocultos do Radix;
- "dois primários concorrentes": a pílula de estado dos modelos e as opções marcadas da ficha não são ações;
- o 422 no console da tela de arquivo inválido: é a resposta esperada da API, e não um erro de JavaScript.

## Achados

**01 · Grave · Raio-X (positivo e inconclusivo)**
O título do primeiro alerta fala de um resultado negativo que não está na tela.
Sobre "Padrão compatível com pneumonia" (R02) e sobre o inconclusivo (R04), o alerta em destaque se chamava "Resultado negativo não exclui pneumonia". Quem lê o título entende que a ferramenta deu negativo. O texto do alerta é sobre a validação em um só hospital.
```
título: "Resultado negativo não exclui pneumonia"  (texts.WARNING_META["populacao_pediatrico"])
resultado na tela: "Padrão compatível com pneumonia"
```
CORREÇÃO: título "Validado só em um hospital", que vale para qualquer resultado. O texto completo continua o mesmo, validado na Fase 5.

**02 · Grave · Modelos e evidências (resumo dos módulos)**
O resumo voltado ao clínico expunha a numeração interna do projeto e nomes de arquivo.
```
"…reprovado no VinDr-PCXR (D5.73). … a adaptação ao VinDr (5.9e, D5.83) … D5C.12)."
"Kermany, metade B (com adaptação local; 5.9b)"   "RSNA teste_novo, adultos (5.9c)"
"Especificidade sem folga em B: 0,855 …"           "…opacidade × normal (D4.3)…"
```
Origem: os textos vêm de `limitacoes` e `desempenho.conjunto` dos manifestos dos módulos. A ficha completa deve manter essas referências; o resumo não.
CORREÇÃO: a API limpa o texto do resumo (`web.api.plain`), tirando os códigos e trocando o jargão ("metade B" → "metade do teste oficial"), com teste. A ficha completa continua com as referências.

**03 · Grave · Raio-X (perfis de hospital)**
Os hospitais de demonstração tinham nomes de uso interno e quebravam as frases em que entravam.
```
"Demonstração: Kermany, metade B (Guangzhou, China)"
"A validação local em Demonstração: VinDr-PCXR (Hanói, Vietnã) reprovou este módulo"
```
CORREÇÃO: "Hospital de demonstração Kermany (Guangzhou, China)" e "Hospital de demonstração VinDr (Hanói, Vietnã)". Os perfis foram regerados pelo `scripts/validate_local.py`; os números não mudaram.

**04 · Acessibilidade (2.4.9, AAA; 2.4.4 em contexto) · Início**
Dois links com o mesmo nome levavam a destinos diferentes.
```
"ver com um exemplo" ×2 → /raio-x?exemplo=R02, /risco-cardiaco?exemplo=C01
```
CORREÇÃO: nomes acessíveis "Ver com um exemplo: radiografia de tórax" e "…: risco cardíaco". O texto visível continua o mesmo, contido no nome (2.5.3).

**05 · Acessibilidade (2.5.8) · Raio-X**
O alvo "Trocar arquivo" tinha 79 × 16 px. Ele passava pela exceção de espaçamento, mas era o menor alvo da tela.
CORREÇÃO: altura mínima de 24 px.

**06 · Acessibilidade (4.1.2, leitura) · Raio-X**
O leitor de tela lia a figura do mapa de evidência com a legenda inteira, inclusive os controles:
```
figure "Mapa de evidência Opacidade 100% Ver só a radiografia Onde a rede encontrou evidência; …"
```
CORREÇÃO: o nome da figura passa a ser o título dela (`aria-labelledby`): "Mapa de evidência".

**07 · Acessibilidade (1.3.1) · Modelos e evidências**
A ficha, em Markdown, começava com `#` e criava um segundo h1, dentro de uma seção h2.
```
h1Count: 2  (outline: H1 "Modelos e evidências" … H1 "Model card — …")
```
CORREÇÃO: os títulos da ficha descem dois níveis ao serem exibidos (h1 → h3, h2 → h4, h3 → h5).

**08 · Nota · celular (390 px)**
O quarto destino da barra, "Modelos e evidências", saía cortado. A barra rola, mas nada indica que há mais um destino.
```
overflowingElements: "Modelos e evidências" right = 516 px (tela de 390 px)
```
CORREÇÃO: rótulo curto "Modelos" abaixo de 640 px (o nome acessível continua o completo) e ícones da barra escondidos no celular. Os 4 destinos cabem em 390 e em 360 px; em 320 px, sobram 2 px dentro da barra rolável.

**09 · Nota · todas as telas**
Havia plurais escritos com "(s)" em mensagens de estado, contagens e valores.
```
"1 alerta(s)"  "Revise 11 campo(s) antes de calcular."  "1 exame(s)"  "0 vaso(s)"  "problema(s)"
```
Origem: "vaso(s)" vinha do Python (`tabular.labels.format_value`) e entrava nas contribuições, nos casos de teste e nas fichas.
CORREÇÃO: plural certo em todas ("1 alerta", "11 campos", "0 vasos"; zero por extenso nos anúncios: "nenhum alerta"). Os casos de teste foram regerados pelo script.

**10 · Nota · Modelos e evidências (cartões cardíacos)**
Os limites dos cartões cardíacos começavam com minúscula e sem ponto, diferente dos outros cartões.
CORREÇÃO: frases padronizadas.

**11 · Nota · Risco cardíaco**
As faixas de risco têm limites diferentes no modelo completo (18%–54%) e no reduzido (18%–63%). Isso não é contradição, cada modelo tem a sua zona equívoca. A escala já mostra os números e o subtítulo diz qual modelo foi usado.
Sem mudança.

## O que funciona (medido)

- **Contraste:** 1.147 elementos de texto medidos nas 12 telas do computador; a única falha apontada é o falso positivo do marcador (descrito acima). Os tokens dão ≥ 4,5:1 nos temas normais e ≥ 7:1 no alto contraste (7.7).
- **Estrutura:**
  - um só h1 por página (depois do achado 07) e marcos completos (`header`, `nav`, `main`, `footer`);
  - link "Pular para o conteúdo" em todas as telas;
  - foco no título do resultado e anúncio em região de status.
- **Sistema visual consistente:** de 5 a 7 tamanhos de fonte por tela, 3 ou 4 raios de borda, de 4 a 8 cores de texto, tudo vindo dos tokens.
- **Carga cognitiva:** de 8 a 31 elementos interativos na primeira tela; o maior número é o da ficha cardíaca, organizada em 4 grupos com títulos.
- **Desempenho:** resposta do servidor em até 116 ms; nenhuma tarefa longa (> 50 ms) registrada; de 571 a 6.345 KB por tela, incluindo as figuras de evidência.
- **Regra da casa respeitada:** o Início tem dois botões primários, e o manual de identidade permite "um primário por tarefa (no Início, um por módulo)".

## Verificação depois das correções

As mesmas sondas, de novo, nas 24 combinações:

| medida | antes | depois |
|---|---|---|
| telas com mais de um h1 | 2 | 0 |
| nomes de link repetidos com destinos diferentes | 2 | 0 |
| "Trocar arquivo" abaixo de 24 px | 8 | 0 |
| plurais com "(s)" no texto visível | 16 | 0 |
| códigos internos fora da ficha completa | 24 | 0 |
| erros de JavaScript no console | 0 | 0 |

Os testes ponta a ponta (7.10), as regras do axe e a regressão visual passam depois das correções. O limite da regressão visual também foi apertado, de 1% para 0,2% dos pixels: a troca do título do alerta passava despercebida com 1%.
