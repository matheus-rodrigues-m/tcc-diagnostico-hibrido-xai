# Conformidade com a WCAG 2.2, nível AA: interface web "Segunda Leitura"

Registro da etapa 7.9 (2026-12-05, D7.35). Escopo: a aplicação web em `web/` servida pela API
local, versão 1.0.0-dev, nas quatro páginas (Início, Raio-X, Risco cardíaco, Modelos e
evidências), nos quatro temas (escuro, claro e os dois de alto contraste) e com as preferências
do menu de acessibilidade.

## Como foi verificado

| verificação | ferramenta | resultado |
|---|---|---|
| Regras automáticas WCAG 2.0/2.1/2.2 A e AA | axe-core 4 (Deque) na página real, `npm run auditar` | 81 verificações (9 estados × 9 configurações), **0 violações**; relatório em `reports/metrics/79_auditoria_acessibilidade.json` |
| Teclado | Tab até voltar ao início, em computador (1.360 px), celular (390 px) e com foco reforçado | 12 páginas: foco sempre visível, nunca sob a barra fixa, sem armadilha |
| Refluxo | largura de 320 px; texto a 200% em 1.360 px | nenhuma rolagem horizontal da página |
| Contraste das cores | `scripts/build_design_tokens.py` e teste (42 pares × 4 temas) | todos acima do mínimo (7.7) |
| Comportamento | 56 testes da interface (Vitest + Testing Library) | menu, preferências, atalhos e estados |
| Inspeção visual | prints com Playwright + Edge | `docs/interface_web/prints_7_9/` |

Regras que o axe deixou para revisão manual, e o resultado da revisão:
- `color-contrast` (36 verificações): (a) os símbolos ▲ e ▼ das contribuições do risco cardíaco,
  que não são texto, ficam escondidos do leitor de tela e vêm sempre com "aumenta"/"diminui";
  (b) itens da navegação parcialmente cortados pela rolagem da própria barra em telas estreitas,
  onde o axe não consegue medir o fundo. As cores desses itens são tokens com contraste medido.

**Limite desta verificação:** ferramentas automáticas acham só parte dos problemas de
acessibilidade. Não houve teste com leitor de tela (NVDA, JAWS) nem com usuários com
deficiência; fica para a auditoria da 7.11 e como trabalho futuro (T48).

## Critérios A e AA

"Atende" = verificado como descrito; "não se aplica" = a interface não tem esse tipo de conteúdo.

| critério | nível | situação | como |
|---|---|---|---|
| 1.1.1 Conteúdo não textual | A | atende | ícones com `aria-hidden` ao lado de texto; botões só de ícone com nome; radiografia e mapa com texto alternativo; axe |
| 1.2.x Mídia temporal | A/AA | não se aplica | sem áudio nem vídeo |
| 1.3.1 Informações e relações | A | atende | títulos em ordem, `fieldset`/`legend`, listas, tabelas, `dl`; axe |
| 1.3.2 Sequência com significado | A | atende | ordem do DOM = ordem visual; passada de teclado |
| 1.3.3 Características sensoriais | A | atende | nenhuma instrução depende de cor, forma ou posição |
| 1.3.4 Orientação | AA | atende | sem trava de orientação; celular (390 px) testado |
| 1.3.5 Identificar o propósito da entrada | AA | não se aplica | os campos são dados clínicos, não dados pessoais do usuário |
| 1.4.1 Uso de cor | A | atende | regra §3.3 do manual: cor sempre com ícone, texto ou posição |
| 1.4.2 Controle de áudio | A | não se aplica | sem áudio |
| 1.4.3 Contraste (mínimo) | AA | atende | tokens ≥ 4,5:1 (7:1 no alto contraste); axe |
| 1.4.4 Redimensionar texto | AA | atende | menu de 100% a 200%; com 150% ou mais, a barra vai para duas linhas e a página para uma coluna, sem perder conteúdo |
| 1.4.5 Imagens de texto | AA | atende | nenhum texto em imagem (o símbolo da marca não tem texto) |
| 1.4.10 Refluxo | AA | atende | 320 px sem rolagem horizontal; tabelas das fichas rolam no próprio quadro (exceção do critério) |
| 1.4.11 Contraste não textual | AA | atende | bordas de campos e controles ≥ 3:1 (tokens) |
| 1.4.12 Espaçamento de texto | AA | atende | a opção "Espaçamento amplo" aplica exatamente os valores do critério; nada é cortado (axe, rolagem e prints) |
| 1.4.13 Conteúdo em foco ou passagem | AA | atende | popovers abrem por clique, fecham com Esc e ficam enquanto o ponteiro está sobre eles (Radix) |
| 2.1.1 Teclado | A | atende | todas as funções pelo teclado; tabelas roláveis recebem foco; passada de teclado |
| 2.1.2 Sem armadilha de teclado | A | atende | o Tab volta ao início em todas as páginas; Esc fecha os menus |
| 2.1.4 Atalhos de uma tecla | A | atende | não há atalhos de uma tecla; todos usam Alt |
| 2.2.1 Tempo ajustável | A | não se aplica | sem limite de tempo |
| 2.2.2 Pausar, parar, ocultar | A | atende | só o ícone de carregamento se move, por poucos segundos, e para com "reduzir movimento" |
| 2.3.1 Três flashes | A | atende | nada pisca |
| 2.4.1 Ignorar blocos | A | atende | link "Pular para o conteúdo" |
| 2.4.2 Página com título | A | atende | título por página |
| 2.4.3 Ordem do foco | A | atende | passada de teclado; o foco vai ao resultado e ao conteúdo ao trocar de página |
| 2.4.4 Finalidade do link | A | atende | textos de link descritivos |
| 2.4.5 Várias formas | AA | atende | barra de navegação, cartões do Início e atalhos Alt+1…4 |
| 2.4.6 Cabeçalhos e rótulos | AA | atende | rótulos visíveis em todos os campos |
| 2.4.7 Foco visível | AA | atende | contorno de 2 px (4 px com halo em "foco reforçado"); passada de teclado |
| 2.4.11 Foco não encoberto (mínimo) | AA | atende | `scroll-padding-top` com a altura da barra (uma ou duas linhas); passada de teclado sem foco sob a barra |
| 2.5.1 Gestos de ponteiro | A | atende | nada exige gesto de vários dedos ou de trajetória |
| 2.5.2 Cancelamento do ponteiro | A | atende | ações no "soltar" (botões nativos) |
| 2.5.3 Rótulo no nome | A | atende | o nome acessível começa pelo texto visível; axe |
| 2.5.4 Acionamento por movimento | A | não se aplica | nada depende de movimento do aparelho |
| 2.5.7 Movimentos de arrastar | AA | atende | arrastar o arquivo tem o botão "Escolher arquivo"; o controle de opacidade aceita clique e setas |
| 2.5.8 Tamanho do alvo (mínimo) | AA | atende | alvos ≥ 40 px de altura (manual §8); axe `target-size` |
| 3.1.1 Idioma da página | A | atende | `lang="pt-BR"` |
| 3.1.2 Idioma das partes | AA | atende | termos técnicos em inglês (ex.: *pointing game*) são nomes de método, exceção do critério |
| 3.2.1 Em foco | A | atende | foco não muda contexto |
| 3.2.2 Em entrada | A | atende | escolher o hospital ou uma preferência não muda de página nem envia nada |
| 3.2.3 Navegação consistente | AA | atende | mesma barra em todas as páginas |
| 3.2.4 Identificação consistente | AA | atende | mesmos ícones e nomes para as mesmas funções |
| 3.2.6 Ajuda consistente | A | atende | estado dos modelos, tema e acessibilidade sempre no mesmo lugar da barra |
| 3.3.1 Identificação do erro | A | atende | erro no campo, em texto, com `aria-invalid` e descrição ligada |
| 3.3.2 Rótulos ou instruções | A | atende | faixas do treino e ajuda por campo |
| 3.3.3 Sugestão de erro | AA | atende | a mensagem diz o valor aceito (ex.: "de 0 a 120") |
| 3.3.4 Prevenção de erros (dados) | AA | não se aplica | nada é enviado, gravado nem comprado |
| 3.3.7 Entrada redundante | A | atende | a idade e a ficha não são pedidas de novo no mesmo fluxo |
| 3.3.8 Autenticação acessível | AA | não se aplica | sem login |
| 4.1.2 Nome, função, valor | A | atende | controles nativos ou Radix; axe sem violações; referências ARIA conferidas |
| 4.1.3 Mensagens de estado | AA | atende | resultado anunciado em região `aria-live`; estado dos modelos `aria-live` |

## Além do AA

- Alto contraste com texto ≥ 7:1 (1.4.6, AAA) e foco reforçado (perto do 2.4.13, AAA).
- Fonte de leitura facilitada (Atkinson Hyperlegible Next) e "reduzir movimento" pelo menu.
- Celular com texto a 200% (195 px equivalentes, além do que o 1.4.10 pede): 8 dos 9 estados
  ainda rolam na horizontal, porque palavras e números grandes não cabem; registrado como limite.

## Referências

- W3C (2023). *Web Content Accessibility Guidelines (WCAG) 2.2*. W3C Recommendation, 5 out. 2023.
- W3C (2023). *Understanding WCAG 2.2* (notas de cada critério, inclusive as exceções de 1.4.10 e 3.1.2).
- Deque Systems. *axe-core* 4 (regras `wcag2a`, `wcag2aa`, `wcag21a`, `wcag21aa`, `wcag22aa`).
- Braille Institute. *Atkinson Hyperlegible Next* (SIL OFL 1.1).
