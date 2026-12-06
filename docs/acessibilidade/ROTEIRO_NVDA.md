# Roteiro de teste com leitor de tela (NVDA): cerca de 15 minutos

Complementa a verificação automática da 7.9/7.10 e a árvore de acessibilidade da 7.11
(`ARVORE_ACESSIBILIDADE_7_11.md`), que mostram o que o navegador entrega ao leitor de tela, mas
não como ele soa (T48). Feito por uma pessoa, uma vez antes da defesa, e anotado na tabela final.

## Preparação
1. Instale o NVDA (gratuito, nvaccess.org) e abra a ferramenta com `iniciar.bat`.
2. No Edge, feche as outras abas. Teclas do NVDA: **Insert** é a tecla do NVDA; **H** pula de
   título em título; **Tab** vai ao próximo controle; **Insert+F7** lista links e títulos;
   **Ctrl** cala a fala.
3. Use só o teclado, com os olhos longe da tela sempre que possível.

## Tarefas e o que deve acontecer

| # | tarefa | esperado |
|---|---|---|
| 1 | Na página inicial, aperte **H** várias vezes | ouve os títulos na ordem: "Uma segunda leitura…", "Radiografia de tórax", "Risco cardíaco", "Como usar", "Antes de usar" |
| 2 | Insert+F7, lista de links | os dois "Ver com um exemplo" aparecem diferentes ("…: radiografia de tórax" e "…: risco cardíaco") |
| 3 | Alt+2 (vai ao Raio-X); Tab até "Escolher arquivo"; Enter; escolha `casos_teste/raio_x/R02_pneumonia_bacteriana.jpeg` | anuncia o nome do arquivo |
| 4 | Tab até "Anos", digite 4; Tab até "Analisar radiografia"; Enter | anuncia "Análise concluída: padrão compatível com pneumonia, probabilidade maior que 99%. 1 alerta." e o foco vai ao título do resultado |
| 5 | Desça com a seta para baixo pelo resultado | ouve a escala ("Probabilidade > 99% numa escala de 0 a 100%; limiar de decisão em 50%, acima dele"), "As 3 redes concordam", o alerta "Validado só em um hospital" e o mapa "Mapa de evidência" (sem ler os controles juntos) |
| 6 | Em "Hospital", escolha a demonstração do VinDr e analise de novo | ouve "Módulo não usado neste hospital…" e o alerta, sem nenhuma probabilidade |
| 7 | Alt+3 (Risco cardíaco); Tab até "Calcular risco"; Enter com a ficha vazia | anuncia "Revise 11 campos antes de calcular." e o foco vai ao campo Idade, que é lido com "Informe o valor." |
| 8 | Preencha com o exemplo C01 (Tab até "Preencher com um exemplo…", Enter, escolha C01) e calcule | anuncia "Resultado: risco indeterminado, probabilidade 38%. nenhum alerta."; as contribuições são lidas como "Vasos na fluoroscopia: 0 vasos, diminui o risco" |
| 9 | Alt+0 | abre o menu de acessibilidade; cada opção é lida com o nome e a descrição; Esc fecha e devolve o foco ao botão |
| 10 | Ctrl+P no resultado | a janela de impressão abre; Esc volta à página sem perder o resultado |

## Registro

| # | funcionou? | observação |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |
| 6 | | |
| 7 | | |
| 8 | | |
| 9 | | |
| 10 | | |

Testado por: __________ em __/__/____, NVDA versão ______, Edge versão ______.
