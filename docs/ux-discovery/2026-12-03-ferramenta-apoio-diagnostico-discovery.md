# Documento de descoberta de UX — Ferramenta de apoio ao diagnóstico

**Data:** 2026-12-03 · **Etapa:** 7.5 (Fase 7B) · **Status:** rascunho para revisão do discente
**Método:** processo de descoberta das skills de UX (problema → personas → tarefas → jornadas →
métricas → síntese), mais inventário de funcionalidades e avaliação heurística da versão beta.

> **Limite deste documento.** Não houve pesquisa com usuários reais (entrevistas, observação,
> testes). Personas, tarefas e jornadas são **hipóteses** construídas a partir da literatura do
> projeto (`explore/`), das decisões já registradas no PLANO e da versão beta. Cada item traz a
> base de evidência. O teste de usabilidade da etapa 7.11 (§5) é o primeiro momento de validação.

---

## 1. Problema

- **Problema:** um profissional de saúde precisa de uma segunda leitura rápida e honesta de uma
  radiografia de tórax ou do risco coronariano de um paciente, entendendo **o que** o modelo
  concluiu, **por quê** e **quando não confiar**, sem treinamento prévio na ferramenta.
- **Quem sente:** médicos de plantão e de ambulatório (usuários clínicos); banca, orientador e TI
  do hospital (avaliadores).
- **Como se resolve hoje:** leitura pelo próprio médico, laudo do radiologista (quando existe,
  com atraso), escores clínicos em papel ou calculadoras online, e a versão beta (Streamlit).
- **Por que falha:** o radiologista nem sempre está disponível no plantão; calculadoras não
  explicam o resultado nem dizem para qual população valem; a beta funciona, mas parece um
  protótipo (§9) e esconde os limites em textos longos.
- **Escopo:** melhoria de produto existente: nova interface sobre a mesma camada de serviço
  (7.1), que não muda.

## 2. Personas

### P1 — "Plantonista sem radiologista" (primária)
- **Papel e contexto:** médico do pronto-atendimento (geral ou pediátrico) que precisa decidir
  conduta com uma radiografia de tórax na mão, muitas vezes sem laudo.
- **Padrão de comportamento:** lê a imagem sozinho, compara mentalmente com a clínica, pede
  opinião a um colega quando dá; tem 1–3 minutos por decisão.
- **Objetivo principal:** saber se a imagem tem padrão de pneumonia (criança) ou opacidade
  (adulto) e se pode confiar nesse resultado para este paciente.
- **Objetivo emocional:** segurança, sem ser induzido a erro; não se sentir "substituído".
- **Objetivo social:** ser visto como criterioso: usa a ferramenta como apoio, não como laudo.
- **Frustrações (hipóteses):** ferramentas que dão "100%" sem contexto; avisos que todo mundo
  ignora por aparecerem sempre; telas lentas; jargão técnico ("margem", "logit").
- **Contexto de uso:** computador compartilhado do hospital, monitor de 21–24", mouse; ambiente
  ruidoso, interrupções; às vezes luz baixa (sala de laudos) → **tema escuro por padrão**; sem
  internet garantida; arquivo vindo do PACS (DICOM) ou exportado (JPEG/PNG).
- **Frase (sintetizada):** "Me diga o que você viu, onde viu e quando eu não devo acreditar em você."
- **Base:** hipótese. Apoio na literatura: clínicos precisam conhecer uso pretendido, população e
  limites do modelo (Abgrall et al. 2024, Tab. 1, p. 5); excesso de informação gera confiança
  indevida (Abgrall et al. 2024, p. 4).

### P2 — "Clínico avaliando dor torácica" (secundária)
- **Papel e contexto:** clínico ou cardiologista no ambulatório, com paciente já encaminhado
  para investigação de doença coronariana, decidindo se segue para exames invasivos.
- **Objetivo principal:** estimar o risco com os dados que tem e entender quais fatores pesaram.
- **Objetivo emocional:** confiança para explicar a decisão ao paciente.
- **Frustrações (hipóteses):** formulários longos com códigos; não saber o que fazer quando falta
  um exame; explicações que parecem causais ("se o colesterol baixar, o risco cai").
- **Contexto:** consultório, com tempo um pouco maior (5–10 min); dados do prontuário e do teste
  ergométrico; nem sempre tem fluoroscopia ou cintilografia.
- **Frase:** "Quero saber em que faixa o paciente está e o que puxou o número."
- **Base:** hipótese; população do Cleveland = pacientes encaminhados (Detrano et al. 1989);
  contribuições não são causas (Carriero et al. 2025, p. 2–3).

### P3 — "Avaliador técnico" (terciária)
- **Papel e contexto:** membro da banca, orientador, comitê ou TI do hospital, que precisa
  entender como os modelos foram feitos, quão bem funcionam e onde falham, e demonstrar a
  ferramenta.
- **Objetivo principal:** encontrar rapidamente ficha, desempenho, limitações e evidências.
- **Frustração:** documentação espalhada; não ter casos prontos para demonstrar.
- **Base:** hipótese, a partir do contexto do TCC e de Abgrall et al. (2024, Tab. 1, itens 3, 4 e 9).

**Prioridade nos conflitos:** P1 > P2 > P3. A interface é desenhada para decisões rápidas e seguras;
detalhes técnicos ficam a um clique, nunca no caminho principal.

## 3. Tarefas (*jobs to be done*)

| # | Tarefa | Importância | Satisfação atual (beta) | Oportunidade* |
|---|---|---|---|---|
| J1 | Quando tenho uma radiografia de tórax e nenhum radiologista disponível, quero uma segunda leitura com o grau de confiança e os limites, para decidir a conduta com mais segurança. | 9 | 5 | 13 |
| J2 | Quando a ferramenta mostra um resultado, quero saber **por que** e **quando não confiar** nele, para não ser induzido a erro. | 10 | 4 | 16 |
| J3 | Quando avalio um paciente com dor torácica já encaminhado, quero estimar o risco e ver o que mais pesou, para decidir se sigo para exames invasivos. | 8 | 6 | 10 |
| J4 | Quando falta um exame ou a imagem é estranha, quero que a ferramenta me diga o que fazer, para não ficar travado nem receber um número sem sentido. | 8 | 6 | 10 |
| J5 | Quando apresento ou avalio a ferramenta, quero ver as fichas, o desempenho e exemplos prontos, para julgar se ela é confiável. | 7 | 5 | 9 |

\*Oportunidade = importância + (importância − satisfação). Notas estimadas pelo assistente a
partir da avaliação heurística da beta (§9); a validar no teste de usabilidade.

- **Emocional (J1–J4):** segurança e controle; nunca surpresa. **Social:** parecer criterioso.
- **Maior necessidade não atendida:** J2. Os limites existem, mas a beta os mostra com o mesmo
  peso visual que todo o resto.

**Mapa da tarefa J1 (raio-X):**

| Etapa | Ação | Atrito na beta | Oportunidade |
|---|---|---|---|
| Preparar | obter o arquivo e a idade | idade não é sugerida pelo DICOM | ler a idade do cabeçalho e pedir confirmação |
| Confirmar | conferir se enviou a imagem certa | não há pré-visualização antes de analisar | miniatura e dados do arquivo antes de analisar |
| Executar | analisar | primeira análise lenta e sem explicação | indicador de progresso com o que está acontecendo |
| Interpretar | ler resultado, mapa e avisos | resultado abaixo da dobra; avisos longos com o mesmo peso | resultado no topo; hierarquia alerta × nota; escala visual da probabilidade |
| Concluir | registrar ou recomeçar | não há "nova análise" nem resumo para imprimir | botão "nova análise"; resumo imprimível sem identificação do paciente |

## 4. Jornadas

### 4.1 Atual (beta), P1 — raio-X
1. **Abre a ferramenta** (tela inicial, sem guia de uso) → *neutro*.
2. **Vai ao Raio-X; a página fica em branco alguns segundos** enquanto os modelos carregam → *confuso/ansioso*.
3. **Envia o arquivo, digita a idade, clica em Analisar** (botão vermelho, cor de perigo) → *neutro*.
4. **Rola a página para ver o resultado**; lê "100%"; vê três caixas de aviso com textos longos → *sobrecarregado*.
5. **Tenta entender o mapa** (legenda em texto pequeno abaixo da imagem) → *incerto*.
6. **Quer analisar outra imagem**: precisa remover o arquivo manualmente → *frustrado*.

### 4.2 Desejada, P1 — raio-X
1. **Abre a ferramenta** (já carregada; tema escuro; aviso "apoio à decisão" discreto e fixo) → *orientado*.
2. **Arrasta a imagem**; vê a miniatura; a idade do DICOM aparece sugerida para confirmar → *no controle*.
3. **Analisa**: progresso com etapas ("lendo a imagem", "analisando", "gerando mapa") em < 1 s → *confiante*.
4. **Resultado no topo**: frase do resultado, probabilidade numa escala com o limiar, concordância das 3 redes em ícones; **alertas** (erro demonstrado) em destaque; **notas** recolhidas → *informado, não sobrecarregado*.
5. **Mapa** sobreposto à imagem, com controle de opacidade e a legenda fixa ao lado → *entende o que o mapa é e não é*.
6. **Nova análise** com um clique; opção de imprimir um resumo → *concluído*.

### 4.3 Jornada de erro (P1 e P2)
- Arquivo errado → mensagem em português **antes** de qualquer resultado, dizendo o que fazer.
- Campo inválido no formulário cardíaco → aviso **no próprio campo**, ao sair dele, não só ao enviar.
- Modelo ausente → tela de manutenção explicando como restaurar (para a TI), sem mostrar o formulário.

### 4.4 Momentos da verdade e lacunas

| Fase | Beta | Desejado | Lacuna | Prioridade |
|---|---|---|---|---|
| Primeira carga | página em branco | modelos carregados ao abrir, com indicador | pré-carga e indicador de status | Alta |
| Leitura do resultado | abaixo da dobra; avisos iguais | resultado no topo; alerta × nota | hierarquia visual | Alta |
| Confiança calibrada | "100%" isolado | escala, concordância e limites juntos | componente de resultado | Alta |
| Entrada de dados | validação só ao enviar | validação no campo, ajuda por campo | formulário guiado | Média |
| Fim da tarefa | sem "nova análise" | recomeço e resumo imprimível | ações de conclusão | Média |
| Avaliação | fichas longas em abas | visão geral com números-chave e fichas completas | página de modelos e evidências | Média |

## 5. Métricas de sucesso (sem telemetria)

**Privacidade em primeiro lugar:** a ferramenta roda localmente, sem login e sem internet; **não
envia nem grava nenhum dado de uso ou de paciente**. As métricas vêm de um teste de usabilidade
moderado (etapa 7.11), com 5 participantes, que, segundo Nielsen, revelam a maior parte dos
problemas de usabilidade, e com os casos de `casos_teste/`.

| Métrica | Meta | Como medir |
|---|---|---|
| **Estrela-guia:** interpretação correta do resultado **e** do aviso principal | ≥ 90% das tarefas | perguntas após cada tarefa ("o que a ferramenta concluiu?" e "há algum motivo para não confiar?") |
| Sucesso na tarefa sem ajuda | ≥ 90% | observação |
| Tempo até o resultado (raio-X / cardíaco) | < 60 s / < 3 min | cronômetro |
| Erros de uso (campo errado, idade errada) | ≤ 1 por sessão | observação |
| SUS (*System Usability Scale*) | ≥ 80 ("excelente") | questionário de 10 itens |
| Saúde técnica: latência p95 por imagem | < 2 s (GPU) / < 5 s (CPU) | `scripts/measure_latency.py` (já medido: 0,09 / 0,16 s) |

**Decisão:** sucesso < 90% numa tarefa → revisar o fluxo da tarefa antes do empacotamento;
SUS < 68 (média de mercado) → rodada de correções e novo teste.

## 6. Princípios de design

1. **O limite vem junto com o resultado.**
   - *Porque:* J2 é a maior oportunidade; Abgrall et al. (2024, Tab. 1) exigem limitações e incerteza explícitas.
   - *Significa:* probabilidade sempre com escala, limiar e concordância; alertas de erro demonstrado ao lado do resultado.
   - *Não significa:* esconder limites numa página separada ou repetir todos os avisos o tempo todo.
2. **Calma por padrão, detalhe sob demanda (divulgação progressiva).**
   - *Porque:* excesso de informação gera confiança indevida (Abgrall et al. 2024, p. 4); contexto de plantão.
   - *Significa:* uma decisão por tela; números técnicos, fichas e notas a um clique.
   - *Não significa:* remover informação; ela continua acessível.
3. **Linguagem clínica, nunca técnica.**
   - *Significa:* "as 3 redes concordam", e não "margens de mesmo sinal"; nomes das categorias, nunca códigos (D3.19).
4. **Prevenir em vez de corrigir.**
   - *Significa:* validação no campo, idade sugerida pelo DICOM, pré-visualização, limites dos campos visíveis.
5. **Acessível e confiável em qualquer computador do hospital.**
   - *Significa:* WCAG 2.2 AA, teclado completo, menu de acessibilidade, funciona sem internet (fontes e ícones embutidos), tema escuro e claro.

## 7. Hipóteses e riscos

| Hipótese | Como validar | Risco se errada |
|---|---|---|
| Médicos preferem tema escuro por padrão | teste de usabilidade + preferência registrada no menu | baixo (alternância visível) |
| A idade do DICOM ajuda mais do que atrapalha | tarefa R16 no teste | médio: confirmação indevida → manter pedido explícito de confirmação |
| Resumo imprimível é útil no fluxo | perguntar no teste | baixo |
| "Exemplos prontos" ajudam o primeiro uso e a banca | observar o primeiro uso | baixo |

| Risco | Probabilidade | Impacto | Mitigação |
|---|---|---|---|
| Interface bonita aumentar a confiança indevida | média | alto | princípio 1; alertas não dispensáveis; texto "apoio à decisão" fixo |
| Duas interfaces (beta e nova) divergirem | média | médio | as duas usam os mesmos serviços e textos (`inference/texts.py`); beta congelada |
| Dependências do *frontend* exigirem internet | baixa | alto | build estático servido pela API local; nada carregado de CDN |
| Escopo crescer além do TCC | média | médio | fora de escopo explícito (§8) |

## 8. Restrições e escopo

- **Técnicas:** Python (serviços existentes) + interface web; Windows; sem internet; GPU opcional.
- **Usuários:** monitores comuns; teclado e mouse; possíveis limitações visuais → menu de acessibilidade.
- **Regulatórias:** protótipo acadêmico sem registro na ANVISA; sem armazenar dados de paciente.
- **Dentro do escopo:** as funcionalidades da §10.
- **Fora do escopo:** login e perfis; histórico ou banco de pacientes; integração com PACS ou
  prontuário; envio de dados para fora da máquina; simulação "e se" (D3.17); uso em celular como
  alvo principal (a tela deve funcionar, mas o desenho é para monitor).
- **Para depois:** integração com PACS (DICOMweb), auditoria de uso com consentimento, múltiplos idiomas.

## 9. Avaliação heurística da beta (Nielsen, 10 heurísticas)

Evidência: prints em `docs/versao_beta_streamlit/`. Gravidade de 0 a 4 (Nielsen):
0 = não é problema; 4 = catastrófico.

| Heurística | Problema observado | Print | Grav. |
|---|---|---|---|
| 1 Visibilidade do estado | página em branco por segundos na primeira visita, sem indicar que os modelos estão carregando | (observado na captura) | 3 |
| 1 Visibilidade do estado | resultado aparece abaixo do formulário, fora da área visível | 04, 14 | 2 |
| 2 Correspondência com o mundo real | números com duas casas ("145,00") para pressão e colesterol | 12, 14 | 2 |
| 2 Correspondência com o mundo real | "margem" e "logits" nos detalhes, sem explicação | 11 | 1 |
| 3 Controle e liberdade | não há "nova análise" nem "limpar formulário" | 03–10 | 2 |
| 4 Consistência e padrões | botão principal vermelho (cor de perigo) para ações neutras; ícones *emoji* | 02, 12 | 2 |
| 4 Consistência e padrões | controles do próprio Streamlit ("Deploy", menu ⋮) sem função para o usuário | todos | 2 |
| 5 Prevenção de erros | idade e campos obrigatórios só verificados após enviar; idade do DICOM não sugerida | 13 | 2 |
| 6 Reconhecer em vez de lembrar | faixas de risco só em texto ("baixo risco abaixo de 18%"), sem escala visual | 14 | 1 |
| 7 Flexibilidade e eficiência | sem atalhos de teclado nem exemplos para experimentar | — | 2 |
| 8 Estética e minimalismo | avisos longos empilhados com o mesmo peso; probabilidade grande e solta | 05, 06 | 3 |
| 9 Reconhecer e recuperar erros | mensagens claras (após 7.3), mas sem indicar o próximo passo | 10 | 1 |
| 10 Ajuda e documentação | sem ajuda por campo (o que é "depressão do ST", onde encontrar) | 12 | 2 |
| Acessibilidade | sem tema escuro, sem ajustes de texto, contraste ou movimento | todos | 2 |

## 10. Inventário de funcionalidades

**Origem:** decisões do PLANO (D…), achados da beta (§9) ou pedido do discente (PD).
**Prioridade:** M = obrigatório; D = desejável.

### Globais
| Funcionalidade | Origem | Prioridade |
|---|---|---|
| Navegação: Início · Raio-X · Risco cardíaco · Modelos e evidências | 7.2, PD | M |
| Aviso "apoio à decisão, não diagnóstico" fixo e discreto em todas as telas | 7.1 (DISCLAIMER) | M |
| Tema escuro por padrão e tema claro, com preferência lembrada no computador | PD | M |
| Menu de acessibilidade (§10.5) | PD | M |
| Indicador de estado dos modelos (carregando / pronto / indisponível com instruções) | §9 H1 | M |
| Funciona sem internet (fontes e ícones embutidos) | contexto | M |
| Atalhos de teclado (por exemplo, abrir arquivo, analisar, nova análise) e navegação completa por teclado | §9 H7, WCAG | M |
| Exemplos prontos para experimentar (casos públicos do Kermany e do Cleveland) | §9 H7, J5 | D |
| Resumo imprimível do resultado, sem identificação do paciente | jornada 4.2 | D |

### Raio-X
| Funcionalidade | Origem | Prioridade |
|---|---|---|
| Envio por arrastar e soltar ou clique (JPEG, PNG, DICOM) com pré-visualização | 7.2, §9 | M |
| Idade obrigatória em anos e meses; **sugerida pelo cabeçalho DICOM**, com confirmação | D5.67, D7.14 | M |
| Roteamento pela idade, mostrado ("módulo pediátrico, escolhido pela idade") | D5.67 | M |
| Progresso da análise | §9 H1 | M |
| Resultado em frase (pediátrico × adulto: "opacidade… ou outra anormalidade") | D5.68 | M |
| Probabilidade calibrada numa escala com o limiar | D5.26, §9 H6 | M |
| Concordância das 3 redes (ícones + texto) | D5.27 | M |
| Mapa de evidência sobreposto, com opacidade ajustável e comparação com a original | D5.43, D7.9 | M |
| Legenda fixa do mapa; "nenhuma evidência localizada" quando nulo | D5.43, D7.5 | M |
| Alertas em destaque (população, idade, desacordo, escopo DICOM, geometria no adulto) | D5.73, D7.8, D7.13 | M |
| Notas discretas (qualidade da imagem com a direção do atalho; calibração) | D7.8, D5.26 | M |
| Detalhes técnicos recolhidos (margens, metadados DICOM) com explicação | 7.2 | D |
| Mensagens de erro com o próximo passo | D7.12, §9 H9 | M |
| Nova análise | §9 H3 | M |

### Risco cardíaco
| Funcionalidade | Origem | Prioridade |
|---|---|---|
| Formulário em grupos (paciente, repouso, teste ergométrico, exames de imagem opcionais) | 7.2 | M |
| Categorias pelo nome; unidades e faixas visíveis; números sem casas desnecessárias | D3.19, §9 H2 | M |
| Ajuda por campo (o que é e onde encontrar) | §9 H10 | M |
| Validação no campo, ao sair dele | §9 H5, D7.3 | M |
| Modelo reduzido explicado quando faltam os exames de imagem | 2.5b, D3.12 | M |
| Probabilidade + faixa numa escala (baixo · indeterminado · alto) | etapa 2.4 (D2.19–D2.23; Kuhn p. 254) | M |
| Três maiores contribuições, com valor e sentido, sem eleger fator principal | D3.8 | M |
| Todas as contribuições (gráfico divergente + tabela) e notas (idade, dor torácica) | D3.18, D7.9 | M |
| Avisos (baixo risco ≠ exclui doença de 1 vaso; extrapolação; reduzido) | D3.10, D7.3 | M |
| Sem simulação "e se" | D3.17 | M (restrição) |
| Limpar formulário / nova avaliação | §9 H3 | M |

### Modelos e evidências
| Funcionalidade | Origem | Prioridade |
|---|---|---|
| Visão geral dos 4 módulos: para quem, desempenho, principal limitação | Abgrall Tab. 1 | M |
| Fichas completas (os `model_card.md` versionados) | 6.2, D6.5 | M |
| Explicações: SHAP × LIME; o que o Grad-CAM mostra e não mostra | D3.15, D5.43 | M |
| Versão e integridade dos modelos (SHA-256 do índice) | D6.6 | D |

### Acessibilidade (menu)
| Funcionalidade | Base | Prioridade |
|---|---|---|
| Tamanho do texto (100 / 125 / 150 / 200%) | WCAG 1.4.4 | M |
| Alto contraste (≥ 7:1) | WCAG 1.4.6 (AAA) | M |
| Reduzir movimento (sem animações) | WCAG 2.3.3; `prefers-reduced-motion` | M |
| Espaçamento de texto ampliado | WCAG 1.4.12 | M |
| Fonte de leitura facilitada (Atkinson Hyperlegible, SIL OFL) | baixa visão | D |
| Foco reforçado e links sublinhados | WCAG 2.4.7, 2.4.13 | M |
| Resultados anunciados ao leitor de tela (regiões *live*) | WCAG 4.1.3 | M |
| Preferências lembradas no computador; "restaurar padrão" | — | M |

## 11. Arquitetura da informação

```
Barra superior: [marca] · Início · Raio-X · Risco cardíaco · Modelos e evidências · [status dos modelos] · [tema] · [acessibilidade]
Rodapé fixo discreto: "Apoio à decisão, não diagnóstico" · versão
Início ─ o que a ferramenta faz (2 cartões, um por módulo) · como usar em 3 passos · limites principais · exemplos
Raio-X ─ [Envio + idade] → [Resultado | Mapa] → alertas → notas → detalhes (recolhidos) → nova análise / imprimir
Risco cardíaco ─ [Formulário em 4 grupos] → [Resultado: escala + faixa | top-3] → avisos → todas as contribuições (recolhidas) → nova avaliação / imprimir
Modelos e evidências ─ visão geral (4 cartões) · ficha completa de cada módulo · explicações · integridade
```

## 12. Próximos passos
- [x] 7.6 Arquitetura técnica e API local sobre os serviços (decisão D7.15)
- [x] 7.7 Manual de identidade visual e design system a partir dos princípios da §6 (`docs/identidade_visual/`)
- [x] 7.8 Telas seguindo a §11 e o inventário da §10 (`web/`)
- [ ] 7.9 Menu de acessibilidade (§10)
- [ ] 7.10 Testes; 7.11 auditoria e teste de usabilidade com as métricas da §5
