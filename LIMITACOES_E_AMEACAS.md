# Limitações e ameaças à validade

Síntese das 55 ameaças registradas ao longo do trabalho (`NOTAS_ARTIGO.md` §3, T1–T55, com a
mitigação detalhada de cada uma). Elas estão agrupadas pelos quatro tipos clássicos de validade
(Cook & Campbell 1979, na forma usada por Wohlin et al. 2012), mais as limitações de engenharia e
de uso.

Estados: **resolvida** (o problema foi eliminado e há evidência), **mitigada** (reduzida ou
contornada, com efeito residual) ou **aberta** (só declarada; resolver exige dados ou estudos fora
do alcance do TCC).

## O que o texto do TCC precisa dizer primeiro

1. **O desempenho medido no hospital de origem não viaja.** O módulo pediátrico tem AUC 0,974 no
   teste oficial do Kermany e 0,698 no VinDr-PCXR (Vietnã), com sensibilidade 0,088; com dados do
   novo hospital no treino, volta a 0,846 (figura F03; T36). A ferramenta trata isso com o detector
   de domínio, a validação local por hospital e o portão, mas não o resolve.
2. **Dados públicos, retrospectivos e de poucos centros, sem estudo clínico.** Nenhuma avaliação
   com médicos, prospectiva ou de desfecho; o cardíaco vem de 303 pacientes de 1988 (T1, T2, T10,
   T50). É uma ferramenta acadêmica de apoio à decisão, sem registro na ANVISA.
3. **As redes aprendem atalhos de aquisição, e a validação interna não os vê.** Proporção da imagem
   e bordas lisas mudavam a decisão (especificidade 0,99 → 0,55 e 0,25 sob intervenção); a
   validação ficava em AUC 0,999 com ou sem eles (T22, T29, T30). O Grad-CAM continuava plausível
   (T31).
4. **Os testes foram reaproveitados.** O teste do VinDr foi lido três vezes, sempre por modelos
   pré-registrados. O BRAX, que seria o único conjunto intocado, não será usado no TCC:
   não houve tempo para o credenciamento (T45; D5C.14).
5. **No cardíaco, a calibração não se transporta.** Em outros centros a AUC cai (0,71–0,89) e o
   risco é subestimado (CITL até 3,94 na Suíça), e o modelo reduzido só ameniza isso (T2, T19).

## 1. Validade de conclusão estatística
A incerteza e o tamanho das amostras sustentam as conclusões?

| ameaças | o que é | estado |
|---|---|---|
| T1, T16 | Cleveland pequeno (303) e subgrupo feminino pequeno (97; 25 doentes) | mitigada: CV aninhada repetida, IC corrigido, métricas por sexo com IC e recalibração por sexo |
| T3 | ausência informativa em `ca`/`thal` testada com só 6 casos | aberta: teste com baixo poder, relatado como inconclusivo |
| T26 | validação no teto (AUC ≈ 0,999) não distingue variantes na ablação | mitigada: conclusão redigida como "sem ganho mensurável" |
| T28 | 0,9–1,7% das imagens trocam de classe entre sementes | mitigada: conjunto de 3 sementes, alerta de desacordo na ferramenta, modelo descrito como uma realização possível |
| T43 | limiar do modelo final da 5C definido por 132 pneumonias, com IC largo | aberta: relatado com IC; sensibilidade 0,90 otimista por ter sido escolhida nesses dados |
| T53 | IC de uma mesma tabela vêm de métodos diferentes; Wilson ignora o agrupamento por paciente | mitigada: o método de cada IC está na tabela; Wilson e Hanley–McNeil só onde faltava IC |

## 2. Validade interna
Os resultados vêm do que se afirma, sem vazamento nem escolha feita pelo teste?

| ameaças | o que é | estado |
|---|---|---|
| T6, T7, T8 | ID de paciente do Kermany inferido do nome do arquivo; IDs que coincidem entre treino e teste; duplicatas no teste | mitigada: grupos por paciente ∪ duplicatas exatas; teste deduplicado relatado; o teste oficial se comporta como coorte distinta (T33) |
| T11 | RSNA sem ID de paciente real | **resolvida** (5.9a): mapeamento para o NIH dá 12.274 pacientes reais |
| T12 | confundidor de incidência no RSNA: 38% de positivos em AP contra 9% em PA | mitigada: ajuste fino só no subconjunto equilibrado por incidência (a incidência sozinha cai de AUC 0,795 para 0,50); métricas por AP e PA |
| T17 | EDA feita com o conjunto inteiro | mitigada: só descritiva; nenhuma escolha foi feita com ela |
| T22, T24 | compressão JPEG e tamanho diferentes por classe no Kermany; a validação herda o atalho | mitigada: cache por área (assinatura 0,985 → 0,667); diferença validação × teste relatada |
| T32 | teste do RSNA consultado em várias comparações | **resolvida** (5.9a–c): 3.000 imagens nunca lidas confirmam os achados |
| T37, T44, T45 | teste do VinDr e metade B do Kermany relidos por modelos diferentes; uma condição de substituição criada depois de ver a validação | aberta: cada leitura foi pré-registrada; o reúso acumula; a condição só tornou a substituição mais difícil; sem o BRAX (D5C.14), não há teste intocado para confirmar |
| T40, T41, T42 | escolhas da 5C com só dois hospitais; recorte do pulmão por adendo; efeito da aumentação muda de sinal | mitigada: candidatos fixados antes, regra de 1 EP, critérios congelados antes de cada leitura |
| T51, T52 | portão com o teste visto nas três rodadas; meta 0,95 do perfil de demonstração escolhida depois de ver a de 0,90 | aberta: relatado como desvio; as duas versões ficam registradas |

## 3. Validade de construto
O que foi medido é o que se queria medir?

| ameaças | o que é | estado |
|---|---|---|
| T9 | radiografias RGB só numa classe do treino | **resolvida**: são cinza com 3 canais iguais; conversão exata, com teste |
| T13, T35 | no RSNA, "opacidade" não é "pneumonia": 61% das outras anormalidades ficam acima do limiar | mitigada: a saída diz "opacidade compatível com pneumonia ou outra anormalidade" |
| T29, T30 | atalhos de enquadramento: o modelo mede parte do formato da imagem, não só o pulmão | mitigada: demonstrados por intervenção; duas remediações pré-registradas reprovadas; com adaptação local, especificidade 0,855 |
| T31 | Grad-CAM plausível mesmo quando a decisão vem do atalho | aberta: legenda fixa na interface ("não confirma o diagnóstico nem o motivo"); intervenções como auditoria |
| T23 | marcadores e dispositivos associados à classe ou à incidência | mitigada: auditoria pelo Grad-CAM; sem máscara de pulmão na ferramenta |
| T14 | idades impossíveis no RSNA (148–155 anos) | mitigada: tratadas como ausentes, só em análises descritivas |
| T20, T21 | explicações *post hoc* dependem do método (LIME × SHAP discordam no fator principal em 58%); forma linear da regressão logística | mitigada: SHAP exato na ferramenta; explicações descrevem o modelo, não causas |
| T39 | o detector de domínio reage ao processamento da imagem, não só ao hospital | mitigada: erro conservador (mais inconclusivos); a tela diz "radiografia diferente das do treino" |

## 4. Validade externa
Os resultados valem fora das condições do estudo?

| ameaças | o que é | estado |
|---|---|---|
| T36, T38 | o módulo pediátrico não generaliza para outro hospital; o primeiro detector de domínio não o reconhecia | mitigada: detector dos blocos 3–4 aprovado em conferência pré-registrada (93% do VinDr marcado); resultado inconclusivo fora do domínio; o problema de fundo continua aberto |
| T10, T2 | Kermany pediátrico de um centro (Guangzhou); Cleveland de um centro e de 1988 | aberta: validação externa no RSNA, no VinDr e nos outros centros do UCI, todos retrospectivos |
| T15 | população cardíaca encaminhada para angiografia (prevalência 46%) | aberta: uso pretendido declarado; VPP e VPN não valem para triagem |
| T19 | exames ausentes e outras populações | mitigada: modelo reduzido sem `ca`/`thal`; recalibração local recomendada no *model card* |
| T25, T27 | dependência da incidência AP × PA e ordem das arquiteturas que muda fora do domínio | mitigada: AUC por incidência relatada; o módulo adulto não depende dela (0,976 em AP e 0,974 em PA) |
| T34 | o módulo pediátrico da ferramenta foi treinado com metade do teste oficial | mitigada: o resultado principal continua o da 5.4; metade B relatada como "com adaptação local" |
| T46, T47 | validação local demonstrada com amostras que não são hospitais reais; escolha do hospital pelo usuário | aberta: procedimento pronto e testado; falta um hospital real |
| T5 | sem fusão multimodal: não há paciente com radiografia e ficha clínica | aberta: dois módulos independentes, declarado no texto |

## 5. Engenharia e uso
O que limita a ferramenta como software e a sua avaliação com pessoas.

| ameaças | o que é | estado |
|---|---|---|
| T4 | GPU de 4 GB: lote e resolução (256 px) limitados | aberta: escolha de engenharia relatada |
| T48, T50 | acessibilidade e UX verificadas por ferramentas e pelo autor, sem usuários com deficiência, sem leitor de tela e sem teste de usabilidade com médicos | aberta: auditoria reproduzível; roteiro de NVDA pronto e não executado |
| T49 | referências visuais valem para o Edge no Windows; testes ponta a ponta na CPU | mitigada: paridade CPU × GPU conferida na 6.2 |
| T18, T33 | comparações com a literatura misturam populações, arquivos e protocolos | mitigada: comparação direta só com trabalhos no mesmo conjunto e protocolo; tabela com a coluna "protocolo" (T08) |
| T54 | as 96 figuras dos notebooks não seguem o padrão das figuras finais | mitigada: inventário com a maior largura a 300 dpi; as figuras centrais são as 6 novas |
| T55 | referências conferidas pela máquina só por primeiro autor e ano; 47 montadas à mão | mitigada: o documento gerado foi lido entrada a entrada; cada entrada à mão registra a fonte conferida |

## Fora do escopo do TCC (o que separa a ferramenta de um produto)

Dados de muitos hospitais (incluindo brasileiros), validação clínica com leitores e prospectiva,
regulação (ANVISA, RDC 657/2022 e 751/2022; ISO 13485, IEC 62304, ISO 14971, IEC 62366),
integração com PACS e prontuário, e monitoramento contínuo em uso. Detalhes em
`PLANO_DESENVOLVIMENTO.md` ("Caminho até o produto") e `NOTAS_ARTIGO.md` §2.52.

**Primeiro trabalho futuro: a confirmação no BRAX.** A leitura num hospital brasileiro,
fora do pré-treino da TorchXRayVision, foi pré-registrada (5C.1c, leitura 5), mas não
foi feita por prazo (D5C.14). O caminho: credenciamento no PhysioNet; contar as crianças
na planilha; ler os dois modelos uma vez pelo pré-registro já congelado; só depois tentar
melhorar o modelo (5C.5). Detalhes em `NOTAS_ARTIGO.md` §2.73.
