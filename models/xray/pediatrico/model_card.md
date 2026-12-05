# Model card — Pneumonia em radiografia de tórax pediátrica (EfficientNet-B0, conjunto de 3)

> **Apoio à decisão, não diagnóstico.** Sinalização de radiografias para revisão por médico, desenvolvida num TCC de Engenharia Mecatrônica (UFSJ). Não aprovada por agência reguladora.

> Arquivo gerado por `scripts/export_xray_modules.py` a partir de `manifest.json` (`tcc_diag.vision.model_card.render`); não editar à mão.

## 1. Objetivo e escopo
- **Propósito:** sinalizar, para revisão médica, radiografias de tórax de crianças com padrão compatível com pneumonia (bacteriana ou viral).
- **População-alvo:** crianças de 1 a 5 anos, radiografia anteroposterior, do perfil do Guangzhou Women and Children's Medical Center (Kermany et al. 2018).
- **Roteamento na ferramenta:** idade < 18 anos (D5.67); só de 1 a 5 anos é uso validado; 6–17 anos e menores de 1 ano recebem aviso de uso fora da população validada.
- **Saída:** "padrão compatível com pneumonia" (margem ≥ 0,0) ou "sem padrão de pneumonia detectado", com a probabilidade calibrada.
- **Não usar:**
  - para **descartar** pneumonia: no teste externo (VinDr-PCXR) deixou passar 91% das pneumonias;
  - em adultos (use o módulo adulto);
  - em hospitais diferentes do Kermany sem validação local (D5.73).

## 2. Estrutura do modelo
- **Rede:** EfficientNet-B0 (torchvision), inicializada com os pesos do ImageNet, ajuste fino completo; dropout 0,3 na cabeça; classes normal × pneumonia.
- **Conjunto de 3 redes** (sementes 42, 43, 44): margem = média, sobre as sementes, de (logit da classe positiva − logit da normal).
- **Calibração:** p = σ(margem / T), com T = 1,575 ajustada na validação (desenvolvimento + A_val, 825 imagens), margem média das 3 sementes.
- **Limiar:** margem ≥ 0,0 (equivale a p ≥ 0,50); regra pré-registrada da 5.9b (margem 0).
- Limiar relatado, **não usado pela ferramenta**: margem 4,155 (maior margem com sensibilidade ≥ 0,95 em A_val; análise secundária da 5.9b).
- **Entrada:** arquivo → `tcc_diag.vision.prepare.prepare` (caminho único da 6.1, com paridade bit a bit com o cache do treino):
  - JPEG/PNG: tons de cinza (PIL 'L') com a orientação EXIF aplicada;
  - DICOM com até 8 bits: leitor do RSNA (Pillow para JPEG com perdas; inverte MONOCHROME1);
  - DICOM com mais de 8 bits: LUT de modalidade + janela pelos percentis 0,5–99,5 (D6.1);
  - redimensionamento por área para 256 × 256 → 224 × 224 → 3 canais normalizados pelo ImageNet; sem equalização de contraste (5.2).
- **Aviso de fora da distribuição** (D5.38, D7.2): aviso se a proporção sai de [p1, p99] ou se algum lado tem faixa lisa maior que o p99 desse lado, nas normais do treino do módulo (1244 normais). Proporção 0,93–1,65; bordas lisas máximas (fração da imagem): top 0,000, bottom 0,000, left 0,062, right 0,074. Na validação, o aviso aparece em 3,6% das normais e 22,1% das positivas.
- **Domínio de aplicabilidade (7.8b):** distância de Mahalanobis (Lee et al. 2018) na média por canal (pooling global) da saída dos blocos features[3] (40 canais) e features[4] (80 canais) de cada uma das 3 redes do módulo; uma média única e uma covariância com encolhimento de Ledoit-Wolf por bloco e por rede, estimadas no treino do módulo; cada uma das 6 distâncias dividida pela sua mediana na validação; escore = média das 6; float32; mesma entrada da ferramenta (cache 256 px -> 224). A primeira rodada (penúltima camada) foi reprovada; esta é a segunda, pré-registrada depois da análise exploratória e conferida em imagens que não entraram na escolha (D7.31–D7.32). Limiar 1,404 (percentil 95 do escore na validação do módulo (fixado antes de qualquer dado externo); fora do domínio = escore > limiar). Veredito: aprovado; fora do domínio, o resultado é **inconclusivo** nos dois sentidos (a leitura da rede fica como informação secundária, não validada). Marcadas como fora do domínio: validação do módulo 5,1% de 825; Kermany, metade B 4,2% de 312; VinDr-PCXR, teste 92,9% de 1073; RSNA, teste novo 95,5% de 3000; VinDr-PCXR, treino e validação 93,0% de 6050. Arquivo `dominio.npz` (`770711d88beea34d…`, fora do git; `DomainDetector.load` confere o SHA-256).
- **Inferência:** float32 na CPU ou na GPU (D6.4); a avaliação da Fase 5 usou precisão mista float16 na GPU (diferença medida na §9).
- **Explicabilidade:** Grad-CAM sobre a margem, na última camada convolucional (`features[-1]`); o método passou no teste de randomização dos pesos (5.5); no VinDr, pointing game 0,000 (mapa médio das caixas 0,549); pico no abdome em 72% das pneumonias. Legenda fixa na interface: "Onde a rede encontrou evidência; não confirma o diagnóstico nem o motivo, e pode parecer plausível mesmo quando a rede erra.".

## 3. Fonte dos dados
- **Origem:** Kermany et al. 2018 (Guangzhou, China; CC BY 4.0), divisão por paciente (etapa 4.2); duplicatas tratadas como grupo.
- **Treino:** 4719 imagens (3475 pneumonias): treino do desenvolvimento + 3/4 da metade A do teste oficial; augmentation da 5.3 + estiramento aleatório da proporção e faixas (5.4c).
- **Validação** (temperatura e parada antecipada): 825 imagens (603 pneumonias): validação do desenvolvimento + A_val.
- **Teste do módulo:** metade B do teste oficial (312 imagens, 195 pneumonias; pacientes sem imagem no treino), lida uma vez (5.9b).
- **Adaptação local:** o treino inclui metade do teste oficial do Kermany (A): o desempenho em B é 'com adaptação local' e não substitui o resultado principal do artigo (5.4, sem adaptação; T34).
- **Código aberto:** scripts/run_xray_59.py --etapa 5.9b (treino) e scripts/export_xray_modules.py (artefato).

## 4. Avaliação e validação
| conjunto | n (positivos) | AUC (IC 95%) | sensibilidade | especificidade | acurácia | ECE |
|---|---|---|---|---|---|---|
| Kermany, metade B (com adaptação local; 5.9b) | 312 (195) | 0,988 (0,973–0,997) | 0,985 | 0,855 | 0,936 | 0,066 |
| VinDr-PCXR, teste externo (Vietnã; 5.9d) | 1073 (170) | 0,698 (0,652–0,742) | 0,088 | 0,989 | 0,846 | 0,125 |
| contexto: referência sem adaptação, teste oficial (5.4) | 624 (390) | 0,974 | 0,992 | 0,714 | 0,888 | 0,105 |

- IC 95% por bootstrap de grupos de paciente (B) e de imagens (VinDr), 2000 reamostras.
- **Reprovado no teste externo pediátrico** (critérios pré-registrados da 5.9d): no VinDr-PCXR a sensibilidade foi 0,088 (IC 0,048–0,132).
- No RSNA (adultos, fora do uso pretendido) a AUC foi 0,940, mas a margem separa as incidências AP × PA nas normais (AUC 0,930): detector de incidência em adultos (D5.64).
- A metade B entrou na escolha só pelas 4 metas do plano; a escolha entre braços foi feita no RSNA de seleção, antes de ler B (D5.60–D5.62).
- **Validação prospectiva/clínica:** não realizada; resultados retrospectivos.

## 5. Limitações
- **Um só hospital.** Validado só na população do Kermany; reprovado no VinDr-PCXR (D5.73). Nenhuma alternativa testada atingiu os critérios para substituí-lo: a adaptação ao VinDr (5.9e, D5.83) e a receita da Fase 5C (rede pré-treinada em radiografias, com recorte dos pulmões: AUC 0,768 no VinDr sem adaptação e 0,823 com adaptação; D5C.12).
- **Especificidade sem folga** em B: 0,855 (IC 0,788–0,916).
- **Proporção da imagem:** fora da faixa das normais do treino (largura/altura 0,93–1,53), a imagem recebe aviso na interface (D5.38).
- **Atalhos de aquisição:** no Kermany, normais e pneumonias diferem na proporção e nas bordas da imagem (5.4b); o augmentation da 5.4c, usado neste módulo, removeu o atalho das bordas (C6). Rótulos sem adjudicação independente.
- **Confiança:** a probabilidade calibrada (T) vale para a população do Kermany; em outro hospital não está calibrada (ECE 0,125 no VinDr).

## 6. Integração clínica
- Sinalização para revisão por médico; nunca substitui a leitura da radiografia.
- A interface mostra a probabilidade calibrada, a concordância entre as 3 redes, o Grad-CAM com legenda fixa e os avisos de população e proporção.
- Resultado negativo não exclui pneumonia (sensibilidade externa 0,088).

## 7. Equidade
| conjunto | grupo | n (positivos) | AUC | sensibilidade | especificidade |
|---|---|---|---|---|---|
| VinDr-PCXR (externo) | sexo: F | 438 (71) | 0,689 | 0,070 | 0,989 |
| VinDr-PCXR (externo) | sexo: M | 624 (94) | 0,696 | 0,096 | 0,989 |
| VinDr-PCXR (externo) | idade (anos): <1 | 394 (75) | 0,622 | 0,080 | 0,981 |
| VinDr-PCXR (externo) | idade (anos): 1-5 | 535 (71) | 0,668 | 0,042 | 0,994 |
| VinDr-PCXR (externo) | idade (anos): 6-17 | 97 (3) | 0,482 | 0,000 | 1,000 |
| VinDr-PCXR (externo) | idade (anos): sem idade | 47 (21) | 0,848 | 0,286 | 0,962 |

- O Kermany não traz sexo nem idade por imagem: equidade não auditável na população de validação.
- No VinDr (externo) o módulo falha em todos os subgrupos; não há subgrupo em que o uso seja seguro.

## 8. Aspectos regulatórios
- Protótipo acadêmico, sem registro na ANVISA; uso em pacientes exigiria validação clínica e enquadramento como software como dispositivo médico (SaMD).
- Requisito da Fase 7: processar a imagem localmente, sem gravar imagens nem metadados.
- Dados de treino públicos (Kermany, CC BY 4.0). O VinDr-PCXR (PhysioNet) foi usado só na avaliação; nenhuma imagem dele está no artefato nem no repositório.
- Responsabilidade pela decisão clínica: do médico que interpreta o exame.

## 9. Manutenção e auditoria
| arquivo | semente | época | SHA-256 | origem |
|---|---|---|---|---|
| `efficientnet_b0_s42.pt` | 42 | 14 | `27e68b5e8d75c3ad…` | `models/xray/runs/59b_adaptacao/coorte_54c_s42/best.pt` |
| `efficientnet_b0_s43.pt` | 43 | 12 | `7f8c812eaecba715…` | `models/xray/runs/59b_adaptacao/coorte_54c_s43/best.pt` |
| `efficientnet_b0_s44.pt` | 44 | 15 | `c778572b9cc43d1c…` | `models/xray/runs/59b_adaptacao/coorte_54c_s44/best.pt` |

- Pesos fora do git (`*.pt`); regeneráveis dos checkpoints de treino por `scripts/export_xray_modules.py`. `XrayModule.load` recusa arquivos cujo SHA-256 difere do manifesto.
- **Predições de referência:** `golden_predictions.csv` (48 imagens; 24 por classe do teste do módulo, random_state 0; float32 na CPU); conferidas pela suíte de testes.
- **Paridade com o experimento** (Kermany, metade B, 312 imagens): com a mesma precisão do experimento (float16), diferença máxima de margem 5,0e-07, dentro de 2 ULP do float16 (100% idênticas); em float32, diferença máxima 0,426, ΔAUC -2,2e-05, 0 decisões trocadas de 312 (D6.4).
- Versões: python 3.12.16, torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.4, pillow 13.0.0, pydicom 3.0.2, opencv-python-headless 5.0.0.93, pylibjpeg 2.1.0, scikit-learn 1.9.1.
- Qualquer retreino deve repetir o protocolo pré-registrado, a temperatura e o limiar na validação (Sculley et al. 2015, p. 7: limiares fixos ficam inválidos quando o modelo muda).
- Criado em 2026-12-05; decisões D5.62, D5.67, D5.69, D5.73, D5.83, D5C.12, D6.1, D6.4.

## 10. Retorno e notificação
- Sem canal de retorno clínico (protótipo acadêmico). Problemas e resultados inesperados: issues do repositório do projeto.
- Antes de qualquer uso local: medir sensibilidade e especificidade numa amostra rotulada do próprio hospital e, se necessário, recalibrar o limiar (5.9b mostrou que só o limiar local já recupera a especificidade no Kermany; na 5C.3, o limiar fixado num hospital deixou passar 91% das pneumonias no outro).
