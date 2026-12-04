# Model card — Opacidade pulmonar em radiografia de tórax de adultos (EfficientNet-B0, conjunto de 3)

> **Apoio à decisão, não diagnóstico.** Sinalização de radiografias para revisão por médico, desenvolvida num TCC de Engenharia Mecatrônica (UFSJ). Não aprovada por agência reguladora.

> Arquivo gerado por `scripts/export_xray_modules.py` a partir de `manifest.json` (`tcc_diag.vision.model_card.render`); não editar à mão.

## 1. Objetivo e escopo
- **Propósito:** sinalizar, para revisão médica, radiografias de tórax de adultos com opacidade pulmonar compatível com pneumonia ou outra anormalidade (D5.68).
- **População-alvo:** adultos (≥ 18 anos), incidências AP e PA, do perfil do NIH Clinical Center (RSNA Pneumonia Detection Challenge, rótulos de radiologistas).
- **Roteamento na ferramenta:** idade ≥ 18 anos (D5.67).
- **Saída:** "opacidade compatível com pneumonia ou outra anormalidade" (margem ≥ 0,0) ou "sem opacidade detectada", com a probabilidade calibrada.
- **Não usar:**
  - como diagnóstico de pneumonia: 61% das radiografias com outras doenças ("não normal" sem opacidade) também ficam acima do limiar;
  - em crianças: no VinDr-PCXR a especificidade foi 0,290;
  - em hospitais diferentes sem validação local.

## 2. Estrutura do modelo
- **Rede:** EfficientNet-B0 (torchvision), inicializada com os pesos do ImageNet, ajuste fino completo; dropout 0,3 na cabeça; classes normal × opacidade.
- **Conjunto de 3 redes** (sementes 42, 43, 44): margem = média, sobre as sementes, de (logit da classe positiva − logit da normal).
- **Calibração:** p = σ(margem / T), com T = 1,601 ajustada na validação (560 imagens, equilibrada por incidência), margem média das 3 sementes.
- **Limiar:** margem ≥ 0,0 (equivale a p ≥ 0,50); regra pré-registrada da 5.9c (margem 0).
- **Entrada:** arquivo → `tcc_diag.vision.prepare.prepare` (caminho único da 6.1, com paridade bit a bit com o cache do treino):
  - JPEG/PNG: tons de cinza (PIL 'L') com a orientação EXIF aplicada;
  - DICOM com até 8 bits: leitor do RSNA (Pillow para JPEG com perdas; inverte MONOCHROME1);
  - DICOM com mais de 8 bits: LUT de modalidade + janela pelos percentis 0,5–99,5 (D6.1);
  - redimensionamento por área para 256 × 256 → 224 × 224 → 3 canais normalizados pelo ImageNet; sem equalização de contraste (5.2).
- **Aviso de fora da distribuição** (D5.38, D7.2): aviso se a proporção sai de [p1, p99] ou se algum lado tem faixa lisa maior que o p99 desse lado, nas normais do treino do módulo (1710 normais). Proporção 1,00–1,00; bordas lisas máximas (fração da imagem): top 0,039, bottom 0,047, left 0,070, right 0,062. Na validação, o aviso aparece em 1,8% das normais e 3,6% das positivas.
- **Domínio de aplicabilidade (7.8b):** distância de Mahalanobis (Lee et al. 2018) na média por canal (pooling global) da saída dos blocos features[3] (40 canais) e features[4] (80 canais) de cada uma das 3 redes do módulo; uma média única e uma covariância com encolhimento de Ledoit-Wolf por bloco e por rede, estimadas no treino do módulo; cada uma das 6 distâncias dividida pela sua mediana na validação; escore = média das 6; float32; mesma entrada da ferramenta (cache 256 px -> 224). A primeira rodada (penúltima camada) foi reprovada; esta é a segunda, pré-registrada depois da análise exploratória e conferida em imagens que não entraram na escolha (D7.31–D7.32). Limiar 1,328 (percentil 95 do escore na validação do módulo (fixado antes de qualquer dado externo); fora do domínio = escore > limiar). Veredito: aprovado; fora do domínio, o resultado é **inconclusivo** nos dois sentidos (a leitura da rede fica como informação secundária, não validada). Marcadas como fora do domínio: validação do módulo 5,0% de 560; RSNA, teste novo 7,9% de 3000; Kermany, metade B 93,9% de 312; VinDr-PCXR, treino e validação 100,0% de 6050; VinDr-PCXR, teste 100,0% de 1073. Arquivo `dominio.npz` (`b43552d4355c9008…`, fora do git; `DomainDetector.load` confere o SHA-256).
- **Inferência:** float32 na CPU ou na GPU (D6.4); a avaliação da Fase 5 usou precisão mista float16 na GPU (diferença medida na §9).
- **Explicabilidade:** Grad-CAM sobre a margem, na última camada convolucional (`features[-1]`); o método passou no teste de randomização dos pesos (5.5); pointing game 0,652 × 0,468 do mapa médio das caixas (5.9c). Legenda fixa na interface: "Onde a rede encontrou evidência; não confirma o diagnóstico nem o motivo, e pode parecer plausível mesmo quando a rede erra.".

## 3. Fonte dos dados
- **Origem:** RSNA Pneumonia Detection Challenge (imagens do NIH ChestX-ray14, EUA), divisão v2 pelo paciente real do NIH (5.8), só adultos.
- **Treino:** 3420 imagens (1710 opacidades), equilibradas por classe e incidência (AP × PA); protocolo da 5.3 (augmentation, pesos do ImageNet).
- **Validação** (temperatura e parada antecipada): 560 imagens (280 opacidades), mesmo equilíbrio.
- **Teste do módulo:** teste_novo: 1897 imagens adultas da tarefa principal (1003 opacidades), pacientes sem imagem no treino, lido uma vez (5.9c).
- **Adaptação local:** não há: treino, validação e teste vêm da mesma fonte (RSNA/NIH).
- **Código aberto:** scripts/run_xray_59.py --etapa 5.9c (treino) e scripts/export_xray_modules.py (artefato).

## 4. Avaliação e validação
| conjunto | n (positivos) | AUC (IC 95%) | sensibilidade | especificidade | acurácia | ECE |
|---|---|---|---|---|---|---|
| RSNA teste_novo, adultos (5.9c) | 1897 (1003) | 0,976 (0,970–0,981) | 0,902 | 0,952 | 0,926 | 0,019 |
| VinDr-PCXR, crianças (fora do uso; 5.9d) | 1073 (170) | 0,677 (0,627–0,723) | 0,865 | 0,290 | 0,381 | 0,485 |

- Critérios pré-registrados C1–C5 aprovados (D5.66): AUC em AP 0,976 e em PA 0,974; VPP 0,955; VPN 0,897; nas normais, AUC AP × PA 0,409 (incidência não decide a saída).
- Alvo oficial do RSNA (opacidade × todo o resto): AUC 0,870.
- IC 95% por bootstrap de imagens (sem ID de paciente no RSNA para o bootstrap por grupo; T11), 2000 reamostras.
- Sem comparação com um modelo mais simples ou interpretável (o projeto não tem linha de base não profunda para imagens). No mesmo teste: pediátrico sem ajuste 0,920 (5.9b); ajuste fino da 5.6 nas imagens limpas, 0,967.
- **Validação prospectiva/clínica:** não realizada; resultados retrospectivos.

## 5. Limitações
- **Opacidade não é pneumonia:** o treino é opacidade × normal (D4.3); outras doenças que opacificam o pulmão também disparam o alerta (61% dos 'não normais').
- **Uma só fonte** (NIH Clinical Center, rótulos do desafio RSNA); sem teste externo em adultos.
- **Incidência:** pior localização em PA (pointing game 0,593 × 0,672 em AP).
- **Decodificação:** DICOMs JPEG com perdas são lidos com o Pillow, como no treino (D6.2).

## 6. Integração clínica
- Sinalização para revisão por médico; nunca substitui a leitura da radiografia.
- A interface mostra a probabilidade calibrada, a concordância entre as 3 redes e o Grad-CAM com legenda fixa.
- A idade é obrigatória para o roteamento (pediátrico × adulto).

## 7. Equidade
| conjunto | grupo | n (positivos) | AUC | sensibilidade | especificidade |
|---|---|---|---|---|---|
| RSNA teste novo | sexo: F | 782 (412) | 0,977 | 0,913 | 0,946 |
| RSNA teste novo | sexo: M | 1115 (591) | 0,975 | 0,895 | 0,956 |
| RSNA teste novo | idade (anos): 18–39 | 589 (303) | 0,985 | 0,911 | 0,965 |
| RSNA teste novo | idade (anos): 40–59 | 847 (446) | 0,975 | 0,890 | 0,960 |
| RSNA teste novo | idade (anos): ≥ 60 | 461 (254) | 0,967 | 0,913 | 0,918 |
| RSNA teste novo | incidência: AP | 895 (750) | 0,976 | 0,909 | 0,959 |
| RSNA teste novo | incidência: PA | 1002 (253) | 0,974 | 0,881 | 0,951 |

- Análise descritiva feita na 6.2 com as predições já gravadas do teste (nenhuma decisão depende dela).
- Raça/etnia e nível socioeconômico não estão disponíveis: equidade não auditável nessas dimensões.

## 8. Aspectos regulatórios
- Protótipo acadêmico, sem registro na ANVISA; uso em pacientes exigiria validação clínica e enquadramento como software como dispositivo médico (SaMD).
- Requisito da Fase 7: processar a imagem localmente, sem gravar imagens nem metadados.
- Dados do RSNA Pneumonia Detection Challenge (regras da competição no Kaggle) e do NIH ChestX-ray14; nenhuma imagem está no artefato nem no repositório.
- Responsabilidade pela decisão clínica: do médico que interpreta o exame.

## 9. Manutenção e auditoria
| arquivo | semente | época | SHA-256 | origem |
|---|---|---|---|---|
| `efficientnet_b0_s42.pt` | 42 | 10 | `d8583cf9522d1e06…` | `models/xray/runs/59c_adulto/efficientnet_b0_s42/best.pt` |
| `efficientnet_b0_s43.pt` | 43 | 12 | `7239a2f54e159005…` | `models/xray/runs/59c_adulto/efficientnet_b0_s43/best.pt` |
| `efficientnet_b0_s44.pt` | 44 | 10 | `9cb1b678d37d309d…` | `models/xray/runs/59c_adulto/efficientnet_b0_s44/best.pt` |

- Pesos fora do git (`*.pt`); regeneráveis dos checkpoints de treino por `scripts/export_xray_modules.py`. `XrayModule.load` recusa arquivos cujo SHA-256 difere do manifesto.
- **Predições de referência:** `golden_predictions.csv` (48 imagens; 24 por classe do teste do módulo, random_state 0; float32 na CPU); conferidas pela suíte de testes.
- **Paridade com o experimento** (RSNA teste_novo, todas as imagens, 3000 imagens): com a mesma precisão do experimento (float16), diferença máxima de margem 5,0e-07, dentro de 2 ULP do float16 (100% idênticas); em float32, diferença máxima 0,428, ΔAUC 9,8e-05, 2 decisões trocadas de 1897 (D6.4).
- Versões: python 3.12.16, torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.4, pillow 13.0.0, pydicom 3.0.2, opencv-python-headless 5.0.0.93, pylibjpeg 2.1.0, scikit-learn 1.9.1.
- Qualquer retreino deve repetir o protocolo pré-registrado, a temperatura e o limiar na validação (Sculley et al. 2015, p. 7: limiares fixos ficam inválidos quando o modelo muda).
- Criado em 2026-12-01; decisões D5.65, D5.66, D5.67, D5.68, D5.69, D6.1, D6.2, D6.4.

## 10. Retorno e notificação
- Sem canal de retorno clínico (protótipo acadêmico). Problemas e resultados inesperados: issues do repositório do projeto.
- Antes de qualquer uso local: medir sensibilidade e especificidade numa amostra rotulada do próprio hospital.
