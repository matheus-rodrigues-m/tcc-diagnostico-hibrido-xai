# PLANO DE DESENVOLVIMENTO — TCC
**Desenvolvimento de uma Ferramenta Híbrida de Auxílio ao Diagnóstico Médico Utilizando Visão Computacional e Modelos Preditivos Explicáveis**
Discente: Matheus Rodrigues Silva Maia · Orientador: Prof. Matheus Wanderley Romão · UFSJ / Eng. Mecatrônica

> Protocolo: cada etapa = explicação + fonte → implementação atômica → verificações → **gate** ("Aprovado, podemos avançar para a etapa X").
> Legenda de status: ⬜ não iniciado · 🟨 em andamento / aguardando gate · ✅ aprovado

---

## Painel de status

| Fase | Descrição | Status |
|---|---|---|
| 0 | Ambiente, ingestão e integridade dos dados | ✅ |
| 1 | Dados tabulares: EDA, limpeza, pipelines anti-vazamento | ✅ |
| 2 | Modelagem tabular: CV aninhada, comparação, calibração | ✅ |
| 3 | XAI tabular: SHAP e LIME | ✅ |
| 4 | Dados de visão: inspeção, splits por paciente, CLAHE, augmentation | ✅ |
| 5 | Transfer learning, avaliação clínica, Grad-CAM, RSNA externo | ✅ (encerrada no gate de 2026-12-01: `coorte_54c` mantido como módulo pediátrico, D5.83; leitura das etapas 5.6–5.9e pelo discente e pelo orientador recomendada) |
| 6 | Consolidação em `src/` + pytest | ✅ (gate aprovado em 2026-12-01) |
| 7 | Integração: serviços + Streamlit | ✅ (encerrada em 2026-12-03 como versão beta, com o pedido da Fase 7B) |
| 7B | Interface profissional (web, UX/UI, identidade visual, acessibilidade) | 🟨 (7.4–7.8b ✅, segunda rodada da 7.8b aprovada; 7.8c–7.11 depois da Fase 5C, D5C.1) |
| 5C | Generalização entre hospitais (terceira base, rede pré-treinada em raio-X, recorte pulmonar) | 🟨 (antecipada para antes da 7.8c, D5C.1; 5C.1a ✅; 5C.1b aguardando o acesso ao BRAX; 5C.2a ✅; 5C.2b ✅ (vencedor L); D5C.5 decidida; 5C.2c ✅ (vencedor Lj, caixa justa), aguardando gate) |
| 8 | Consolidação científica para o texto do TCC | ⬜ |

---

## Checklist detalhado

### Fase 0 — Ambiente, ingestão e integridade
- [x] 0.1 Ambiente: uv + Python 3.12 + `pyproject.toml` + PyTorch CUDA (teste: `python scripts/check_env.py`) ✅
- [x] 0.2 Estrutura de pastas, `git init`, `.gitignore`, `src/tcc_diag/{paths,seed}.py` (teste: `pytest tests/test_paths.py`) ✅
- [x] 0.3 Ingestão Cleveland + sha256 (teste: `python scripts/ingest_heart.py` + `pytest tests/test_data_heart.py`) ✅
- [x] 0.4 Download Kermany + integridade (teste: `python scripts/ingest_kermany.py` + `pytest tests/test_data_kermany.py`) ✅
- [x] 0.5 Download RSNA + integridade (teste: `python scripts/ingest_rsna.py` + `pytest tests/test_data_rsna.py`) ✅
- [x] 0.6 Benchmark GPU (teste: `python scripts/benchmark_gpu.py` + `pytest tests/test_gpu_benchmark.py`) ✅

### Fase 1 — Dados tabulares
- [x] 1.1 `01_tab_eda_clinica.ipynb` — EDA clínica, missingness informativa, outliers, plausibilidade (teste: 18 asserts no notebook + `pytest tests/test_eda_tabular.py`) ✅
- [x] 1.2 `02_tab_preprocessamento_pipeline.ipynb` + `src/tcc_diag/tabular/preprocessing.py` — pipelines por família dentro do fold; teste de rótulos embaralhados (AUC≈0,5) (teste: 19 asserts no notebook + `pytest tests/test_tabular_preprocessing.py`) ✅

### Fase 2 — Modelagem tabular
- [x] 2.1 `03_tab_modelagem_cv_aninhada.ipynb` + `src/tcc_diag/tabular/{nested_cv,models}.py`, `src/tcc_diag/{metrics,stats}.py` — CV aninhada (3×10 externo / 5 interno / Optuna 50) + Dummy + LR (teste: 22 asserts no notebook + `pytest tests/test_nested_cv.py`) ✅
- [x] 2.2 `03b_tab_modelos_cv_aninhada.ipynb` + `scripts/run_tab_nested_cv.py` (cache) — RF, SVM, XGBoost, LightGBM, CatBoost no mesmo framework (teste: 14 asserts no notebook + `pytest tests/test_nested_cv.py`) ✅
- [x] 2.3 `04_tab_comparacao_campeao.ipynb` + `src/tcc_diag/stats.py` (DeLong, t corrigido, t bayesiano) — Friedman+Nemenyi, Nadeau–Bengio, ROPE, regra 1-EP → campeão = **LR** (teste: 9 asserts no notebook + `pytest tests/test_stats.py`) ✅
- [x] 2.4 `04a_tab_overfitting_calibracao.ipynb` + `src/tcc_diag/tabular/evaluation.py` — curvas de aprendizado, calibração aninhada (Platt + sexo), limiar 0,5 calibrado, zona equívoca, MCC (teste: 13 asserts no notebook + `pytest tests/test_tabular_evaluation.py`) ✅
- [x] 2.5 `04c_tab_modelo_final.ipynb` + `src/tcc_diag/tabular/final_model.py` + `scripts/train_heart_final.py` — modelo final (LR + Platt + sexo + 3 faixas), artefato `models/heart/` com manifesto/SHA-256/predições de referência/model card; teste de estresse em Hungria/VA/Suíça (teste: 9 asserts no notebook + `pytest tests/test_heart_final_model.py`) ✅
- [x] 2.5c `04e_tab_vies_variancia.ipynb` — **(complementar, pedida pelo discente)** curvas de validação viés × variância, decomposição viés² + variância, holdout único × CV aninhada, convergência e learning rate (teste: 8 asserts + `pytest tests/test_tabular_evaluation.py`) ✅
- [x] 2.5b `04d_tab_modelo_reduzido.ipynb` — modelo reduzido **sem `ca` e `thal`** (`slope` mantido: mesmo teste ergométrico), LR + Platt + sexo + três faixas, artefato `heart_lr_reduced.joblib` + manifesto + model card próprios; regra da interface: `ca` e `thal` presentes → completo, senão → reduzido (teste: 12 asserts no notebook + `pytest tests/test_heart_final_model.py`) ✅
- [x] 2.6 `04b_tab_replicacao_vazamento.ipynb` + `src/tcc_diag/tabular/leakage.py` + `scripts/run_tab_leakage.py` + `scripts/ingest_heart_kaggle.py` (teste: 6 asserts + `pytest tests/test_leakage_replication.py`) ✅ — **Replicação do vazamento (tabular)**: mesmos modelos (LR, RF, XGBoost) sob protocolos da literatura × protocolo correto (CV aninhada da 2.1). Δ de AUC/acurácia/MCC por protocolo, com distribuição em ≥ 30 repetições:
  - (a) CV **não aninhada**: tuning e avaliação nos mesmos folds (viés de otimização; Varma & Simon 2006)
  - (b) **SMOTE antes do split** + split único 80/20 (Alsabhan 2025)
  - (c) **seleção de variáveis no conjunto inteiro** antes da CV (Ambroise & McLachlan 2002; Kuhn p.500)
  - (d) **`heart.csv` do Kaggle (1025 linhas, ~723 duplicatas)** com split aleatório (Upadhyayula 2025) × o mesmo arquivo deduplicado
  - (e) variabilidade do **split único** (faixa de acurácia entre 30 seeds: "split de sorte")

### Fase 3 — XAI tabular
- [x] 3.1 `05_tab_xai_shap.ipynb` + `src/tcc_diag/tabular/explain.py` — SHAP exato da LR campeã (saída recalibrada da ferramenta) e da CatBoost (TreeSHAP interventional), dummies agrupadas, interações, estabilidade entre 30 folds (teste: 8 asserts + `pytest tests/test_explain.py`) ✅
- [x] 3.2 `05b_tab_xai_shap_modelos.ipynb` — SHAP dos 6 modelos (mesma escala e referência; permutação na SVM/RF, TreeSHAP no XGBoost/LightGBM) + concordância global, local e de direção (teste: 5 asserts + `pytest tests/test_explain.py`) ✅
- [x] 3.3 `05c_tab_xai_casos.ipynb` — 5 estudos de caso fora-da-amostra (VP, VN, FN, FP, indeterminado) com cascata, perfil dos falsos-negativos e completo × reduzido (teste: 6 asserts + `pytest tests/test_explain.py`) ✅
- [x] 3.4 `06_tab_xai_lime_concordancia.ipynb` — LIME no artefato final: 7 configurações (largura c ∈ {0,25…2}, N ∈ {1000, 5000, 20000}) × 10 seeds × 303 pacientes; estabilidade, tamanho efetivo do kernel, fidelidade e concordância com o SHAP (teste: 8 asserts + `pytest tests/test_lime_explain.py`) ✅
- [x] 3.5 `06b_tab_interpretacao_clinica.ipynb` — direção por categoria (LR × CatBoost), ALE × PDP das contínuas, inversão condicional da idade, calibração aninhada por categoria, síntese esperado × modelo × literatura e ressalvas de não causalidade (teste: 6 asserts + `pytest tests/test_effects.py`) ✅

### Fase 4 — Dados de visão
- [x] 4.1 `07_img_inspecao_datasets.ipynb` — geometria, compressão JPEG, sonda de atalhos só com metadados, RSNA (incidência, caixas, demografia), mudança de domínio (5 asserts) ✅
- [x] 4.2 `07b_img_divisoes.ipynb` + `scripts/build_xray_splits.py` — Kermany por paciente (teste oficial intocado; grupos = paciente ∪ SHA-256 ∪ pHash idêntico), divisão com vazamento para a 5.7, RSNA 60/10/30 e subconjunto equilibrado por incidência (15 asserts + `pytest tests/test_vision_data.py`) ✅
- [x] 4.3 `08_img_preprocessamento_contraste.ipynb` + `scripts/build_xray_cache.py` — cache 256 px por área (reprodutível bit a bit), 5 modos de contraste, atalho residual e distância de domínio (5 asserts) ✅
- [x] 4.4 `08b_img_dataloader.ipynb` — Dataset, augmentation sem espelhamento, pesos de classe, DataLoader reprodutível, velocidade × workers (8 asserts + `pytest tests/test_vision_loader.py`) ✅

### Fase 5 — Transfer learning e avaliação clínica
- [x] 5.1 `09_img_treino_loop.ipynb` + `src/tcc_diag/vision/{models,train}.py` — loop em dois estágios (cabeça → rede inteira), AMP, early stopping pela AUC de validação, checkpoint e histórico; perda inicial = ln 2, decorar 1 lote (inclusive com rótulos sorteados), execução curta das 3 redes, tempo real por época e reprodutibilidade bit a bit na GPU (14 asserts + `pytest tests/test_vision_train.py`) ✅
- [x] 5.2 `09b_img_ablacao.ipynb` + `src/tcc_diag/vision/ablation.py` + `scripts/run_xray_ablation.py` — Ablações (EfficientNet-B0): 5 modos de contraste × {linear probe, rede inteira} × 2 sementes = 20 treinos (2,1 h); escolha pela validação com regra de 1 EP + simplicidade → **rede inteira, sem realce**; RSNA só descritivo (dependência da incidência encontrada) (12 asserts + `pytest tests/test_vision_ablation.py`) ✅
- [x] 5.3 `10_img_transfer_learning_principal.ipynb` + `src/tcc_diag/vision/experiment.py` + `scripts/run_xray_main.py` — 3 arquiteturas × 3 sementes com o protocolo da 5.2 (2 execuções copiadas da ablação + 7 novas, 1,2 h); EfficientNet-B0 e DenseNet-121 empatam (AUC val 0,9991), ResNet-50 abaixo do limiar de 1 EP → **arquitetura de referência: EfficientNet-B0**; instabilidade de predição entre sementes (0,9–1,7%); no RSNA a ordem se inverte (descritivo) (12 asserts + `pytest tests/test_vision_experiment.py`) ✅
- [x] 5.4 `11_img_avaliacao_clinica.ipynb` + `src/tcc_diag/vision/evaluation.py` + `scripts/run_xray_test.py` — protocolo pré-registrado (temperatura, limiares e análises congelados antes do teste); avaliação única no teste oficial: EfficientNet-B0 (3 sementes) AUC 0,974, sens 0,992, **esp 0,714** (meta 0,80 não atingida); IC por bootstrap de pacientes; DeLong/McNemar; **atalho geométrico** identificado por intervenções na validação (10 asserts + `pytest tests/test_vision_evaluation.py`) — ✅
- [x] 5.4b `11b_img_remediacao_proporcao.ipynb` + `src/tcc_diag/vision/remediation.py` + `scripts/run_xray_remediation.py` — estiramento anisotrópico (aleatório × proporção reamostrada) × 3 sementes; critérios C1–C5 pré-registrados antes dos treinos; **nenhum braço aprovado** (C1 0,870/0,881 < 0,90) → referência da 5.3 mantida, teste não relido; efeito parcial e RSNA melhor; **atalho das bordas lisas** (T30) diagnosticado (11 asserts + `pytest tests/test_vision_aspect.py`) — ✅
- [x] 5.4c `11c_img_remediacao_faixas.ipynb` + `remediation.Stage` + `data.stretch_aspect_cover`/`flat_bands` — segunda remediação: estiramento sem preenchimento + faixas lisas aleatórias; C1–C5 + C6 pré-registrados; **nenhum aprovado** (C1 0,725/0,679; C6 0,948 aprovado) → referência da 5.3 mantida, teste não relido, fim das tentativas; dependência geométrica cortada pela metade; aviso de fora da distribuição na interface (9 asserts + `pytest tests/test_vision_aspect.py`) — ✅
  - **Diagnósticos de atalho obrigatórios (D4.14):** diferença de especificidade validação × teste; métricas do teste por tercil de tamanho original; RSNA por incidência; teste deduplicado (618) como sensibilidade
- [x] 5.5 `12_img_gradcam.ipynb` + `src/tcc_diag/vision/gradcam.py`/`gradcam_study.py` + `scripts/run_xray_gradcam.py` — Grad-CAM sobre a margem (3 arquiteturas × 3 sementes), oclusão por borramento; **S1 (sanidade em cascata, pré-registrado) aprovado**; mapas plausíveis também nos FP; intervenções mostram explicação plausível para decisão por atalho (T31) (11 asserts + `pytest tests/test_vision_gradcam.py`) — ✅
  - Auditoria do Grad-CAM: letra "R" no Kermany (qualitativa, 5.5); "AP PORTABLE", fios/eletrodos e incidência no RSNA auditados na 5.6: massa pequena no marcador; o efeito da incidência aparece como evidência pulmonar (D4.4)
- [x] 5.6 `13_img_validacao_externa_rsna.ipynb` + `src/tcc_diag/vision/external.py` + `scripts/run_xray_external.py` — zero-shot (21 redes), ajuste fino (12), Grad-CAM × caixas; pré-registro + leitura única do teste do RSNA; zero-shot 0,922 (0,86 por incidência), ajuste fino 0,980 (7 asserts + `pytest tests/test_vision_external.py`) — ✅ (concluída; revisão do discente ao fim da Fase 5)
  - comparação **secundária pré-registrada** com os modelos remediados (5.4b/5.4c), sem trocar a referência (D5.37)
  - reavaliar as 3 arquiteturas no RSNA (T27)
- [x] 5.7 `13b_img_replicacao_vazamento.ipynb` + `src/tcc_diag/vision/leakage.py` + `scripts/run_xray_leakage.py` — **Replicação do vazamento (imagens)**, EfficientNet-B0 × 3 variantes × 3 sementes (9 treinos, 1,1 h), hipóteses pré-registradas; H1 confirmada (0,975–0,976 × 0,888); H2 refutada só para a divisão por imagem (RSNA +0,016) (10 asserts + `pytest tests/test_vision_leakage.py`) — ✅ (concluída; revisão do discente ao fim da Fase 5):
  - (a) **split aleatório por imagem** no Kermany reunido (mesmo paciente em treino e teste; Salehi 2021, Sebastian 2025, Kundu 2021)
  - (b) **seleção de época/modelo pelo teste** em vez da validação (Kermany 2018, p13)
  - (c) **augmentation/oversampling antes do split** (cópias aumentadas da mesma imagem em treino e teste; Salehi 2021)
  - comparar com o protocolo correto (5.3/5.4); as variantes com vazamento são avaliadas também no teste limpo e no RSNA, para mostrar que o ganho aparente não generaliza
- [x] 5.7b (subetapa criada na execução) — **controle das coortes** `misturado_paciente`: todas as imagens, divisão agrupada por paciente (3 treinos, 0,4 h), H3/H4 pré-registradas; H3 confirmada (96% do ganho interno sem vazamento); H4 formalmente refutada (RSNA +0,019 sobre o correto e +0,003 sobre a divisão por imagem) → a inflação vem da redivisão/mistura de coortes, não do vazamento de paciente (no mesmo notebook 13b) — ✅
- [x] 5.8 (subetapa criada na execução) — **consolidação da Fase 5**, sem GPU: síntese dos achados de visão nas notas (§2.32), auditoria de consistência entre notas, plano e glossário, suíte completa de testes e ruff — ✅
- [x] 5.9a (pedido do discente) `13c_img_rsna_nih_integracao.ipynb` + `src/tcc_diag/vision/rsna_nih.py` + `scripts/ingest_rsna_nih.py` — mapeamento RSNA → NIH (12.274 pacientes reais), anotações adjudicadas (rótulo = Kaggle em 100%), 3.000 imagens nunca lidas, T11 medida (36,5%; ajuste fino limpo 0,967), divisão v2 por paciente (7 asserts + `pytest tests/test_vision_59.py`) — ✅
- [x] 5.9b `13d_img_adaptacao_coorte.ipynb` + `src/tcc_diag/vision/adaptation.py` + `scripts/run_xray_59.py --etapa 5.9b` — adaptação à coorte do teste oficial (A/B por paciente; 6 treinos); escolha pelo RSNA de seleção; `coorte_54c` atinge as 4 metas em B (0,988/0,985/0,855/0,936) e vira o módulo pediátrico (7 asserts) — ✅
- [x] 5.9e (escolha do discente, opção 1 da D5.75) `13g_img_vindr_adaptacao.ipynb` + `src/tcc_diag/vision/vindr_adapt.py` + `scripts/run_vindr_59e.py` (`--fase preparo` / `treino` / `teste`) — adaptação ao VinDr-PCXR: braços `vindr` e `kermany_vindr` × 3 sementes; escolha e limiar (sensibilidade ≥ 0,90) só na validação do VinDr; teste do VinDr relido como 'com adaptação local'; substitui o `coorte_54c` se aprovado nos critérios da 5.9d **e** AUC ≥ 0,95 na metade B do Kermany — código e testes prontos; aguarda o download do treino do VinDr (`download_vindr_pcxr.py --parte train/`)
  - **Autorização (2026-12-01):** o discente pediu para monitorar o download e executar a 5.9e inteira sem novo gate, criando as subetapas de qualidade necessárias e documentando tudo
  - [x] 5.9e.0 Reforço do pré-registro antes de qualquer treino: duplicatas pHash também entre treino e validação do VinDr (divisão por imagem); regra 'duplicatas em > 5% do teste → análise sem elas é a principal' (`dup_analysis_is_primary`); critérios congelados em 2026-12-01T00:11:40 (`13g_criterios_vindr_adaptacao.json`)
  - [x] 5.9e.1 Teste de fumaça com 1.879 DICOMs do treino já baixados (2 épocas, semente 42, os dois braços; teste do VinDr não lido): alinhamento das predições, margens recalculadas, temperatura, limiar, escolha, Grad-CAM e pHash OK (`13g_teste_fumaca.json`)
  - [x] 5.9e.2 Preparo (06:59:54), depois de o download terminar (06:55; SHA-256 dos 7.728 conferido de novo): treino 5.187 (788 pneumonias), validação 863 (132); duplicatas pHash em 9,4% do teste → análise sem elas é a principal (D5.78)
  - [x] 5.9e.3 Treino: 6 modelos em 45 min (AUC de validação 0,817–0,839)
  - [x] 5.9e.4 Pontos de operação congelados às 07:56:24 (escolhido `kermany_vindr`), depois de 10 min de pausa da GPU → leitura única do teste do VinDr e da metade B do Kermany → Grad-CAM
  - [x] 5.9e.5 `13g_img_vindr_adaptacao.ipynb` (15/15 verificações): **parcial** no VinDr (AUC 0,846; sens 0,917; esp 0,521), Kermany B 0,987, Grad-CAM nas lesões (0,42); **não substitui** o `coorte_54c` (D5.77–D5.82)
  - [x] **Pendência do discente (D5.82):** retirar `reports/figures/13f_gradcam_vindr.png` (radiografias do VinDr) do repositório público — **resolvido em 2026-12-01:** o discente reescreveu o histórico com `git-filter-repo` (PNG apagado de todos os commits; as 2 imagens embutidas retiradas só da versão antiga do notebook 13f) e enviou com `push --force`. Conferido: nenhum dos 43 commits tem a figura ou imagens no notebook 13f; o GitHub e a cópia local estão em `5330054`. Os hashes mudaram: 5.9d 2a049aa → **a7609db**; 5.9e 1f63989 → **000d387**. Cópia de segurança local `../backup_antes_limpeza.bundle` (contém as imagens: manter fora de pastas sincronizadas e apagar quando não for mais necessária). Falta só pedir ao suporte do GitHub a limpeza do cache dos commits antigos
  - [ ] Pedido ao suporte do GitHub para limpar o cache dos commits antigos (2a049aa, 1f63989)
- [x] 5.9d `13f_img_vindr_pcxr_externo.ipynb` + `src/tcc_diag/vision/vindr.py` + `scripts/run_vindr_59d.py` (`--fase preparo` / `--fase teste`) — teste pediátrico externo no VinDr-PCXR, pré-registrado e lido uma vez: módulo pediátrico **reprovado** (AUC 0,698; sens 0,088; esp 0,989); Grad-CAM no abdome; decisões D5.71–D5.75 (7 asserts + testes OK) — ✅ (aguarda decisão do discente sobre a correção)
- [x] 5.9c `13e_img_modulo_adulto.ipynb` + `src/tcc_diag/vision/adult.py` + `scripts/run_xray_59.py --etapa 5.9c` — módulo adulto (3 treinos) aprovado em C1–C5 no teste novo: AUC 0,976, AP 0,976, PA 0,974, sens/esp 0,902/0,952, ECE 0,019 (6 asserts) — ✅

### Fase 6 — Consolidação em `src/`
- [x] 6.1 Consolidação em `src/tcc_diag/`: levantamento (cobertura 71%; funções copiadas nos 33 notebooks; sem caminho único de inferência) → `vision/prepare.py` (arquivo JPEG/PNG/DICOM → 256 px → tensor, com metadados para roteamento e avisos; D6.1) com testes de **paridade bit a bit** contra o cache do treino (Kermany, RSNA, RSNA/NIH, VinDr); achado e correção do decodificador JPEG do RSNA (D6.2); `report.py` e `tabular.median_params` (D6.3); 20 testes novos, 329 na suíte, cobertura 72% — ✅
- [x] 6.2 Artefatos dos módulos de raio-X (`scripts/export_xray_modules.py`, `vision/artifact.py`, `vision/model_card.py`, `model_index.py`): pesos (`state_dict`, `weights_only`) com SHA-256, manifesto, predições de referência e *model card* gerado do manifesto em `models/xray/{pediatrico,adulto}/`; índice `models/manifest.json` com os 4 módulos (D6.6); paridade de 100% com as predições da Fase 5 na mesma precisão; inferência canônica em float32 (D6.4); card cardíaco com hash desatualizado corrigido + teste (D6.5); item 10 de Abgrall nos cards; equidade descritiva; 24 testes novos, 353 na suíte — ✅
  - [x] **D6.7 decidida em 2026-12-01 (pela recomendação; executar na publicação):** distribuição dos pesos (fora do git): *release* do GitHub (conferir as regras do RSNA para o adulto) ou regeneração pelos scripts de treino. **Recomendação (6.3):** *release* do GitHub no momento da publicação, com os 6 arquivos (≈ 98 MB) e os manifestos; retreinar não reproduz os mesmos pesos (não determinismo da GPU), então os números publicados só valem para estes arquivos; ler os termos do RSNA antes de anexar o módulo adulto
- [x] 6.3 Suíte pytest: lista do plano mapeada para os testes; **replay da Fase 5** (`test_phase5_replay.py`, 34: ordem do pré-registro, SHA-256 das predições lidas, números publicados e decisões refeitos pelo `src/`, divisão v2 refeita dos brutos); orquestradores sem GPU (`test_vision_orchestration.py`, 14: retomada e alinhamento das predições); funções do Grad-CAM (4); `evaluation.val_ensemble` (D6.8); `tests/conftest.py`: dado local ausente → pulado (D6.11); 405 testes em 4,5–7,5 min, cobertura 86% (`fail_under = 80`, D6.10); sem `data/`: 280 aprovados, 125 pulados, 0 falhas; ruff limpo — ✅

### Fase 7 — Integração e interface
- [x] 7.1 `src/tcc_diag/inference/`: `HeartRiskService` (modelo completo/reduzido, faixas, SHAP top-3, avisos) e `XRayService` (roteamento pela idade, `prepare`, conjunto de 3 redes, Grad-CAM, avisos) + esquemas Pydantic (dois níveis de checagem, D7.3) + exceções + textos fixos (D7.1); faixa de entrada por módulo (D7.2); referência do SHAP versionada (D7.4); Grad-CAM sem mapas nulos (D7.5); correção da D6.4 (D7.6); 0,17 s por imagem na CPU; 28 testes novos, 433 na suíte — ✅
  - [x] **Decidido no gate da 7.2 (D7.8):** o discente pediu a melhor opção pela evidência; o aviso de geometria do pediátrico virou nota de qualidade da imagem, com a direção do atalho no texto
- [x] 7.2 App Streamlit (`app/streamlit_app.py`, `app/pages/`, `inference/display.py`): Início, Raio-X, Risco Cardíaco e Sobre os Modelos sobre os serviços da 7.1; só SHAP (top-3) na tela do paciente, LIME em Sobre (D3.14–D3.15), sem "e se" (D3.17), categorias pelo nome (D3.19); alertas × notas (D7.8); cores validadas e rampa do Grad-CAM corrigida após renderizar (D7.9); 10 testes (`test_app.py`), 448 na suíte — ✅
- [x] 7.3 Entradas difíceis (matriz de 18 casos; PNG de 16 bits, DICOM colorido/vários quadros, mensagens em português, alerta de escopo; D7.10–D7.13) + ponta a ponta na tela (`AppTest`: envio, erros, modelo ausente) + latência (`scripts/measure_latency.py`: p95 0,16 s CPU / 0,09 s GPU por imagem com Grad-CAM); 41 testes novos, 489 na suíte — ✅
  - [x] Complemento (pedido do discente): pasta `casos_teste/` para testes manuais (`scripts/build_test_cases.py`): 8 fichas cardíacas, 21 casos de raio-X e resultados esperados calculados pelos serviços; achado D7.14 (idade DICOM do RSNA) — ✅
- [x] 7.x (feito na 7.1–7.2: textos fixos, faixa por módulo D7.2, sem aviso AP D7.7, nota de geometria D7.8) Avisos da tela de raio-X (D5.26, D5.27, D5.38, D5.43): Grad-CAM com legenda fixa e mapa nulo explicado; probabilidade calibrada para a população de validação; desacordo entre as 3 sementes; **proporção da imagem ou bordas lisas fora da faixa das normais do treino** (proporção 0,93–1,53); incidência AP (T25)
- [x] 7.y (feito na 7.1–7.2) Roteamento pela idade (D5.67): < 18 → módulo pediátrico (`coorte_54c`, 5.9b); ≥ 18 → módulo adulto (5.9c); 6–17 anos fora do uso validado (aviso); no adulto, saída 'opacidade compatível com pneumonia ou outra anormalidade' (D5.68); Grad-CAM com legenda fixa nos dois (D5.69); **no pediátrico, aviso de que só foi validado na população do Kermany e foi reprovado no teste externo do VinDr-PCXR (D5.73)**; a adaptação ao VinDr (5.9e) foi só parcial e não substitui o módulo (D5.80)

### Fase 7B — Interface profissional (pedido do discente em 2026-12-03)
Objetivo: trocar o Streamlit (que vira a **versão beta**) por uma aplicação web profissional, fácil de usar e intuitiva, com identidade visual própria, tema escuro por padrão e claro opcional, menu de acessibilidade e testes de ponta a ponta. Sem login: roda nos computadores do hospital, sem internet. A camada de serviço (7.1) e os modelos não mudam; a interface nova só consome a API.
- [x] 7.4 Registro da versão beta: 18 prints do Streamlit (todas as telas e os estados principais: vazio, resultado, alerta, nota, erro, celular), gerados automaticamente com os casos de `casos_teste/`, em `docs/versao_beta_streamlit/` — ✅
- [x] 7.5 Descoberta de UX (`docs/ux-discovery/2026-12-03-ferramenta-apoio-diagnostico-discovery.md`): 3 personas (hipóteses), 5 tarefas com pontuação de oportunidade, jornadas atual × desejada e de erro, métricas sem telemetria (teste de usabilidade, SUS), 5 princípios de design, **inventário de 46 funcionalidades** com a origem de cada uma, arquitetura da informação e avaliação heurística da beta (14 problemas, gravidade até 3) — ✅
- [x] 7.6 Arquitetura técnica (D7.15: React + TypeScript + Vite no *frontend*; FastAPI no *backend*) e API local `src/tcc_diag/web/` (`python -m tcc_diag.web`): estado dos modelos com carga em segundo plano, conteúdo e campos como fonte única, cardíaco, leitura prévia do arquivo (idade do DICOM), raio-X com imagem e camada do mapa, modelos, fichas e exemplos públicos; erros em português (422/413/503); só 127.0.0.1 por padrão; API responde em 1,8 s (era 8,4 s, D7.19); 18 testes — ✅
- [x] 7.7 Manual de identidade visual e design system (`docs/identidade_visual/`): nome provisório "Segunda Leitura" e símbolo (duas leituras sobrepostas, D7.20); tokens em OKLCH numa fonte única (`tokens.json`) que gera `tokens.css` e a tabela de contrastes (`scripts/build_design_tokens.py`), com 4 temas (escuro padrão, claro e dois de alto contraste) e 42 pares de contraste medidos em cada (D7.22); verde só para estado do sistema, faixas azul · âmbar · vermelho validadas para daltonismo, "< 1%"/"> 99%" nos extremos (D7.21); IBM Plex Sans/Mono e Atkinson Hyperlegible Next embutidas (OFL, D7.23); ícones Lucide; componentes; tom de voz; guia visual renderizado nos 4 temas com dados reais (C01, R02); 21 testes — ✅
- [x] 7.8 Aplicação web `web/` (React + TypeScript estrito + Vite + Tailwind só com os tokens + Radix): barra com os 4 destinos, estado dos modelos (carregando/prontos/indisponível/servidor desligado, com detalhes e integridade), tema escuro padrão e claro lembrado, rodapé com o aviso; **Raio-X** (arrastar ou escolher arquivo, pré-visualização, idade do DICOM sugerida com confirmação, módulo pela idade, escala com o limiar, concordância das 3 redes, alertas com nível, mapa com opacidade e "ver só a radiografia", notas, detalhes técnicos, nova análise); **Risco cardíaco** (ficha em 4 grupos com unidade, faixa do treino, ajuda por campo e validação ao sair, modelo reduzido explicado, faixas com os limites, top-3 e as 13 contribuições, resultado desatualizado marcado); **Modelos e evidências** (4 módulos, fichas completas, SHAP × LIME, Grad-CAM, figuras); exemplos públicos (Kermany, Cleveland); foco e anúncio do resultado para leitor de tela; API: nível e título dos alertas (D7.24), pré-visualização com erro 500 corrigida (D7.25), figuras com lista de permitidas, página de instrução sem `web/dist` (D7.26); "> 99%" nos `casos_teste/` (D7.21); 44 testes da interface (Vitest + Testing Library com respostas reais) e 28 testes Python novos; 12 prints em `docs/interface_web/prints_7_8/` — ✅
- [x] 7.8b (pedido do discente em 2026-12-04, opção (b) da avaliação da generalização) Falha visível fora do domínio: detector de radiografia diferente das do treino (domínio de aplicabilidade, Kuhn §20.5; Mahalanobis nas características da penúltima camada, Lee et al. 2018) com critérios P1–P3 e A1–A2 pré-registrados; imagem fora do domínio → resultado "inconclusivo" nos dois sentidos, com a leitura da rede como informação secundária; serviço, API, interface, casos de teste e *model cards* — **resultado: detector da penúltima camada reprovado** (VinDr 0,4% marcado, AUC 0,576; P3 0,9%; A2 7,1%); regra pré-registrada aplicada: detectores só descritivos, sem alerta, e todo negativo do pediátrico vira "inconclusivo: um negativo deste módulo não descarta pneumonia" (D7.30); exploratório: blocos 3–4 separam os hospitais (AUC 0,98) e a última camada não (D7.31); `src/tcc_diag/vision/domain.py`, `scripts/run_domain_78b.py`, `scripts/explore_domain_78b.py`; 15 testes Python novos (579 no total), 45 da interface. **Segunda rodada (aprovada no gate):** detector nos blocos 3–4, pré-registrado com a mesma régua e conferido no teste do VinDr e nos adultos do RSNA — **aprovado nos dois módulos** (VinDr teste 92,9% marcado, AUC 0,978; falsos negativos marcados 95,5%; adultos 95,5%; Kermany B 4,2%; crianças no adulto 93,9%; RSNA no adulto 7,9%) e instalado decidindo (D7.32); o negativo dentro do domínio volta; exploratório: o detector também reage à leitura do arquivo (T39); `scripts/run_domain_78b_r2.py`, `scripts/explore_domain_78b_r2.py`; 4 testes Python novos (583 no total), 46 da interface
- [ ] 7.8c Validação local e monitoramento: script que mede o módulo numa amostra rotulada de um hospital novo (AUC, sensibilidade, especificidade, fração fora do domínio, limiar local sugerido, sem trocar o limiar da ferramenta) e alerta de proporção de positivos (Sculley et al. 2015, §7, p. 7); exigência de validação local no *model card* (Abgrall et al. 2024, Tabela 1, p. 5; Youssef et al. 2023)
- [ ] 7.9 Acessibilidade: menu (tamanho do texto, alto contraste, reduzir movimento, espaçamento, fonte de leitura facilitada, foco reforçado), atalhos de teclado e conformidade WCAG 2.2 AA
- [ ] 7.10 Testes da interface: unitários, ponta a ponta com os casos de `casos_teste/`, acessibilidade automática (axe) e regressão visual
- [ ] 7.11 Auditoria de UX/UI na aplicação pronta, correções, resumo imprimível, empacotamento local (um comando, sem internet; decidir se `web/dist` vai pronto, D7.26) e prints da versão 1.0 comparados com a beta

### Fase 5C — Generalização entre hospitais (pedido do discente em 2026-12-04; antecipada no mesmo dia para antes da 7.8c–7.11, D5C.1)
- [x] 5C.1a Busca da terceira base pediátrica: a candidata do plano (PadChest) e a parte pediátrica do NIH ChestX-ray14 entraram no pré-treino do peso "all" da TorchXRayVision (etiqueta nih-pc-chex-mimic_ch-google-openi-rsna) e contaminariam o teste da opção (a); as bases pediátricas públicas são raras (Kermany e VinDr-PCXR já usados). Candidata: **BRAX** (Hospital Israelita Albert Einstein, São Paulo; 40.967 imagens; rótulo "Pneumonia" por NLP de laudos em português, 1 / 0 / −1; idade em faixas de 5 anos; acesso credenciado no PhysioNet). Falta saber se há crianças em número suficiente (D5C.2)
- [x] 5C.1a′ Bases alternativas ao BRAX (o discente não tem semanas para o credenciamento): nenhuma base aberta é pediátrica, de outro hospital, fora do pré-treino da TorchXRayVision e de acesso imediato. As crianças do RSNA (1.276, já no disco, rótulos de radiologistas) medem um hospital novo, mas só são limpas se o vencedor da 5C.2 não for da TorchXRayVision. PERCH e conjunto da OMS só por pedido (NOTAS §2.55; D5C.5 decidida pelo discente em 2026-12-05)
- [ ] 5C.1b Acesso ao BRAX (discente: CITI, credenciamento, termo de uso) e conferência só da planilha `master_spreadsheet.csv`: crianças por faixa, incidência, pneumonia (1, 0, −1), pacientes, fabricante; sem abrir imagens nem rodar modelos
- [ ] 5C.1c Pré-registro do teste final na combinação escolhida pelo discente (D5C.5): (1) principal, hospital novo: receita vencedora treinada **só no Kermany** (sentido K→V), lida uma vez no teste do VinDr, com a ressalva de que esse teste já foi lido na 5.9d e na 5.9e por outros modelos; (2) modelo final (Kermany + VinDr) no mesmo teste, como adaptação local; (3) crianças do RSNA só descritivas (contaminação pelo pré-treino); (4) BRAX como confirmação, se o acesso sair a tempo. Critérios e regra de substituição na ferramenta fixados antes de qualquer leitura
- [ ] 5C.2 Candidatos escolhidos só na validação do VinDr: (a) rede pré-treinada em radiografias de tórax de vários hospitais (TorchXRayVision, Cohen et al. 2022), sem e com ajuste fino; (b) recorte do campo pulmonar antes da rede (opção 2 da D5.75); (c) aumentação que imita outros aparelhos (contraste, gama, ruído, nitidez, enquadramento; Gulrajani & Lopez-Paz 2021); (d) treino com Kermany + VinDr; avaliação deixando um hospital de fora. Pausa de ~10 min entre treinos pesados (iniciada a pedido do discente enquanto o acesso ao BRAX não sai: opção (B) do gate da 5C.1a). Protocolo em `src/tcc_diag/vision/hospital_shift.py` (D5C.4):
  - [x] 5C.2a Preparação: TorchXRayVision 1.5.7 instalada pelo `uv` (só 1 pacote novo; torch 2.11.0+cu128 intacto); peso `densenet121-res224-all` baixado para `models/pretrained/torchxrayvision/` (fora do git) com SHA-256 registrado (D5C.3); adaptador `src/tcc_diag/vision/cxr_pretrained.py` (`XrvZeroShot`, `XrvNet`, arquitetura `txrv_densenet121` em `build_model`); conjuntos da avaliação deixando um hospital de fora (K→V e V→K, só validações); `scripts/run_5c2.py --fase fumaca` em 200 imagens do **treino** do Kermany: entrada igual à da biblioteca (correlação 0,9987), AUC sem treino 0,751, ajuste fino cabe na GPU (2,2 GB, 0,58 s por lote de 32); 590 testes (7 novos), `ruff` limpo
  - [x] 5C.2b Rede: Z (TorchXRayVision sem treino) < L (sonda linear) < R (EfficientNet-B0 do ImageNet, receita atual, já treinada) < F (TorchXRayVision com ajuste fino; 6 treinos); critérios congelados em `reports/metrics/5c2_criterios.json` (17:06:49, antes do primeiro treino às 17:07:02). Nota (média das AUCs no hospital de fora): Z 0,627; **L 0,816 (escolhido)**; R 0,722; F 0,812 (equivalente, mais complexo). Resumo em `reports/metrics/5c2b_rede_resumo.json`; margens por imagem em `data/interim/` (fora do git) (D5C.6)
  - [x] 5C.2c Recorte do campo pulmonar em L: PSPNet da TorchXRayVision (`pspnet_chestxray_best_model_4.pth`, SHA-256 registrado), `src/tcc_diag/vision/lung_crop.py`, fases `recorte_*` de `scripts/run_5c2.py`. Regras congeladas antes de segmentar (`5c2c_criterios.json`, 02:30:00); controle aprovado (plausíveis: treino do Kermany 99,0%, treino do VinDr 96,1%). O quadrado pré-registrado (Lc) quase não recortava (lado mediano 251 de 256 px no Kermany); adendo congelado antes de qualquer AUC com recorte acrescentou a caixa justa (Lj) (D5C.7). Nota: L 0,816; Lc 0,803; **Lj 0,842 (escolhido)**, diferença para L 0,025 com IC encostando no zero (D5C.8). Resumo em `reports/metrics/5c2c_recorte_resumo.json`; estatísticas por imagem em `data/interim/` (fora do git); 600 testes (8 novos)
  - [ ] 5C.2d Aumentação que imita outros aparelhos no vencedor (se for treinável). Lj só treina a regressão logística, com a rede congelada; decidir no gate da 5C.2c se a 5C.2d se aplica, por exemplo com traços de cópias aumentadas no treino, ou se é pulada
  - [ ] 5C.2e Receita vencedora treinada com Kermany + VinDr; limiar na validação
- [ ] 5C.3 Leitura única na terceira base; Grad-CAM × lesões quando houver caixas; detector de domínio (7.8b, blocos intermediários) refeito para o modelo escolhido; decisão pela regra pré-registrada
- [ ] 5C.4 Consolidação: notas, *model card*, decisão sobre a ferramenta

### Fase 8 — Consolidação científica
- [ ] 8.1 `14_consolidacao_resultados_tcc.ipynb` — tabelas finais (CSV/LaTeX) com IC
- [ ] 8.2 Figuras 300 dpi padronizadas
- [ ] 8.3 README de reprodutibilidade + limitações e ameaças à validade

### Caminho até o produto (trabalho futuro, fora do escopo do TCC; pedido do discente em 2026-12-04, D5C.1)
O que separa a ferramenta de um produto utilizável não é código: são dados, validação clínica, regulação e operação. Base para o capítulo de trabalhos futuros (NOTAS §2.52).
1. **Dados:** radiografias de muitos hospitais, aparelhos e populações, incluindo brasileiros; rótulos de laudos revisados por mais de um radiologista; casos difíceis; acordos com hospitais, comitê de ética e LGPD.
2. **Modelo e validação técnica:** treino em várias bases, a partir de redes pré-treinadas em radiografias (Fase 5C); validação externa em vários hospitais que não entraram no treino; desempenho por subgrupo (idade, sexo, aparelho, incidência); detector de domínio e calibração conferidos em cada hospital.
3. **Validação clínica:** uso pretendido em uma frase; estudo com leitores (médicos com e sem a ferramenta); estudo prospectivo com desfechos clínicos, não só AUC.
4. **Regulação no Brasil:** software com finalidade diagnóstica é dispositivo médico (SaMD; ANVISA, RDC 657/2022, específica, e RDC 751/2022, geral; texto em revisão para IA na agenda regulatória 2024–2025); sistema de qualidade (ISO 13485), ciclo de vida do software (IEC 62304), gestão de risco (ISO 14971), usabilidade (IEC 62366); empresa legalmente responsável. Classe de risco e exigências a confirmar com especialista regulatório.
5. **Integração e operação:** receber imagens do PACS (DICOM) e devolver o resultado ao prontuário (HL7/FHIR); validação local antes de cada implantação (7.8c); monitoramento contínuo (proporção de positivos, fração fora do domínio, desempenho) e retirada se degradar; segurança da informação, auditoria e suporte.
- **Já feito em escala acadêmica:** uso pretendido e limites declarados, *model cards*, artefatos com hash, validação externa, pré-registros, detector de domínio, alertas, testes automatizados e interface que evita confiança indevida (Abgrall et al. 2024, Tabela 1).

---

## Metas de métricas

| Módulo | Métrica | Meta | Referência da literatura |
|---|---|---|---|
| Visão (teste oficial Kermany, 624) | ROC-AUC | ≥ 0,95 | Kermany 2018: 0,968 · **obtido (5.4): 0,974 ✓** |
| | Sensibilidade | ≥ 0,95 | Kermany 2018: 93,2% · **obtido: 0,992 ✓** |
| | Acurácia | ≥ 0,90 | Kermany 2018: 92,8% · **obtido: 0,888 ✗** (mudança de coorte, T29/T33); com adaptação local (5.9b, metade B): **0,936 ✓** |
| | Especificidade | ≥ 0,80 (mínimo) | Kermany 2018: 90,1%; ResNet-50 puro (Sebastian): 65,4% · **obtido: 0,714 ✗** (atalho geométrico, T29); com adaptação local (5.9b): **0,855 ✓** (IC 0,788–0,916) |
| Visão (RSNA externo) | ROC-AUC | relatar (queda esperada) | Kundu 2021 (CV no RSNA): 0,87, não comparável (auditoria 5.6) · **obtido (5.6): zero-shot 0,922 (0,86 por incidência); ajuste fino 0,980 (0,967 sem vazamento, 5.9a); módulo adulto no teste novo (5.9c): 0,976** |
| Tabular (CV aninhada) | ROC-AUC | ≥ 0,88 | — |
| | Acurácia | 0,83–0,87 | Detrano 1989: 77–81%; Ahmadian 2025 (CV): 86,2% |
| | MCC | ≥ 0,65 | — |
| XAI | Aditividade SHAP | erro < 1e-6 | Lundberg & Lee 2017 |
| | Estabilidade ranking SHAP entre folds | Spearman ρ ≥ 0,8 | — |
| | Estabilidade LIME (Jaccard top-5, 10 seeds) | ≥ 0,7 | Atingida na 3.4: 0,94 (99,7% dos pacientes ≥ 0,7) |
| | Grad-CAM randomização | mapa deve mudar | Adebayo et al. 2018 · **aprovado na 5.5 (Spearman final ≤ 0,003)** |
| App | Entradas inválidas tratadas | 100% sem travar | — |
| | Latência por raio-X + Grad-CAM | < 2 s GPU / < 5 s CPU | — |

> ⚠ Valores tabulares > 0,95 de acurácia indicam provável vazamento — investigar antes de comemorar.

---

## Notebooks previstos

| # | Notebook | Fase | Status |
|---|---|---|---|
| 00 | `00_ambiente_e_integridade.ipynb` | 0 | ⬜ |
| 01 | `01_tab_eda_clinica.ipynb` | 1 | ✅ |
| 02 | `02_tab_preprocessamento_pipeline.ipynb` | 1 | ✅ |
| 03 | `03_tab_modelagem_cv_aninhada.ipynb` | 2 | ✅ |
| 03b | `03b_tab_modelos_cv_aninhada.ipynb` | 2 | ✅ |
| 04 | `04_tab_comparacao_campeao.ipynb` | 2 | ✅ |
| 04a | `04a_tab_overfitting_calibracao.ipynb` | 2 | ✅ |
| 04c | `04c_tab_modelo_final.ipynb` | 2 | ✅ |
| 04d | `04d_tab_modelo_reduzido.ipynb` | 2 | ✅ |
| 04e | `04e_tab_vies_variancia.ipynb` | 2 | ✅ |
| 05 | `05_tab_xai_shap.ipynb` | 3 | ✅ |
| 05b | `05b_tab_xai_shap_modelos.ipynb` | 3 | ✅ |
| 05c | `05c_tab_xai_casos.ipynb` | 3 | ✅ |
| 06 | `06_tab_xai_lime_concordancia.ipynb` | 3 | ✅ |
| 06b | `06b_tab_interpretacao_clinica.ipynb` | 3 | ✅ |
| 07 | `07_img_inspecao_datasets.ipynb` | 4 | ✅ |
| 07b | `07b_img_divisoes.ipynb` | 4 | ✅ |
| 08 | `08_img_preprocessamento_contraste.ipynb` | 4 | ✅ |
| 08b | `08b_img_dataloader.ipynb` | 4 | ✅ |
| 09 | `09_img_treino_loop.ipynb` | 5 | ✅ |
| 09b | `09b_img_ablacao.ipynb` | 5 | ✅ |
| 10 | `10_img_transfer_learning_principal.ipynb` | 5 | ✅ |
| 11 | `11_img_avaliacao_clinica.ipynb` | 5 | ✅ |
| 11b | `11b_img_remediacao_proporcao.ipynb` | 5 | ✅ |
| 11c | `11c_img_remediacao_faixas.ipynb` | 5 | ✅ |
| 12 | `12_img_gradcam.ipynb` | 5 | ✅ |
| 04b | `04b_tab_replicacao_vazamento.ipynb` | 2 | ✅ |
| 13 | `13_img_validacao_externa_rsna.ipynb` | 5 | ✅ |
| 13b | `13b_img_replicacao_vazamento.ipynb` | 5 | ✅ |
| 13c | `13c_img_rsna_nih_integracao.ipynb` | 5 | ✅ |
| 13d | `13d_img_adaptacao_coorte.ipynb` | 5 | ✅ |
| 13e | `13e_img_modulo_adulto.ipynb` | 5 | ✅ |
| 13f | `13f_img_vindr_pcxr_externo.ipynb` | 5 | ✅ |
| 13g | `13g_img_vindr_adaptacao.ipynb` | 5 | ✅ |
| 14 | `14_consolidacao_resultados_tcc.ipynb` | 8 | ⬜ |

---

## Registro de decisões

| Data | Decisão | Justificativa |
|---|---|---|
| 2026-11-08 | RSNA = validação externa + fine-tuning curto + validação quantitativa do Grad-CAM | Generalização pediátrico→adulto; caixas permitem medir localização (IoU) |
| 2026-11-08 | Interface: Streamlit + camada de serviço em `src/` | Só Python; exibe imagens/SHAP/Grad-CAM; serviços testáveis |
| 2026-11-08 | Treino local (RTX 3050 4 GB) com Kaggle Notebooks como reserva | Velocidade similar à T4 grátis; dados em SSD; confirmar no benchmark 0.6 |
| 2026-11-08 | uv + Python 3.12 | Wheels maduras; mesma versão do Colab/Kaggle; `uv.lock` reprodutível |
| 2026-11-08 | Split agrupado por paciente; teste oficial Kermany intocado | Literatura com vazamento (Salehi 2021, Kermany 2018 p13, Sebastian 2025) |
| 2026-11-08 | Só `processed.cleveland.data` (303); nunca o heart.csv do Kaggle (1025) | ~723 duplicatas inflam resultados (Upadhyayula 2025) |
| 2026-11-08 | CV aninhada repetida (3×10 / 5) + LR e Dummy como baselines | Kuhn & Johnson p.70, 78, 500; Detrano 1989 |
| 2026-11-08 | Sem flip horizontal/vertical na augmentation | Inverteria lateralidade cardíaca; Shorten 2019 p7–9 |
| 2026-11-10 | Commits e pushes feitos pelo discente (assistente apenas fornece os comandos) | Controle total do histórico do repositório |
| 2026-11-25 | Grupos de paciente no split = ID do nome do arquivo ∪ duplicatas exatas (SHA-256) | Duplicata com IDs diferentes encontrada (NORMAL2-IM-0095/0096) |
| 2026-11-26 | Treino local confirmado; batch 32 nas 3 redes; AMP fp16; SEM channels_last; teto de 95% da VRAM | Benchmark: ≤4 h de GPU no protocolo; channels_last 9× mais lento; Sysmem Fallback do Windows |
| 2026-11-26 | RSNA: só as imagens de treino rotuladas; métricas estratificadas por AP/PA | Teste da competição sem rótulo; AP 38,3% × PA 9,3% positivos |
| 2026-11-27 | Cleveland: manter 303 pacientes; sem remoção de outliers; sem indicador de ausência; imputação dentro do fold | EDA 1.1: valores plausíveis (Kuhn p.33–34); Fisher p=0,69; indicador seria NZV (Kuhn p.44–45) |
| 2026-11-27 | Manter as 13 variáveis; sem seleção univariada | Viés de seleção (Ambroise & McLachlan; Kuhn p.500); sem NZV; máx. ρ = 0,59 |
| 2026-11-27 | cp/restecg/slope/thal nominais (one-hot nos lineares); restecg=1 (n=4) mantido + sensibilidade agrupando | slope não monotônico; nível raro |
| 2026-11-27 | Métricas tabulares estratificadas por sexo | Prevalência 25,8% F × 55,3% M (TRIPOD+AI) |
| 2026-11-27 | ruff: notebooks isentos de E501/E731 | Legibilidade das células; `src/` segue regras completas |
| 2026-11-28 | Incluir experimentos de **replicação do vazamento** (etapas 2.6 e 5.7) | Quantifica quanto dos números da literatura vem de vazamento; converte "nossos números são menores" em resultado publicável. Aprovado pelo discente |
| 2026-11-28 | Pipelines de pré-processamento em `src/tcc_diag/tabular/preprocessing.py` já na Fase 1 (desvio do Estágio A) | Reuso sem cópia nos notebooks 03–06 e na interface; evita *training-serving skew* (Sculley p.5) |
| 2026-11-28 | 4 famílias: linear (padronização/YJ + one-hot), rf (one-hot), gbm (NaN nativo + one-hot), catboost (categorias nativas) | Kuhn p.42, 400; Chen & Guestrin §3.4; Prokhorenkova §3.2 |
| 2026-11-28 | Yeo-Johnson × padronização = hiperparâmetro da CV interna (LR/SVM) | Efeito empírico; Kuhn p.32 |
| 2026-11-28 | CatBoost: proposta `one_hot_max_size=4`; `boosting_type` decidido na 2.2 | TS custam ~10–15 h na CV aninhada sem ganho de AUC; TS são para alta cardinalidade (Prokhorenkova §3.1) |
| 2026-11-28 | Sentinela de rótulos embaralhados + controle positivo em toda avaliação nova | Kuhn p.500; Ojala & Garriga 2010 |
| 2026-11-28 | Folds externos fixos (RepeatedStratifiedKFold 10×3, seed 42) em `data/interim/splits/heart_outer_folds.csv` + SHA-256 | Mesmas reamostras para todos os modelos (Kuhn p.79) |
| 2026-11-28 | Laço interno 5-fold com semente por fold externo; Optuna/TPE 50 tentativas maximizando AUC | Kuhn p.78 (viés de otimização); 50 tentativas suficientes (ganho < 0,005 após a 30ª) |
| 2026-11-28 | LR: C log [1e-3, 1e2], L1/L2 via `l1_ratio` (sklearn 1.9), padronização × Yeo-Johnson | `penalty` obsoleto no sklearn 1.9; D1.13 |
| 2026-11-28 | Relato: média ± dp em 30 folds + IC95% corrigido (Nadeau–Bengio) + AUC agregada por repetição; limiar 0,5 provisório | Folds dependentes; limiar escolhido na 2.4 |
| 2026-11-28 | Sentinela da CV aninhada (10 permutações × 10 folds) repetida para cada modelo da 2.2 | D1.16; controle positivo do laço externo |
| 2026-11-28 | Notebook 03b separado para a 2.2; cálculo pesado em `scripts/run_tab_nested_cv.py` com cache validado (hash dos folds + assinatura do código + protocolo) | Notebook 03 aprovado fica intocado; ~2 h de CPU não cabem num "Run All"; interrupção perde só um modelo |
| 2026-11-28 | Ampliar faixa quando ≥ 1/3 dos folds encostam num limite não natural: RF `mtry` 1–22; CatBoost `depth` 1–6, lr 0,003–0,3 | 1ª rodada: mtry=2 em 21/30, depth=2 em 15/30; AUC inalterada após ampliar |
| 2026-11-28 | CatBoost `boosting_type="Plain"` | Ordered: ΔAUC −0,002 [−0,009; 0,005], 12× mais caro (Prokhorenkova p.8 testado) |
| 2026-11-28 | SVM via `CalibratedClassifierCV(SVC, ensemble=False)` | `SVC(probability=True)` obsoleto no scikit-learn 1.9 |
| 2026-11-28 | Sentinela por modelo: 5 permutações × 10 folds × 20 tentativas | Custo (RF ~2 h com 10 × 50); detecção de vazamento não depende das tentativas |
| 2026-11-28 | Alsabhan 2025 deixa de ser comparação direta | Usa a junção dos 4 centros (p. 3), não o Cleveland-303; nota de correção no notebook 03 |
| 2026-11-28 | **Campeão tabular = Regressão Logística** | Maior AUC média e modelo mais simples (regra de 1 EP, Kuhn p.75); nenhum modelo supera a LR (t corrigido, Holm p = 1; P(modelo melhor) ≤ 0,06) |
| 2026-11-28 | ROPE ±0,01 (AUC e Brier); bateria estatística padrão = t corrigido + Holm e t bayesiano correlacionado (principais), Friedman/Nemenyi (descritivo), DeLong (complementar) | Folds dependentes; "não significativo" ≠ "equivalente" (Benavoli 2017) |
| 2026-11-28 | Modelo de árvore de referência da Fase 3 = CatBoost | AUC 2º posto, Brier equivalente à LR; RF com Brier pior (P = 0,96) |
| 2026-11-28 | Etapa 2.3 em `04_tab_comparacao_campeao.ipynb` e 2.4 em `04a_…` (antes previstas juntas no 04) | Notebooks aprovados ficam intocados (atomicidade) |
| 2026-11-28 | Recalibração logística com intercepto por sexo (Platt + sexo), aninhada | L2 encolhe o coef. de `sex` → risco feminino superestimado (CITL −0,53); corrigido para 0,04 sem perder AUC |
| 2026-11-28 | Limiar binário de referência = 0,5 na probabilidade calibrada | Youden não melhora (MCC 0,678 × 0,695); derivação post hoc acrescenta ruído (Kuhn p.425) |
| 2026-11-28 | Interface com 3 faixas (zona equívoca): baixo risco (sens ≥ 0,95) / indeterminado / alto risco (esp ≥ 0,90) | Kuhn p.254; LR: 23% indeterminados, VPN 0,93, VPP 0,88, só 6,4% dos doentes em "baixo risco" |
| 2026-11-28 | Calibração por subgrupo (sexo) obrigatória em toda avaliação de calibração | Calibração geral aparentemente perfeita escondia o erro por sexo |
| 2026-11-28 | Artefato cardíaco final por script, com manifesto (SHA-256, versões, desempenho esperado), predições de referência versionadas e model card (Abgrall Tab. 1) | Reprodutibilidade (Sculley p.8); retreino reproduz até 1e-12 |
| 2026-11-28 | `ca` e `thal` obrigatórios no modelo completo; proibida a imputação silenciosa | A moda (`ca` = 0, `thal` normal) = valores de paciente saudável → risco subestimado (CITL +1,18; doentes em "baixo risco" 5% → 20%) |
| 2026-11-28 | Nova etapa 2.5b: modelo reduzido sem `ca`/`thal`/`slope` | Pacientes sem fluoroscopia/cintilografia; mesmo protocolo aninhado |
| 2026-11-28 | Hungria/VA/Suíça tratados como teste de estresse, não validação externa | `ca`/`thal` ausentes em 83–99%; populações de espectro diferente |
| 2026-11-28 | Sem holdout fixo no tabular; CV aninhada = treino/validação/teste repetido 30× | Holdout único de 61 pacientes: AUC 0,81–0,99 conforme o sorteio (Kuhn p.67; Hawkins 2003); nas imagens (n grande) o teste fixo é mantido |
| 2026-11-28 | Ótimo viés-variância do campeão confirmado | Curva de validação e decomposição: C escolhido no vale do Brier; variância da LR = 0,8% do erro (metade da dos boostings) |
| 2026-11-28 | Modelo reduzido exclui só `ca` e `thal`; `slope` mantido (desvio do plano, que previa excluir `slope`) | `slope` vem do mesmo teste ergométrico que `oldpeak`/`exang`/`thalach` (Detrano p.305; `heart-disease.names` atr. 41) |
| 2026-11-28 | Regra da interface: `ca` e `thal` presentes → modelo completo; caso contrário → reduzido (com aviso) | Reduzido calibrado (CITL 0,00) e com 6% dos doentes em "baixo risco", contra 20% da imputação |
| 2026-11-28 | Artefato do completo regenerado pelo script generalizado: SHA-256 novo, predições idênticas | O objeto passou a guardar `features` (variáveis exigidas); hiperparâmetros, limiares e `golden_predictions.csv` inalterados |
| 2026-11-28 | Replicação do vazamento com modelos padrão (LR, RF, XGBoost), 30 sementes (200 no split único), Δ pareado | Isola o protocolo: só o passo com vazamento muda |
| 2026-11-28 | `heart.csv` do Kaggle = Cleveland (302 únicos) duplicado ~3,4×, códigos embaralhados e alvo invertido; usado só para replicar | Verificação linha a linha (teste automático) |
| 2026-11-28 | Alsabhan 2025: origem dos dados incerta (teste de 204 sugere o Kaggle; RF 0,878 incompatível com duplicatas); fora das comparações diretas | Revisa a correção da etapa 2.2 |
| 2026-11-28 | Dependência nova: `imbalanced-learn` (SMOTENC) | Necessária para replicar o SMOTE da literatura (2.6b) |
| 2026-11-28 | SHAP da LR na saída recalibrada (o número exibido), Linear SHAP exato; a contribuição do sexo inclui o termo de recalibração | Explica exatamente o que o usuário vê (reconstrução da probabilidade com erro de 2e-16) |
| 2026-11-28 | CatBoost: TreeSHAP interventional com o treino como referência; path-dependent só para interações | Lundberg 2020 p.59; Molnar `shap.qmd` l.149–159 |
| 2026-11-28 | Interpretar só o grupo do topo e as direções, não a ordem fina das intermediárias; SHAP = descrição do modelo, não causa | Estabilidade (ρ mín. 0,64–0,67); Carriero 2025 p.2–3; Cinà 2022 p.7 |
| 2026-11-29 | SVM e RF explicados por permutação; TreeSHAP interventional do `shap` 0.54 descartado na RF | Erro sistemático de soma com o scikit-learn 1.9 (cresce com menos árvores); a permutação fecha a soma e reproduz o SHAP exato na LR |
| 2026-11-29 | Interface mostra as 3 maiores contribuições (valor e sinal), sem eleger "o" fator principal | Top-1 coincide entre modelos em só 63–73% dos pacientes; o top-3 e as direções são robustos |
| 2026-11-29 | Estudos de caso escolhidos por regra a priori e explicados fora-da-amostra (modelo do próprio fold) | A probabilidade explicada é a mesma das métricas aninhadas (diferença 1e-16) |
| 2026-11-29 | Interface: a faixa de baixo risco "não exclui doença leve (1 vaso)"; com o modelo reduzido, avisar e sugerir os exames | Os 8 FN aninhados têm todos doença de 1 vaso e cintilografia normal |
| 2026-11-29 | LIME fora da tela do paciente; SHAP é a única explicação local da interface (desvio do plano, que previa SHAP + LIME) | O LIME padrão é quase global (tamanho efetivo 99% de N), aponta "vasos" como principal em 79% dos pacientes e concorda com o SHAP no top-1 em só 42% |
| 2026-11-29 | LIME mantido como validação cruzada (artigo e "Sobre os Modelos"); todo resultado traz versão, discretização, largura, N, seeds e fidelidade | Direção concordante em 100%; ranking global ρ 0,94; com N = 1000 a estabilidade cai para 0,86 |
| 2026-11-29 | Interface sem simulação "e se"; contribuições rotuladas como descrição do modelo na população encaminhada | Idade com sinal condicional negativo, paradoxo da dor assintomática; desfecho diagnóstico (Carriero 2025 p.2–3) |
| 2026-11-29 | `ca` mantida numérica no modelo final; extrapolação em 3 vasos registrada como limitação (T21) | Probabilidade aninhada dentro do IC em todas as categorias; trocar a especificação agora seria escolher olhando a avaliação |
| 2026-11-29 | Paginação de Detrano 1989 corrigida em 22 trechos (p. 304 = 1ª página; exames p. 305; Tabela I p. 306; resultados p. 307; Fig. 2 p. 308) | Conferência com o PDF na etapa 3.5; assinaturas dos caches inalteradas |
| 2026-11-29 | Kermany: cache 256×256 por interpolação de área (PNG sem perdas) para atenuar o atalho de compressão; sem recompressão | No treino, normais em JPEG ~q95 e pneumonias ~q75; no teste, ambas ~q75; sonda de metadados: AUC 1,00 no treino × 0,38 no teste; a redução derruba a assinatura (normais desenvolvimento × teste 0,985 → 0,667) |
| 2026-11-29 | Kermany: teste oficial intocado; desenvolvimento redividido por paciente (StratifiedGroupKFold 7; validação 747) | A divisão por imagem põe 56% do teste com o paciente no treino |
| 2026-11-29 | RSNA: tarefa principal opacidade × normal; 60/10/30 por classe × incidência; ajuste fino só no subconjunto equilibrado por incidência | A incidência sozinha dá AUC 0,795 na tarefa principal |
| 2026-11-29 | Augmentation sem espelhamento; pesos de classe na perda; 4 workers | Lateralidade clínica (mais opacidades no pulmão direito); leitura ≥ 2,2× a GPU |
| 2026-11-29 | Avaliação única pré-registrada no teste: temperatura, limiares e protocolo congelados com data e hora antes da leitura; limiar principal = margem 0; IC por bootstrap de pacientes | Kuhn p.425 / Ewald 2006 (limiar *post hoc* exagera o desempenho); 624 imagens de 427 pacientes |
| 2026-11-29 | Resultado no teste relatado sem ajuste: AUC 0,974, sens 0,992, esp 0,714 (meta não atingida); arquitetura de referência mantida, embora a ResNet-50 tenha AUC maior no teste (Δ 0,008) | Trocar agora = escolher pelo teste; decisões no limiar 0 iguais (McNemar) |
| 2026-11-29 | Atalho geométrico (proporção da imagem) como causa principal da especificidade baixa; compressão neutralizada pelo cache | Intervenções na validação + estratificação no teste (T29) |
| 2026-11-29 | Ferramenta usará o ensemble de 3 sementes, com o desacordo entre elas como aviso | Erro de 47% com desacordo × 9% com acordo |
| 2026-11-29 | 5.4b: remediação por estiramento anisotrópico (2 braços × 3 sementes) com critérios C1–C5 pré-registrados antes dos treinos | Goodfellow 2016 §7.4; Shorten & Khoshgoftaar 2019 p. 7; aceitação sem o teste já consultado |
| 2026-11-29 | Nenhum braço aprovado (C1 0,870/0,881 < 0,90): referência da 5.3 mantida, teste do Kermany não relido; efeito parcial registrado | Regra pré-registrada; o limite não é rediscutido depois do resultado |
| 2026-11-30 | 5.6: RSNA com pré-registro e leitura única; zero-shot das 21 redes, ajuste fino 3 arquiteturas × 3 sementes (de Kermany) + EfficientNet-B0 × 3 (só ImageNet); AUC dentro de AP/PA | Primeira evidência independente; confundidor de incidência (T12) |
| 2026-11-30 | 5.9a: dados da página da RSNA (mapeamento para o NIH, anotações adjudicadas) integrados; divisão v2 por paciente real; teste novo de 3.000 imagens; teste antigo vira dado de seleção | Resolve T11 e T32; pedido do discente |
| 2026-11-30 | 5.9b: módulo pediátrico da ferramenta passa a `coorte_54c` (metade A do teste oficial + augmentation da 5.4c), escolhido pelo RSNA de seleção e aprovado nas 4 metas em B; resultado principal do artigo continua o da 5.4 | Regra pré-registrada; especificidade baixa era viés de domínio (T34) |
| 2026-11-30 | Dois módulos de raio-X (pediátrico e adulto, roteados pela idade) confirmados pelo discente (D5.70); roteiro de obtenção dos datasets VinDr registrado (NOTAS §2.35) | Nenhum modelo funcionou nas duas populações; cada módulo validado só na própria; VinDr-PCXR seria o teste pediátrico externo que falta |
| 2026-11-30 | Termo de uso do VinDr-PCXR assinado pelo discente (https://physionet.org/sign-dua/vindr-pcxr/1.0.0/); rótulos conferidos (teste: 170 pneumonias, 907 sem achados, leitura única); só o teste será baixado agora; pasta `data/raw/vindr-pcxr/` | Teste pediátrico externo da 5.9d; o treino fica para depois da leitura do teste; item 7 do termo exige código aberto |
| 2026-12-04 | D7.24: cada alerta dos serviços chega à interface com nível ("alerta" = limite de validade ou erro demonstrado; "atencao" = desacordo, extrapolação, modelo reduzido, qualidade da imagem) e título curto, definidos em `texts.WARNING_META` e reconhecidos pelo modelo de texto de origem; teste impede aviso sem classificação | Hierarquia visual do princípio 1 sem adivinhar pelo texto na interface; fonte única (Sculley et al. 2015, p. 5) |
| 2026-12-04 | D7.25: a pré-visualização do arquivo (`/api/raio-x/arquivo`) devolvia erro 500 para arquivo ilegível ou vazio: o tratador só pegava a subclasse do serviço; agora pega a classe-base da leitura (422 em português) | Achado ao ligar a interface; teste de regressão |
| 2026-12-04 | D7.26: `web/dist` não é versionado por enquanto (gerado com `npm ci && npm run build`); sem ele, a API mostra uma página com as instruções; a forma de entrega (dist pronto ou compilação local) fica para o empacotamento da 7.11 | Evita artefato gerado no git antes de decidir o pacote; nenhum clone fica com um 404 mudo |
| 2026-12-04 | D7.27: regras de interação: o título do resultado recebe o foco ao aparecer e o resultado é anunciado ao leitor de tela; resultado cardíaco marcado como desatualizado quando a ficha muda; idade do DICOM só entra com confirmação; exemplos pelo endereço (`?exemplo=R02`) | Leitura não visual do resultado (WCAG 4.1.3); evita ler um resultado que não corresponde à ficha; prevenção de erro (princípio 4) |
| 2026-12-04 | D7.28: detector de domínio de aplicabilidade (7.8b): Mahalanobis até a classe mais próxima nas características da penúltima camada das 3 redes (médias por classe, covariância comum com Ledoit-Wolf, ajuste no treino do módulo), escore normalizado pela mediana da validação, limiar no percentil 95 da validação; critérios P1–P3 e A1–A2 pré-registrados às 09:40:21 | Kuhn & Johnson §20.5, pp. 535–538; Lee et al. 2018; Ledoit & Wolf 2004 |
| 2026-12-04 | D7.29: com detector aprovado, imagem fora do domínio → resultado "inconclusivo" nos dois sentidos; a leitura da rede (texto, probabilidade, concordância, mapa) fica num painel fechado marcado "não validada"; alerta de domínio em primeiro lugar | Kuhn §20.5 (extrapolação); no VinDr, só ~60% dos positivos do pediátrico eram pneumonia (5.9d) |
| 2026-12-04 | D7.30: os dois detectores foram reprovados (P2 0,4%, AUC 0,576; P3 0,9%; A2 7,1%; P1 e A1 ok). Consequência pré-registrada aplicada: detectores só descritivos, lidos de forma estrita (escore só nos detalhes técnicos, com a nota "reprovado", **sem alerta**); todo negativo do pediátrico vira "inconclusivo: um negativo deste módulo não descarta pneumonia" | Pré-registro da 7.8b; Abgrall et al. 2024, p. 4 (aviso sem validade vira ruído) |
| 2026-12-04 | D7.31: diagnóstico exploratório: os blocos 3–4 da rede separam Kermany × VinDr (AUC 0,98; 87–89% do VinDr marcado com 3–5% do Kermany), a penúltima camada não (0,50); o tom da imagem também não (0,59). Um detector por camadas intermediárias exige novo pré-registro e conferência em imagens não usadas na escolha (teste do VinDr, adultos do RSNA): decisão do discente no gate | Lee et al. 2018 (combinação de camadas); `78b_dominio_exploratorio.json` |
| 2026-12-04 | D7.32: segunda rodada pré-registrada (13:06:52) do detector de domínio: Mahalanobis com média única na média por canal dos blocos features[3] e features[4] das 3 redes (6 termos, média das distâncias normalizadas pela validação), limiar = percentil 95 da validação, limites iguais aos da primeira rodada mais P4 (adultos do RSNA ≥ 80%). **Aprovada nos dois módulos** (P1 4,2%; P2 92,9%, AUC 0,978; P3 95,5%; P4 95,5%; A1 7,9%; A2 93,9%); instalada e decidindo: fora do domínio → inconclusivo nos dois sentidos (D7.29); dentro do domínio a regra D7.30 deixa de valer. No teste do VinDr, as pneumonias mostradas como negativo caem de 91% para 4,1%. Exploratório depois do veredito: o Kermany relido em 16 bits pela janela de percentis sai 56% marcado: o detector reconhece "diferente do treino" (hospital ou processamento), sem distinguir a causa (T39) | Lee et al. 2018; Kuhn & Johnson §20.5; `78b_criterios_dominio_r2.json`, `78b_dominio_r2_resumo.json`, `78b_dominio_r2_exploratorio.json` |
| 2026-12-04 | D5C.1: a pedido do discente, a Fase 5C é antecipada para antes da 7.8c–7.11: o que mais limita a ferramenta é o modelo (num hospital novo, 93% das radiografias pediátricas saem inconclusivas), e o resultado da 5C muda o que a interface e a validação local precisam mostrar. Registrado o caminho até o produto (dados, validação clínica, regulação, operação) como trabalho futuro | Conversa de 2026-12-04; Abgrall et al. 2024; RDC 657/2022 |
| 2026-12-04 | D5C.2: o PadChest e a parte pediátrica do NIH ChestX-ray14 ficam fora do teste final, porque entraram no pré-treino do peso "all" da TorchXRayVision (contaminariam a comparação com a opção (a)). Candidata: BRAX (Albert Einstein, São Paulo), fora desse pré-treino, com rótulo "Pneumonia"; adoção condicionada à contagem de crianças na planilha (5C.1b). Se faltarem crianças, a alternativa será pré-registrada na 5C.1c | Cohen et al. 2022 (TorchXRayVision); Reis et al. 2022 (BRAX); PhysioNet |
| 2026-12-04 | D5C.3: peso da TorchXRayVision `densenet121-res224-all` (sete bases de adultos; nenhuma é Kermany nem VinDr-PCXR). O `resnet50-res512-all` fica de fora: inclui o VinDr-CXR, do mesmo grupo de pesquisa, país e fluxo de anotação do VinDr-PCXR. A biblioteca não publica o hash do peso: fica registrado o SHA-256 do primeiro download (conferido a cada carga). O peso é um modelo inteiro serializado (*pickle*); vem do repositório oficial e fica preso ao hash | Cohen et al. 2022; `torchxrayvision.models.model_urls` |
| 2026-12-04 | D5C.4: protocolo da 5C.2. A escolha usa a avaliação deixando um hospital de fora (K→V: treina no Kermany, mede na validação do VinDr; V→K: o contrário), sem ler teste nenhum. A nota é a média das duas AUCs (média das 3 sementes em cada sentido). A regra de 1 EP favorece o mais simples, com o EP por *bootstrap* das duas validações. A escolha é em etapas, uma por gate: rede (Z < L < R < F), recorte pulmonar, aumentação, treino com Kermany + VinDr. Limiar final = o menor entre os que dão sensibilidade ≥ 0,90 em cada validação. Critérios congelados no início da 5C.2b, antes de qualquer leitura de validação | Gulrajani & Lopez-Paz 2021 (o método de escolha faz parte do algoritmo); Kuhn & Johnson 2013, p. 75 e p. 78–79 |
| 2026-12-04 | D5C.5 (proposta, aguardando o discente): teste final condicionado ao vencedor da 5C.2. Se o vencedor não usar a TorchXRayVision, o teste final são as crianças do RSNA (hospital novo, leitura única) e o teste do VinDr vira adaptação local. Se usar, o RSNA fica descritivo, por contaminação do pré-treino, e o teste final é o BRAX, se o acesso sair a tempo, ou o teste do VinDr, como limitação. PERCH e OMS pedidos por e-mail sem depender deles. A regra fica fixada na 5C.1c, antes de qualquer leitura de teste; como é condicional ao vencedor, vale mesmo se a 5C.2b terminar antes | Mapeamento de 2026-12-04 (NOTAS §2.55); D5C.2 |
| 2026-12-04 | D5C.6: vencedor da 5C.2b = **L** (sonda linear, regressão logística sobre os traços da TorchXRayVision), nota 0,816 (K→V 0,737; V→K 0,895). F empata (0,812) e é mais complexo; R, a receita atual, fica 0,094 abaixo (IC 0,063–0,126); Z fica no acaso no VinDr. As etapas seguintes partem de L | Regra de 1 EP pré-registrada (D5C.4); `5c2b_rede_resumo.json` |
| 2026-12-05 | D5C.5 decidida pelo discente ("Aprovado, pode seguir com a 5C.2c e a combinação recomendada"): o vencedor usa a TorchXRayVision, então o teste principal de hospital novo é a receita vencedora treinada só no Kermany, lida uma vez no teste do VinDr (nenhuma escolha da 5C olhou esse teste; ressalva: já foi lido na 5.9d e na 5.9e por outros modelos). O modelo final (Kermany + VinDr) é medido no mesmo teste como adaptação local. Crianças do RSNA só descritivas (o RSNA está no pré-treino); BRAX como confirmação, se sair a tempo. Detalhes e critérios na 5C.1c, antes de qualquer leitura | Gate da 5C.2b; NOTAS §2.55–§2.56 |
| 2026-12-05 | D5C.7: adendo ao pré-registro da 5C.2c, congelado às 02:57:41, depois do controle de qualidade e antes de qualquer AUC com recorte. As grades do treino mostraram que o quadrado pré-registrado quase não recorta, porque o cache já é quadrado e os pulmões são mais largos que altos. Entra o candidato Lj (caixa justa dos pulmões + 10%, reduzida para 224 × 224); ordem L < Lc < Lj, com Lj por último porque estica a imagem (T29) | `5c2c_criterios_adendo.json`; NOTAS §2.57 |
| 2026-12-05 | D5C.8: vencedor da 5C.2c = **Lj** (sonda linear com a caixa justa dos pulmões), nota 0,842 (K→V 0,759; V→K 0,924) contra 0,816 de L. A diferença é 0,025, com IC de −0,00002 a 0,050; o limiar de 1 EP (0,828) deixa L de fora. Lc (quadrado) 0,803. No hospital de origem, Lj perde um pouco (Kermany 0,989 contra 0,994). O mesmo ganho aparece só nas imagens plausíveis. A inferência da ferramenta passa a incluir a segmentação; a máscara implausível vira um sinal para a 7.8c | Regra de 1 EP (D5C.4); `5c2c_recorte_resumo.json`; T41 |
| 2026-12-04 | D7.20: identidade visual "calmo, preciso, instrumento clínico": nome provisório **Segunda Leitura** (revisão por um segundo leitor: a ferramenta é a segunda opinião, nunca a primeira), símbolo de duas leituras sobrepostas, tema escuro padrão, acento verde-azulado (matiz 195) longe do azul dos dados, do verde de sistema e do vermelho de alerta | Honestidade sobre o papel da ferramenta (Abgrall et al. 2024, p. 4); evita clichês da saúde; escuro como nas estações de visualização de imagem; o nome fica numa constante (troca barata) — **confirmar o nome no gate** |
| 2026-12-04 | D7.21: verde nunca num resultado clínico (só estado do sistema); faixas do risco cardíaco em azul · âmbar · vermelho, o mesmo código das contribuições (azul = diminui, vermelho = aumenta); nunca "0%" nem "100%" na tela ("< 1%", "> 99%") | "Baixo risco" não exclui doença de 1 vaso (D3.10) e raio-X negativo não exclui pneumonia (91% perdidas no VinDr): verde daria segurança indevida; a beta mostrava "100%" no R02. Na 7.8, os resultados esperados de `casos_teste/` passam a usar "> 99%" |
| 2026-12-04 | D7.22: tokens de cor definidos em OKLCH numa fonte única (`docs/identidade_visual/tokens.json`), com CSS e tabela de contrastes gerados por script; texto ≥ 4,5:1 (≥ 7:1 no alto contraste), componentes ≥ 3:1 (≥ 4,5:1), marcas gráficas ≥ 3:1 com rótulo em todos os temas; pares de dados com ΔE ≥ 15 (visão comum) e ≥ 8 (protanopia/deuteranopia, Machado et al. 2009), conferidos também pelo validador da D7.9 | Fonte única (Sculley et al. 2015, p. 5); números do manual nunca divergem; a primeira paleta clara reprovou no daltonismo (âmbar × vermelho, ΔE 2,6) e foi corrigida pela luminosidade |
| 2026-12-04 | D7.23: IBM Plex Sans (interface), IBM Plex Mono (códigos) e Atkinson Hyperlegible Next (fonte facilitada), embutidas (subconjunto latino, OFL 1.1); ícones Lucide (ISC) | Legíveis, com números tabulares e acentos completos; funcionam sem internet; Segoe UI como reserva |
| 2026-12-03 | D7.15: interface web com React + TypeScript + Vite (primitivas acessíveis Radix UI, Tailwind com variáveis CSS para os temas, fontes e ícones embutidos; testes com Vitest, Testing Library, axe e Playwright) sobre uma API FastAPI local que serve também a interface pronta | Mesmo Python dos serviços (sem reescrever lógica; Pydantic → OpenAPI); ecossistema maduro de acessibilidade; roda sem internet num navegador comum. Descartados: Next.js (renderização no servidor desnecessária), Electron/Tauri (empacotamento pesado), manter o Streamlit (pouco controle de UX e acessibilidade) |
| 2026-12-03 | D7.19: módulos leves para a API subir rápido (`tabular.labels`, `vision.input_errors`, ordem das variáveis em `schemas`); imports pesados só na carga dos modelos, em segundo plano | Sem isso, a API levava 8,4 s para responder e a interface não conseguia mostrar "carregando" (heurística 1 da beta); agora 1,8 s |
| 2026-12-03 | D7.17: personas, tarefas e jornadas da Fase 7B são hipóteses (sem pesquisa com usuários); validação no teste de usabilidade da 7.11 (5 participantes, `casos_teste/`, SUS ≥ 80) | Não há usuários disponíveis antes da interface; registrado como limite |
| 2026-12-03 | D7.18: sem telemetria nem registro de uso ou de pacientes; preferências de interface só no próprio computador | Uso local em hospital, sem login; privacidade em primeiro lugar |
| 2026-12-03 | D7.16: nova Fase 7B (interface profissional) antes da Fase 8; o Streamlit fica registrado como versão beta (prints em `docs/versao_beta_streamlit/`) | Pedido do discente: interface realmente profissional, intuitiva, acessível, com identidade visual e testes |
| 2026-12-01 | D7.14: idade do cabeçalho DICOM em número puro (formato do RSNA) lida como anos, só no caminho da interface | O aviso de idade divergente nunca disparava nos arquivos do RSNA; `parse_age` do VinDr mantido (análises congeladas) |
| 2026-12-01 | D7.10: PNG/TIFF de mais de 8 bits → janela pelos percentis 0,5–99,5 | A conversão para 8 bits saturava em branco; mesma regra das DICOMs de mais de 8 bits (D6.1) |
| 2026-12-01 | D7.11: DICOM colorido → cinza pela luminância (como JPEG/PNG); vários quadros → recusa explicada | Era recusado com mensagem técnica |
| 2026-12-01 | D7.12: mensagens de erro de imagem em português; detalhe técnico em `.detail` | Mensagens vazavam texto interno em inglês |
| 2026-12-01 | D7.13: alerta de fora do escopo quando o DICOM indica modalidade que não é radiografia ou região que não é o tórax | Tomografia era analisada como radiografia sem aviso |
| 2026-12-01 | D7.8: no pediátrico, geometria fora da faixa = nota de qualidade da imagem com a direção do atalho; alertas em destaque só para condições com erro demonstrado | Na validação o aviso disparou em 22% das pneumonias e o erro com aviso foi 0,7% × 2,5% sem; o destaque por direção só baixaria para 21,9% |
| 2026-12-01 | D7.9: contribuições em barras divergentes azul × vermelho (validadas para daltonismo); Grad-CAM em rampa de um tom (azul médio → escuro) com transparência ∝ evidência^1,5 | Rampa iniciada no azul claro criava névoa sobre o pulmão (visto ao renderizar) |
| 2026-12-01 | D6.7 decidida: pesos num *release* do GitHub na publicação (termos do RSNA lidos antes do módulo adulto) | Retreinar não reproduz os pesos; os números publicados só valem para estes arquivos |
| 2026-12-01 | D7.1: textos da interface e dos cards num só módulo (`inference/texts.py`) | A legenda do Grad-CAM dos cards da 6.2 divergia da decidida na 5.5 |
| 2026-12-01 | D7.2: aviso de fora da distribuição com a faixa das normais do treino **de cada módulo** (proporção p1–p99; bordas lisas p99 por lado); pediátrico 0,93–1,65, adulto 1,00 | 0,93–1,53 era do modelo da 5.3; aviso em 3,6%/22% (normais/pneumonias) no pediátrico e 1,8%/3,6% no adulto |
| 2026-12-01 | D7.3: dados clínicos com limite rígido (erro) e faixa do treino (aviso de extrapolação) | *Action limits* (Sculley et al. 2015, p. 7) |
| 2026-12-01 | D7.4: referência do SHAP cardíaco em JSON versionado | Explica sem os dados de treino; idêntico à Fase 3 (≤ 10⁻¹²) |
| 2026-12-01 | D7.5: Grad-CAM = média das massas não nulas; três nulas → 'nenhuma evidência localizada'; margem conferida contra o artefato | Regra da 5.5 (D5.43) |
| 2026-12-01 | D7.6: correção da D6.4 — float32 difere até 0,024 de margem entre CPU e GPU (0/96 decisões) | Medido na 7.1; a escolha continua válida |
| 2026-12-01 | D7.7: sem aviso de incidência AP; novo aviso de idade divergente do DICOM | O roteamento pela idade elimina a condição do T25 |
| 2026-12-01 | D6.8: `evaluation.val_ensemble` substitui as 3 cópias nos scripts (5.9b/c/e e export) | Base dos pontos de operação congelados; *glue code* (Sculley et al. 2015, p. 5); replay confirma as mesmas decisões |
| 2026-12-01 | D6.9: paridade notebook ↔ `src/` da Fase 5 por replay (protocolo, números, decisões) | Prova automatizada do pré-registro; diferença ≤ 10⁻¹² em todos os números |
| 2026-12-01 | D6.10: meta de cobertura de 80% em `pyproject.toml`, medida com os dados locais; rotinas que executam experimentos na GPU ficam abaixo | Executá-las exigiria GPU e horas; os resultados delas são conferidos pelo replay |
| 2026-12-01 | D6.11: `FileNotFoundError` de dado local fora do git → teste pulado (`tests/conftest.py`) | Repositório público: um clone sem dados deve ter a suíte verde (280 aprovados, 125 pulados) |
| 2026-12-01 | D6.4: inferência canônica dos módulos de raio-X em float32 | Em float16 a margem depende do tamanho do lote (até 1/32); float32 é igual na CPU e na GPU; custo medido: ΔAUC ≤ 1·10⁻⁴, 0/312 e 2/1.897 decisões trocadas; números publicados continuam os da Fase 5 |
| 2026-12-01 | D6.5: *model cards* gerados do manifesto (raio-X) e teste de hashes dos cards contra os manifestos (todos) | O card cardíaco citava o SHA-256 da 2.5 depois do novo export da 2.5b |
| 2026-12-01 | D6.6: índice `models/manifest.json` com os 4 módulos da ferramenta e `check_index` | Uma só lista do que a interface carrega, conferida contra o disco (Sculley et al. 2015, p. 8) |
| 2026-12-01 | D6.7 (pendente): distribuição dos pesos fora do git | Repositório público sem pesos não roda a ferramenta; decisão do discente (licenças do Kermany e do RSNA) |
| 2026-12-01 | D6.1: DICOM com até 8 bits → leitor do RSNA; com mais de 8 bits → LUT de modalidade + percentis 0,5–99,5 (5.9d); JPEG/PNG → leitor do Kermany | Repete o pré-processamento de cada fonte de treino; paridade bit a bit testada |
| 2026-12-01 | D6.2: `io.read_rsna` fixa o Pillow para DICOM JPEG com perdas | O `pylibjpeg` (5.9d) decodificava ±1 tom diferente do cache do treino (0/20 iguais × 20/20 com o Pillow); Δ margem do adulto ≤ 0,33, 0/300 decisões trocadas |
| 2026-12-01 | D6.3: notebooks executados não são reescritos; utilitários comuns em `report.py` e `median_params` para os notebooks novos | Notebooks são o registro dos resultados; cópias já tinham divergido |
| 2026-12-01 | D5.83: o discente mantém o `coorte_54c` como módulo pediátrico; o `kermany_vindr` entra no artigo como resultado (adaptação local parcial), não na ferramenta | Regra pré-registrada da 5.9e; trocar depois de ver o teste seria escolher no teste; o adaptado exigiria limiar por população, que a ferramenta não tem como identificar |
| 2026-12-01 | 5.9e: adaptação ao VinDr (`kermany_vindr`) parcial (AUC 0,846; esp 0,521) e mantém o Kermany (0,987); o `coorte_54c` continua na ferramenta; figuras com radiografias do VinDr fora do git | Regras pré-registradas (D5.80, D5.82) |
| 2026-11-30 | 5.9d: módulo pediátrico reprovado no teste externo do VinDr-PCXR (AUC 0,698; sens 0,088); interface e *model card* passam a declarar que ele só foi validado na população do Kermany; nenhuma correção sem novo pré-registro | Regra pré-registrada; Grad-CAM com evidência no abdome (T36) |
| 2026-11-30 | 5.9c: módulo adulto aprovado (AUC 0,976 no teste novo) e incluído na ferramenta com roteamento pela idade (< 18 pediátrico; ≥ 18 adulto) e aviso de 'outra anormalidade' | Critérios C1–C5 pré-registrados; T35 |
| 2026-11-30 | 5.7: replicação do vazamento com EfficientNet-B0 × 3 variantes × 3 sementes, hipóteses H1/H2 pré-registradas; 5.7b criada para separar vazamento de paciente e mistura de coortes (H3/H4 pré-registradas) | Kermany 2018 p. 13; Salehi 2021 p. 3, 6; a divisão por imagem confunde as duas causas |
| 2026-11-30 | Resultado relatado continua o do protocolo correto; referência e ferramenta não mudam; recomendação futura: treinar com as duas coortes do Kermany + augmentation da 5.4c e avaliar num externo novo | A inflação vem da redivisão (o vazamento de paciente vale ≈ 0,4 p.p.); o teste do RSNA não pode mais escolher modelo (T32) |
| 2026-11-30 | Referência e ferramenta mantidas apesar de T27 confirmada e das remediações melhores no RSNA; módulo de raio-X com uso pretendido pediátrico; modelo ajustado no RSNA fora da ferramenta | Trocar seria escolher pelo teste do RSNA; o teste do Kermany das remediações nunca foi lido; ajuste fino otimista (T11) e outra população |
| 2026-11-30 | 5.5: Grad-CAM sobre a margem (camadas finais, 7 × 7), funcional e conferido contra a pytorch-grad-cam; oclusão por borramento; S1 (sanidade em cascata, Spearman final ≤ 0,3) pré-registrado e bloqueante | Selvaraju 2017; Adebayo 2018; Molnar (receita, limitações, comparar métodos); Kermany 2018 p. 13 |
| 2026-11-30 | S1 aprovado; Grad-CAM vai para a interface com legenda fixa ('onde a rede encontrou evidência; não confirma diagnóstico nem motivo'); mapa nulo = 'nenhuma evidência localizada'; oclusão só em 'Sobre os Modelos' | Explicação plausível também em decisões por atalho (T31); Abgrall 2024 p. 4 (confiança indevida) |
| 2026-11-29 | 5.4c: estiramento sem preenchimento + faixas lisas aleatórias (p 0,5; 2–20%; tom aleatório); C1–C5 + C6; sem aprovados → sem nova tentativa | Shorten & Khoshgoftaar 2019 p. 15 (random erasing); limitar iterações na validação |
| 2026-11-29 | Nenhum braço da 5.4c aprovado (C1 0,725/0,679): referência da 5.3 mantida; fim das remediações; T29 parcialmente mitigável, T30 removível mas presente na referência | Regra pré-registrada; deslocamento relativo 0,36 → ~0,2 nas duas tentativas |
| 2026-11-29 | Interface (Fase 7) avisa quando a proporção ou as bordas lisas fogem da faixa das normais do treino; RSNA (5.6) traz os remediados como comparação secundária pré-registrada | T29/T30 continuam no modelo; remediados transferem melhor (0,78–0,80 × 0,75) |
| 2026-11-29 | Novo atalho de aquisição (T30): bordas lisas; o preenchimento preto do augmentation o reforça | Diagnóstico na validação (faixas cinza: esp. 0,25; borda repetida: 0,93–0,97); 40% × 7,6% de bordas laterais lisas |
| 2026-11-29 | **Arquitetura de referência: EfficientNet-B0**; as três redes seguem para o teste único (5.4) | Empate com a DenseNet-121 na validação (AUC 0,9991) e menor tamanho (4,0 M); ResNet-50 abaixo do limiar de 1 EP (Δ 0,0007); regra fixada antes dos resultados |
| 2026-11-29 | A pior AUC da EfficientNet-B0 no RSNA (0,745 × 0,78) não altera a escolha | Regra fixada antes; `ft_val` do RSNA é a validação da 5.6; reavaliação das três na 5.6 (T27) |
| 2026-11-29 | Instabilidade entre sementes levada à 5.4 (ensemble de sementes descritivo) e à interface (zona de incerteza) | 0,9–1,7% das imagens trocam de classe entre sementes, algumas com p > 0,99 (T28) |
| 2026-11-29 | Protocolo da Fase 5: rede inteira (dois estágios), **sem realce de contraste**; HE/CLAHE e linear probe descartados | Ablação 5.2: rede inteira > linear probe (ΔAUC 0,006, IC 0,003–0,010); contraste sem ganho mensurável (amplitude 0,0006 ≈ 2,4× o ruído entre sementes); regra de 1 EP (Kuhn p.75) + simplicidade |
| 2026-11-29 | Regra de escolha da ablação: 1 EP de bootstrap (monotônica) em vez de IC pareado | O IC pareado não é monotônico (teste a seco com dados sintéticos); mudança feita antes dos resultados reais |
| 2026-11-29 | Treino em dois estágios: 3 épocas só da cabeça (backbone congelado com BN em modo de avaliação) e depois a rede inteira (AdamW; backbone 1e-4, cabeça 1e-3; aquecimento + cosseno; teto 30; paciência 7 pela AUC de validação, empate pela perda) | Kermany 2018 p.13; Kundu 2021 Tab.2 e p.15; Sebastian 2025 p.14; Ennab 2025 p.4–5; Goodfellow 2016 §7.8 |
| 2026-11-29 | Cabeça Dropout(0,3) → Linear zerada nas três redes | Perda inicial exatamente ln 2; N(0; 0,01²) falhou porque a norma das características varia de 14 a 31 entre as redes |
| 2026-11-29 | O loop de treino não recebe o teste; logits de validação do melhor checkpoint salvos para limiar e temperatura (5.4) | Evita a seleção pelo teste (Kermany 2018 p.13) |
| 2026-11-25 | Conversão obrigatória para tons de cinza | 283 RGB, todas em train/PNEUMONIA: atalho potencial |
| 2026-11-25 | Arquivo vivo `NOTAS_ARTIGO.md` atualizado a cada etapa | Discente produzirá artigo após o TCC |
| 2026-11-10 | `explore/`, `data/` e pesos de modelos fora do git | PDFs com direitos autorais; dados regeneráveis por script; arquivos grandes |

## Registro de gates aprovados

| Etapa | Data | Observações |
|---|---|---|
| Plano mestre | 2026-11-09 | Aprovado pelo discente |
| 0.1 Ambiente | 2026-11-10 | 28 libs OK; RTX 3050 4 GB; teste AMP OK |
| 0.2 Estrutura/git | 2026-11-10 | 16 testes OK; repo GitHub criado (branch main) |
| 0.3 Cleveland | 2026-11-25 | 15 testes OK; bate com heart-disease.names (seções 5, 7, 10) |
| 0.4 Kermany | 2026-11-26 | 10 testes OK; 5.856 imagens; sem duplicatas treino↔teste; atalho RGB registrado |
| 0.5 RSNA | 2026-11-26 | 10 testes OK; rótulos coerentes; confundidor AP/PA; sem ID de paciente real |
| 0.6 GPU | 2026-11-27 | 9 testes OK; batch 32; ≤4 h; treino local; channels_last removido |
| 1.1 EDA clínica | 2026-11-28 | 18 asserts + 8 testes OK; amostra = Detrano Tab. I; decisões D1.1–D1.9 aprovadas |
| 1.2 Pré-processamento | 2026-11-28 | 19 asserts + 19 testes OK; sentinela ≈ 0,50; decisões D1.10–D1.16 aprovadas (CatBoost `one_hot_max_size=4`) |
| 2.1 CV aninhada | 2026-11-28 | 22 asserts + testes OK; LR AUC 0,913; decisões D2.1–D2.7 aprovadas |
| 2.5b Modelo reduzido | 2026-11-28 | 12 asserts + testes OK; reduzido sem `ca`/`thal`; regra da interface; decisões D2.29–D2.32 aprovadas |
| 2.6 Vazamento | 2026-11-28 | 6 asserts + testes OK; figura central; Kaggle = Cleveland duplicado; decisões D2.33–D2.36 aprovadas |
| 3.1 SHAP | 2026-11-29 | 8 asserts + testes OK; SHAP exato e estável; top-3 = literatura; decisões D3.1–D3.4 aprovadas |
| 3.2 Concordância | 2026-11-29 | 5 asserts + testes OK; W 0,92; top-1 local 63–73%; decisões D3.5–D3.8 aprovadas |
| 3.3 Casos | 2026-11-29 | 6 asserts + testes OK; FN = doença de 1 vaso com exames normais; decisões D3.9–D3.12 aprovadas |
| 3.4 LIME | 2026-11-29 | 8 asserts + testes OK; LIME estável mas quase global; fora da tela do paciente; decisões D3.13–D3.16 aprovadas |
| 3.5 Interpretação clínica | 2026-11-29 | 6 asserts + testes OK; idade inverte de sinal ao ajustar; paradoxo da dor assintomática; decisões D3.17–D3.20 aprovadas |
| 4.1 Inspeção de imagens | 2026-11-29 | 5 asserts + testes OK; atalho de compressão JPEG no treino do Kermany; incidência do RSNA confunde o rótulo; decisões D4.1–D4.4 delegadas e documentadas |
| 4.2 Divisões | 2026-11-29 | 15 asserts + testes OK; divisão por paciente (0 sobreposição); RSNA equilibrado por incidência; decisões D4.5–D4.10 |
| 4.3 Pré-processamento | 2026-11-29 | 5 asserts OK; cache 256 px por área reprodutível; atalho residual 0,985 → 0,667; decisões D4.11–D4.14 |
| 4.4 DataLoader | 2026-11-29 | 8 asserts + testes OK; augmentation sem espelhamento; pesos 1,94/0,67; 4 workers; decisões D4.15–D4.18 |
| 5.1 Loop de treino | 2026-11-29 | 14 asserts + 15 testes OK; perda inicial = ln 2 (cabeça zerada); decora 1 lote; reprodutível bit a bit; decisões D5.1–D5.8 |
| 5.2 Ablação | 2026-11-29 | 12 asserts + testes OK; 20 treinos; rede inteira sem realce; regra de 1 EP; dependência da incidência no RSNA (T25); decisões D5.9–D5.16 |
| 5.3 Principal | 2026-11-29 | 12 asserts + testes OK; 9 treinos; EfficientNet-B0 de referência; instabilidade entre sementes (T28); RSNA inverte a ordem (T27); decisões D5.17–D5.21 |
| 7.8b Falha visível fora do domínio | 2026-12-04 | Aprovado pelo discente ("Pode seguir com a segunda rodada pré-registrada"). Primeira rodada reprovada; regra conservadora aplicada (D7.30); exploratório D7.31; 579 testes Python e 45 da interface; prints em `docs/interface_web/prints_7_8b/` |
| 7.8b, segunda rodada (blocos 3–4) | 2026-12-04 | Aprovado pelo discente ("Sim, registre e depois siga com a Fase 5C"). Detector aprovado nos dois módulos e instalado (D7.32); T39 registrada; 583 testes Python (4 novos) e 46 da interface; prints em `docs/interface_web/prints_7_8b_r2/` |
| 5C.1a Busca da terceira base | 2026-12-04 | Aprovado pelo discente ("Pode seguir com a opção (B)"): a 5C.2 começa enquanto o acesso ao BRAX (5C.1b) não sai. PadChest e NIH pediátrico descartados (D5C.2) |
| 5C.2a Preparação da TorchXRayVision e do protocolo | 2026-12-04 | Aprovado pelo discente ("Aprovado, pode congelar os critérios e seguir com a 5C.2b") |
| 5C.2b Rede | 2026-12-05 | Aprovado pelo discente ("Aprovado, pode seguir com a 5C.2c e a combinação recomendada"): vencedor L (D5C.6) e teste final na combinação recomendada (D5C.5) |
| 5C.2c Recorte do campo pulmonar | 2026-12-05 | Aguardando o discente: vencedor Lj (D5C.8, ganho pequeno, IC encostando no zero), adendo D5C.7 e decisão sobre a 5C.2d (Lj não é treinável de ponta a ponta) |
| 7.8 Aplicação web | 2026-12-04 | 44 testes da interface + 28 Python; todas as telas renderizadas no Edge com o servidor real (escuro, claro, celular), sem erros no console; D7.24–D7.27 |
| 7.7 Identidade visual | 2026-12-04 | 21 testes; 42 pares × 4 temas acima do mínimo; daltonismo conferido por duas implementações; guia renderizado nos 4 temas; D7.20–D7.23 (nome a confirmar) |
| Fase 7 encerrada | 2026-12-03 | Encerrada como versão beta: o discente pediu a Fase 7B (interface profissional) antes da Fase 8 |
| 7.6 Arquitetura e API | 2026-12-03 | 18 testes; servidor real conferido (GPU, C01 = 38%); D7.15, D7.19 |
| 7.5 Descoberta de UX | 2026-12-03 | Documento com rastreabilidade conferida (todas as decisões citadas existem); executada por partes, a pedido do discente |
| 7.4 Versão beta registrada | 2026-12-03 | 18 prints conferidos; executada sob a autorização "organizar, planejar, executar e validar por partes" |
| 7.3 Testes da interface | 2026-12-01 | 41 testes novos (489); latência dentro das metas; D7.10–D7.13 |
| 7.2 App Streamlit | 2026-12-01 | 10 testes novos (448); D7.8–D7.9; gate da 7.1 com a decisão da proporção delegada ao assistente pela evidência |
| 7.1 Serviços | 2026-12-01 | 28 testes novos (433); D7.1–D7.7 |
| Fase 6 encerrada | 2026-12-01 | "Aprovado, podemos avançar para a etapa 7.1"; D6.7 pela recomendação |
| 6.3 Suíte de testes | 2026-12-01 | 52 testes novos (405); replay da Fase 5; cobertura 86%; D6.8–D6.11 |
| 6.2 Artefatos de raio-X | 2026-12-01 | 24 testes novos (353 na suíte); paridade 100% com a Fase 5; D6.4–D6.7 |
| 6.1 Consolidação em `src/` | 2026-12-01 | 20 testes novos (329 na suíte); paridade bit a bit em 4 fontes; D6.1–D6.3 |
| Fase 5 encerrada | 2026-12-01 | "Aprovado, mantém o coorte_54c, podemos avançar para a etapa 6.1" (D5.83) |
| 5.9e Adaptação ao VinDr-PCXR | 2026-12-01 | Executada sem novo gate, a pedido do discente; 15 verificações + 6 testes (309 na suíte); parcial; não substitui o módulo; decisões D5.77–D5.82; revisão do discente pendente |
| 5.9d Teste pediátrico externo (VinDr-PCXR) | 2026-11-30 | 7 asserts + 7 testes OK (303 na suíte); aprovado pelo discente para execução; módulo reprovado; decisões D5.71–D5.75; aguarda decisão sobre a correção |
| 5.9a–5.9c Pacientes reais, adaptação, módulo adulto | 2026-11-30 | 7 + 7 + 6 asserts + testes OK; decisões D5.57–D5.69; executada a pedido do discente; aguarda revisão |
| 5.8 Consolidação da Fase 5 | 2026-11-30 | Síntese (§2.32), auditoria de consistência e suíte completa; execução autônoma autorizada; aguarda revisão do discente |
| 5.7–5.7b Vazamento | 2026-11-30 | 10 asserts + testes OK; H1 confirmada, H2 refutada para a divisão por imagem; controle: H3 confirmada, H4 formalmente refutada; decisões D5.51–D5.56; execução autônoma autorizada |
| 5.6 RSNA | 2026-11-30 | 7 asserts + testes OK; zero-shot 0,922 (0,86 por incidência); ajuste fino 0,980; decisões D5.44–D5.50; execução autônoma autorizada |
| 5.5 Grad-CAM | 2026-11-30 | 11 asserts + testes OK; S1 aprovado; explicação plausível × decisão por atalho (T31); decisões D5.39–D5.43; aprovada pelo discente com autorização para concluir a Fase 5 de forma autônoma |
| 5.4c Remediação 2 | 2026-11-30 | 9 asserts + testes OK; nenhum braço aprovado (C1); atalho das bordas removido (C6); fim das remediações; referência da 5.3 mantida; decisões D5.34–D5.38; documentação auditada antes da 5.5 (contribuição 12 nas notas; D5.37/D5.38 levadas às etapas 5.6 e 7) |
| 5.4b Remediação 1 | 2026-11-29 | 11 asserts + testes OK; nenhum braço aprovado (C1); atalho das bordas lisas (T30); decisões D5.29–D5.33; 5.4c aprovada como próxima etapa |
| 5.4 Avaliação no teste | 2026-11-29 | 10 asserts + testes OK; avaliação única pré-registrada (AUC 0,974, esp 0,714); atalho geométrico (T29); decisões D5.22–D5.28; remediação 5.4b aprovada como próxima etapa |
| 2.5c Viés-variância | 2026-11-28 | 8 asserts + testes OK; ótimo viés-variância confirmado; sem holdout fixo no tabular; Q&A em PERGUNTAS_E_RESPOSTAS.md |
| 2.5 Modelo final | 2026-11-28 | 9 asserts + testes OK; artefato reprodutível + model card; decisões D2.24–D2.28 aprovadas (inclui a criação da 2.5b) |
| 2.4 Calibração e limiar | 2026-11-28 | 13 asserts + testes OK; Platt + sexo; limiar 0,5 calibrado; zona equívoca; decisões D2.19–D2.23 aprovadas |
| 2.3 Campeão | 2026-11-28 | 9 asserts + testes OK; campeão = LR; decisões D2.14–D2.18 aprovadas |
| 2.2 Cinco modelos | 2026-11-28 | 14 asserts + testes OK; nenhum supera a LR; decisões D2.8–D2.13 delegadas ao assistente e documentadas |

## Pendências do discente
- [x] Gerar token da API do Kaggle (necessário na etapa 0.4) — em `~/.kaggle/access_token`, testado
- [x] Aceitar as regras da competição RSNA no Kaggle (necessário na etapa 0.5) — confirmado
- [ ] (Opcional) Substituir `explore/7.../3290605.3300334.pdf` (Swire) por Amershi et al. 2019 — *Guidelines for Human-AI Interaction*
- [x] Baixar os arquivos da página do desafio da RSNA (mapeamento para o NIH, anotações adjudicadas, DICOMs) — https://www.rsna.org/rsnai/ai-image-challenge/rsna-pneumonia-detection-challenge-2018 — feito em 2026-11-30, em `data/raw/rsna_nih_2018/` (etapa 5.9a)
- [x] **VinDr-PCXR:** conta no PhysioNet e **termo de uso assinado em 2026-11-30** (*PhysioNet Restricted Health Data Use Agreement 1.5.0*, https://physionet.org/sign-dua/vindr-pcxr/1.0.0/); CSVs de rótulos baixados em `data/raw/vindr-pcxr/` (NOTAS §2.35)
- [x] **VinDr-PCXR, DICOMs do teste (1.397; 5,65 GB, SHA-256 conferido em 2026-11-30):** rodar no próprio terminal `.venv/Scripts/python.exe scripts/download_vindr_pcxr.py --user SEU_USUARIO` (pede a senha; confere o SHA-256 oficial; retoma se interromper)
- [ ] **BRAX (Fase 5C.1b):** (1) curso CITI *Data or Specimens Only Research* (https://physionet.org/about/citi-course/); (2) pedido de credenciamento em https://physionet.org/settings/credentialing/ (pede referência, por exemplo o orientador; a análise do PhysioNet pode levar dias); (3) assinar o termo em https://physionet.org/content/brax/1.1.0/ (*PhysioNet Credentialed Health Data License 1.5.0*); (4) baixar **só** `master_spreadsheet.csv` para `data/raw/brax/` (as imagens, só depois da conferência). As imagens do BRAX não vão para o git **Prazos (conferidos em 2026-12-04):** curso CITI, algumas horas (vídeos e questionários; enviar o *relatório* do curso, não o certificado); credenciamento, em geral 1 a 2 semanas pelo FAQ do PhysioNet, sem revisão expressa, com aviso de atrasos grandes publicado em 18/06/2026; a referência (o orientador) recebe um e-mail de credentialing@physionet.org e precisa responder; depois, o termo do BRAX é assinado na própria página. Estimativa total: de 1 a 4 semanas
- [ ] **Publicação:** o termo do VinDr-PCXR (item 7) exige o código associado em repositório aberto → tornar o repositório público (sem `data/`) ao publicar; citar o conjunto e o PhysioNet conforme a seção *Cite* da página
- [ ] (Opcional) **VinDr-CXR:** curso CITI (https://physionet.org/about/citi-course/), credenciamento em https://physionet.org/settings/credentialing/ e termo de uso em https://physionet.org/content/vindr-cxr/1.0.0/; **não** baixar a versão do Kaggle (sem rótulo de pneumonia)
