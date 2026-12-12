# Reprodutibilidade

Como conferir e como refazer os resultados do TCC "Ferramenta Híbrida de Auxílio ao Diagnóstico
Médico". Há três níveis, do mais rápido ao mais completo:

| nível | o que confere | precisa de | tempo |
|---|---|---|---|
| 1. Conferir | ambiente, dados (se houver), modelos, as 327 verificações gravadas e a ordem dos 21 pré-registros; 686 testes | só o repositório (dados e modelos são opcionais) | minutos (testes: ~9 min) |
| 2. Refazer o texto | as 10 tabelas e as 6 figuras finais, a partir dos resultados gravados | só o repositório | ~1 min |
| 3. Refazer tudo | cada experimento, do download dos dados à ferramenta | dados, GPU e horas de execução | horas de GPU por fase |

Os resultados de cada etapa ficam em `reports/metrics/` (resumos JSON), `reports/tables/` e
`reports/figures/`, todos versionados. As decisões e os números estão em
`PLANO_DESENVOLVIMENTO.md` (decisões D…) e `NOTAS_ARTIGO.md` (§2, por etapa; ameaças em §3 e em
[`LIMITACOES_E_AMEACAS.md`](LIMITACOES_E_AMEACAS.md)).

---

## 1. Conferir (sem repetir experimentos)

```bash
uv sync                                          # Python 3.12 e as versões do uv.lock
uv run python scripts/check_env.py               # bibliotecas e GPU
uv run python scripts/verificar_reprodutibilidade.py
uv run pytest                                    # 686 testes
```

`verificar_reprodutibilidade.py` (módulo `tcc_diag.reproducibility`) confere:

- **ambiente:** cada pacote instalado na versão travada no `uv.lock` (191 nesta máquina);
- **dados**, se estiverem na máquina: SHA-256 dos arquivos de `configs/data_manifest.json` e a
  contagem das imagens. Base ausente aparece como `--` e não reprova;
- **modelos:** pesos e manifestos com o SHA-256 gravado no índice (`models/manifest.json`);
- **resultados:** as 327 verificações gravadas por 33 notebooks e scripts (`"checks"`);
- **pré-registros:** em 21 leituras de teste, os critérios foram gravados **antes** da leitura.
  Os horários estão nos próprios resumos, e uma inversão é acusada (testado em
  `tests/test_reproducibility.py`).

A interface tem a sua própria suíte (Node.js; usado: 24):

```bash
cd web
npm ci
npm test            # 63 testes de unidade e de tela
npm run e2e         # 138 testes ponta a ponta no Edge (sobe o servidor sozinho, CPU)
npm run auditar     # acessibilidade (axe-core, WCAG 2.2 AA), com a ferramenta aberta
```

## 2. Refazer as tabelas e as figuras do texto

As tabelas (etapa 8.1) e as figuras (etapa 8.2) são montadas por código a partir dos resultados
gravados; nenhum teste é relido e nenhum modelo é executado.

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/14_consolidacao_resultados_tcc.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/15_figuras_tcc.ipynb
```

Saídas: `reports/tables/14_t01…14_t10` (CSV e LaTeX em `reports/tables/latex/`),
`14_valores.csv` (cada número com IC, método do IC e origem), `reports/figures/15_f01…15_f06`
(PNG a 300 dpi e PDF). As capturas da interface vêm de `docs/versao_1_0/alta_resolucao/`, que se
refaz com `uv run python scripts/prints_versao_1_0.py --alta` (precisa dos modelos e do Edge).

A lista de referências (`REFERENCIAS.md`, etapa 8.4) também é gerada: `uv run python
scripts/montar_referencias.py` refaz o documento a partir do cache de metadados, sem internet;
com `--buscar`, consulta de novo o Crossref, o DataCite, o OpenAlex e as páginas e regrava o cache.

## 3. Refazer tudo

### 3.1 Máquina usada

NVIDIA RTX 3050 Laptop (4 GB de VRAM), Intel Core i5-12500H, 24 GB de RAM, Windows 11. Python
3.12.16 com `uv`, PyTorch 2.11 (CUDA 12.8). A VRAM de 4 GB limitou o lote e a resolução (256 px);
o treino usa precisão mista (AMP). Detalhes em `NOTAS_ARTIGO.md` §2.1 e §2.6.

### 3.2 Dados

Nenhuma imagem vai para o git. As bases são baixadas e conferidas por SHA-256 pelos scripts.

| base | uso | onde obter | acesso e licença | como trazer |
|---|---|---|---|---|
| UCI Heart Disease (Cleveland e outros 3 centros) | módulo cardíaco; teste de estresse | UCI Machine Learning Repository, conjunto 45 | aberto; CC BY 4.0 | baixar para `explore/5. Datasets Benchmark/heart+disease/` e rodar `scripts/ingest_heart.py` |
| `heart.csv` do Kaggle | só para replicar o vazamento da literatura (2.6) | Kaggle, `johnsmith88/heart-disease-dataset` | conta no Kaggle | `scripts/ingest_heart_kaggle.py` |
| Chest X-Ray (Kermany et al. 2018) | módulo pediátrico | Kaggle, `paultimothymooney/chest-xray-pneumonia` (original: Mendeley Data) | conta no Kaggle (token em `~/.kaggle/`); CC BY 4.0 | `scripts/ingest_kermany.py` |
| RSNA Pneumonia Detection Challenge | validação externa e módulo adulto | Kaggle, competição `rsna-pneumonia-detection-challenge` | aceitar as regras da competição; **imagens não podem ser redistribuídas** | `scripts/ingest_rsna.py` |
| RSNA ↔ NIH (mapeamento, anotações adjudicadas, DICOMs) | pacientes reais e o teste novo do adulto (5.9a) | página do desafio na RSNA (*RSNA Pneumonia Detection Challenge 2018*) | download manual para `data/raw/rsna_nih_2018/` | `scripts/ingest_rsna_nih.py` |
| VinDr-PCXR | hospital novo do pediátrico (5.9d, 5.9e, 5C) | PhysioNet, `vindr-pcxr` 1.0.0 | conta no PhysioNet e termo de uso assinado (*Restricted Health Data Use Agreement*); **imagens, rótulos por imagem e predições por imagem não vão para o git** | `scripts/download_vindr_pcxr.py --user SEU_USUARIO` (pede a senha; confere o SHA256SUMS oficial) |
| Caltech-101 e *Intel Image Classification* | não radiografias do portão (7.12) | data.caltech.edu (Caltech-101); Kaggle (Intel: `seg_train`, `seg_test`, `seg_pred`) | aberto | extrair em `data/raw/nao_radiografia/caltech101/caltech-101/` e `data/raw/nao_radiografia/intel/` |
| Pesos pré-treinados | ImageNet (torchvision) e TorchXRayVision (5C: DenseNet "all" e PSPNet) | baixados pelas próprias bibliotecas | aberto | ficam em `models/pretrained/`; o SHA-256 da TorchXRayVision é conferido ao carregar |
| BRAX | 5C.1b, não feita (D5C.14) | PhysioNet, credenciamento | **não usado no TCC** (sem tempo para o credenciamento): nenhum resultado usa o BRAX | — |

Divisões e manifestos pequenos são versionados (`data/interim/splits/`, `configs/data_manifest.json`),
exceto os que trazem rótulos por imagem do VinDr (refeitos de forma determinística pelo código).

### 3.3 Ordem das etapas

Cada notebook é o registro de uma etapa e lê o que os scripts gravaram. Os scripts de imagem rodam
em fases, e as que leem um teste só rodam depois de os critérios estarem gravados. Repetir uma
leitura de teste não é uma avaliação nova: com os mesmos critérios e as mesmas sementes, ela deve
reproduzir os números gravados (seção 3.4).

| etapa | o que rodar | GPU | lê teste |
|---|---|---|---|
| 0.1–0.6 | `check_env.py`; `ingest_heart.py`, `ingest_kermany.py`, `ingest_rsna.py`; `benchmark_gpu.py` (opcional) | só 0.6 | — |
| 1.1–1.2 | notebooks `01`, `02` | — | — |
| 2.1–2.4 | `run_tab_nested_cv.py` (CV aninhada, com cache); notebooks `03`, `03b`, `04`, `04a` | — | — |
| 2.5–2.6 | `train_heart_final.py`; notebooks `04c`, `04e`, `04d`; `ingest_heart_kaggle.py` e `run_tab_leakage.py`; notebook `04b` | — | outros centros (estresse) |
| 3.1–3.5 | notebooks `05`, `05b`, `05c`, `06`, `06b` | — | — |
| 4.1–4.4 | notebook `07`; `build_xray_splits.py` e `07b`; `build_xray_cache.py` e `08`; `08b` | — | — |
| 5.1–5.3 | notebook `09`; `run_xray_ablation.py` e `09b`; `run_xray_main.py` e `10` | sim | — |
| 5.4 | `run_xray_test.py` e notebook `11` | sim | **teste oficial do Kermany** |
| 5.4b–5.4c | `run_xray_remediation.py` e `11b`; notebook `11c` | sim | validação (intervenções) |
| 5.5 | `run_xray_gradcam.py` e `12` | sim | mapas no teste |
| 5.6–5.7 | `run_xray_external.py` e `13`; `run_xray_leakage.py` e `13b` | sim | **teste do RSNA** |
| 5.9a | `ingest_rsna_nih.py` e `13c` | — | — |
| 5.9b–5.9c | `run_xray_59.py --etapa 5.9b` e `13d`; `--etapa 5.9c` e `13e` | sim | **metade B; teste novo adulto** |
| 5.9d–5.9e | `run_vindr_59d.py` (`--fase preparo`, `teste`) e `13f`; `run_vindr_59e.py` e `13g` | sim | **teste do VinDr** |
| 5C | `run_5c2.py` (fases na ordem do cabeçalho); `run_5c3.py --fase criterios`, `margens`, `ler` | sim | **teste do VinDr (5C.3)** |
| 6.2 | `export_xray_modules.py`; `export_heart_shap_reference.py` | — | — |
| 7.3–7.8c | `measure_latency.py`; `run_domain_78b.py` e `run_domain_78b_r2.py`; `validate_local.py --demo kermany_b --sensibilidade 0.95` e `--demo vindr_dev` | sim | teste do VinDr e teste novo (detector) |
| 7.12 | `run_gate_712.py` (`criterios`, `casos`, `medir`; 2.ª e 3.ª rodadas) | sim | testes (portão) |
| 7.10–7.11 | `build_test_cases.py`; `web/`: `npm ci`, `npm run build`, `npm test`, `npm run e2e`; `prints_versao_1_0.py` | — | — |
| 8.1–8.3 | notebooks `14`, `15`; `verificar_reprodutibilidade.py` | — | — |

Os modelos da ferramenta (`models/`) ficam fora do git; a etapa 6.2 os exporta com manifesto e
SHA-256, e a ferramenta recusa um arquivo diferente do treinado.

### 3.4 O que não se repete bit a bit

- **GPU:** as sementes são fixas e o cuDNN está em modo determinístico (`tcc_diag.seed`), mas
  restam diferenças da ordem de 10⁻⁶ entre execuções e entre placas.
- **CPU × GPU:** a mesma radiografia pode variar ±1 ponto percentual na probabilidade exibida
  (medido na 7.1); as decisões e os textos não mudam. Os testes ponta a ponta rodam na CPU.
- **Dados que não estão no repositório:** quem não tiver acesso ao RSNA (regras da competição) ou
  ao VinDr-PCXR (PhysioNet) não consegue refazer as etapas que os usam, mas consegue conferir os
  resultados gravados (níveis 1 e 2).
- **BRAX:** ficou fora do TCC por prazo (D5C.14); a leitura 5 do pré-registro da 5C.1c,
  que era condicional, não foi feita.
- **Testes de interface:** as capturas de referência da regressão visual valem para o Edge no
  Windows (fontes e antisserrilhado mudam entre sistemas).

### 3.5 A ferramenta

Instalação, abertura e uso estão no [`README.md`](README.md) (guia de uso, seções 3 e 4). Os
casos de teste manuais e os resultados esperados estão em `casos_teste/`, gerados por
`scripts/build_test_cases.py`.
