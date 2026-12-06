# tcc-diagnostico-hibrido-xai

Ferramenta híbrida de apoio ao diagnóstico médico (TCC Eng. Mecatrônica – UFSJ): detecção de pneumonia em raio-X com Transfer Learning (ResNet-50, DenseNet-121, EfficientNet-B0) e predição explicável de risco cardíaco (RF, SVM, XGBoost, LightGBM, CatBoost) com SHAP, LIME e Grad-CAM.

**Discente:** Matheus Rodrigues Silva Maia · **Orientador:** Prof. Matheus Wanderley Romão

> ⚠ Projeto acadêmico. Ferramenta de **apoio à decisão**, não substitui avaliação médica.

## Usar a ferramenta (versão 1.0)

No Windows, com o ambiente instalado (abaixo), dê **duplo clique em `iniciar.bat`**. O navegador
abre a "Segunda Leitura" em `http://127.0.0.1:8000`. Tudo roda neste computador e **sem
internet**: nenhuma imagem ou dado sai da máquina e nada é gravado. Equivale a:

```bash
.venv\Scripts\python.exe -m tcc_diag.web          # opções: --cpu, --porta 8080, --sem-navegador
```

- A interface vem compilada em `web/dist/`; não é preciso Node.js para usar.
- Os pesos dos modelos (`models/xray/*/*.pt`, `models/heart/*.joblib`) não estão no git:
  regere-os com os scripts de exportação ou copie a pasta `models/` de uma máquina com os dados.
- Num hospital novo, valide antes de usar: `python scripts/validate_local.py --hospital ID
  --amostra lista.csv` (etapa 7.8c; ver `docs/` e o *model card*).

## Andamento
Ver [`PLANO_DESENVOLVIMENTO.md`](PLANO_DESENVOLVIMENTO.md).

## Ambiente (resumo)
```bash
uv sync                              # cria .venv com Python 3.12 e dependências travadas (uv.lock)
uv run python scripts/check_env.py   # verifica bibliotecas e GPU
uv run pytest                        # testes
```
Instruções completas de reprodutibilidade (download dos dados, ordem dos notebooks, app) serão adicionadas na Fase 8.
