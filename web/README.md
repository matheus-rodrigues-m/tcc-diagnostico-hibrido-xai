# Interface web da Segunda Leitura (etapa 7.8)

React + TypeScript + Vite, com Tailwind (só as cores dos tokens) e primitivas acessíveis do Radix
(D7.15). Conversa apenas com a API local (`src/tcc_diag/web/api.py`); toda a lógica clínica fica
nos serviços em Python.

## Usar (sem Node.js depois de compilada)

```bash
cd web
npm ci          # uma vez: instala as dependências (package-lock.json)
npm run build   # gera web/dist
cd ..
python -m tcc_diag.web   # abre http://127.0.0.1:8000 no navegador
```

A API serve a pasta `web/dist`. Sem ela, a página inicial explica como gerá-la.

## Desenvolver

```bash
python -m tcc_diag.web --sem-navegador   # API na porta 8000
cd web && npm run dev                    # interface em http://127.0.0.1:5173 (/api vai para a 8000)
```

## Verificar

```bash
npm run verificar   # oxlint + vitest + build (tsc estrito, vite e o carimbo dist/origem.json)
```

- `src/lib/*.test.ts`: formatação (mesmos casos do Python), cliente da API e regras da ficha.
- `src/test/telas.test.tsx`: as telas usadas como o usuário (papéis, rótulos, textos), com a API
  simulada pelas respostas reais salvas em `src/test/dados/` (imagens trocadas por 1 pixel).

### Ponta a ponta, acessibilidade e regressão visual (etapa 7.10)

Com o Python do projeto em `../.venv` e o Microsoft Edge instalado:

```bash
npm run e2e                    # compila, sobe a API na CPU (porta 8766) e roda e2e/ no Edge
npm run e2e:atualizar-prints   # regrava todas as referências visuais (revise as imagens!)
npm run auditar -- http://localhost:8000   # auditoria completa da 7.9 (ferramenta aberta)
```

- `e2e/raio-x.spec.ts` e `e2e/cardiaco.spec.ts`: cada caso de `casos_teste/resultados_esperados.json`
  pela tela (arquivo, idade, ficha campo a campo), conferido com o esperado; casos do RSNA são
  pulados onde as imagens não existem (não são versionadas).
- `e2e/acessibilidade.spec.ts`: axe-core (WCAG 2.2 A/AA) em 9 estados × 4 temas, refluxo a 320 px,
  texto a 200% e o ciclo do Tab.
- `e2e/visual.spec.ts`: capturas comparadas com `e2e/prints-referencia/` (Edge no Windows; em
  outro sistema, gere referências próprias).

## Organização

| Pasta | Conteúdo |
|---|---|
| `src/pages/` | Início, Raio-X, Risco cardíaco, Modelos e evidências, página não encontrada |
| `src/components/` | barra e rodapé, mensagens (alerta/atenção/nota/sucesso), escalas, concordância, mapa, contribuições, campos |
| `src/lib/` | cliente da API, tipos, formatação pt-BR, tema, regras da ficha |
| `src/styles/` | `tokens.css` (**gerado** por `scripts/build_design_tokens.py`; não editar), `app.css`, `fontes.css` |

Cores, fontes e medidas vêm só dos tokens da identidade visual
(`docs/identidade_visual/MANUAL_IDENTIDADE_VISUAL.md`); a paleta padrão do Tailwind está desligada
e um teste (`tests/test_design_tokens.py`) recusa cores literais no código.

## Interface compilada versionada (etapa 7.11, D7.37)

`web/dist/` vai para o git, para a ferramenta rodar sem Node.js (`iniciar.bat` na raiz). O
`npm run build` grava `dist/origem.json` com o SHA-256 das fontes; `tests/test_web_dist.py`
refaz a conta e falha se a interface mudou e o `dist/` não foi recompilado. Depois de mudar
`web/src`, rode `npm run build` e versione `dist/` junto.
