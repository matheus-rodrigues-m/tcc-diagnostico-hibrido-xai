# Casos de teste manuais da ferramenta

Pasta para testar a ferramenta à mão (aberta pelo `iniciar.bat`; ver o guia no `README.md` da raiz).

- `cardiaco/`: fichas com os valores a preencher na página **Risco cardíaco**, já com os nomes
  exatos dos campos e das opções da tela.
- `raio_x/`: radiografias para a página **Raio-X**. A idade de cada caso está em
  `RESULTADOS_ESPERADOS.md`. R09–R11 são cópias da imagem do R01 e o R16, da DICOM do R13,
  com arquivo próprio para testar outra idade. Os `.dcm` (R12–R17) são DICOM: o Explorador do
  Windows não mostra miniatura, mas a ferramenta lê esses arquivos.
- `RESULTADOS_ESPERADOS.md`: o que a tela deve mostrar em cada caso (para conferir à mão) e,
  em cada radiografia, o hospital de onde a imagem vem;
  `resultados_esperados.json`: o mesmo em formato de máquina.

Como usar: abra o app, escolha um caso em `RESULTADOS_ESPERADOS.md`, preencha a ficha ou envie a
imagem com a idade indicada e compare a tela com o esperado (resultado, probabilidade, faixa,
alertas em destaque e notas).

Alguns casos são **erros do modelo** escolhidos de propósito (R04, R06, R07, R15): servem para
ver como a ferramenta se comporta quando erra e quais avisos aparecem.

Para regenerar tudo: `python scripts/build_test_cases.py`.

## Origem e licenças
- Fichas cardíacas: pacientes do *Heart Disease* (Cleveland), UCI Machine Learning Repository
  (Janosi, Steinbrunn, Pfisterer, Detrano, 1989), CC BY 4.0; C06–C08 são variações sintéticas.
- Radiografias pediátricas (R01–R11): Kermany, Zhang & Goldbaum (2018), *Labeled Optical
  Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data, v2,
  CC BY 4.0. Pacientes do teste oficial (metade B), que o módulo não viu no treino.
- Radiografias adultas (R12–R16, arquivos `*_rsna.dcm`; R16 é cópia do R13): RSNA Pneumonia
  Detection Challenge (imagens do NIH Clinical Center). **Não são versionadas** (regras do
  desafio); existem só na máquina onde os dados foram baixados.
- R17–R21: arquivos sintéticos (R17 e R18 reaproveitam os pixels do R02).
- R22–R25: desenhos sintéticos que não são radiografias (paisagem, veículo, planta), feitos por
  `scripts/run_gate_712.py --fase casos`; a ferramenta deve recusar a análise (7.12).
