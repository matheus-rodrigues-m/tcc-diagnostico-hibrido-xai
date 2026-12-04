# Interface web, etapa 7.8

Registro feito em 2026-12-04, ao fim da etapa 7.8, para comparar com a beta em Streamlit
(`docs/versao_beta_streamlit/`) e, depois, com a versão 1.0 (etapa 7.11). Prints gerados
automaticamente (Playwright + Edge) com a interface compilada servida pela API local e os modelos
reais, usando os exemplos de `casos_teste/`. Desktop em janela de 1440 px de largura e celular em
390 × 844 px; cada print mostra a página inteira. Radiografias do Kermany (CC BY 4.0); nenhuma
imagem do RSNA ou do VinDr.

| arquivo | tema | tela |
|---|---|---|
| `01_inicio.png` | escuro | Início |
| `02_raio_x_vazio.png` | escuro | Raio-X: envio vazio |
| `03_raio_x_pneumonia.png` | escuro | Raio-X: pneumonia bacteriana com mapa de evidência (R02) |
| `04_raio_x_desacordo.png` | escuro | Raio-X: 1 das 3 redes discorda (R06) |
| `05_cardiaco_vazio.png` | escuro | Risco cardíaco: ficha vazia |
| `06_cardiaco_erro_em_branco.png` | escuro | Risco cardíaco: "Calcular risco" com a ficha em branco (erros por campo) |
| `07_cardiaco_resultado.png` | escuro | Risco cardíaco: risco indeterminado (C01) |
| `08_modelos.png` | escuro | Modelos e evidências |
| `09_claro_raio_x_pneumonia.png` | claro | Raio-X: pneumonia bacteriana (R02) |
| `10_claro_cardiaco_sem_cintilografia.png` | claro | Risco cardíaco: baixo risco pelo modelo reduzido, sem cintilografia (C05) |
| `11_celular_inicio.png` | escuro | Início no celular |
| `12_celular_raio_x_pneumonia.png` | escuro | Raio-X no celular (R02) |

As telas 03/09/12 mostram o mesmo caso em três situações (escuro, claro e celular).
