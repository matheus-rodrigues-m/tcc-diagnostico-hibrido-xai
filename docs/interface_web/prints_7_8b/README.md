# Interface web, etapa 7.8b

Registro de 2026-12-04, depois da regra D7.30. O detector de radiografia fora do domínio foi
reprovado no teste pré-registrado, então todo negativo do módulo pediátrico aparece como
"inconclusivo". Prints gerados como os da 7.8 (Playwright + Edge, servidor real, exemplos de
`casos_teste/`). Radiografias do Kermany (CC BY 4.0).

| arquivo | tema | tela |
|---|---|---|
| `01_raio_x_negativo_inconclusivo.png` | escuro | criança normal (R01): título inconclusivo, alerta, leitura da rede fechada |
| `02_raio_x_leitura_da_rede_aberta.png` | escuro | o mesmo caso com a leitura da rede e os detalhes técnicos abertos (escore do detector marcado "só informativo") |
| `03_claro_inconclusivo_desacordo.png` | claro | falso negativo com as redes em desacordo (R06) |
| `04_celular_inconclusivo.png` | escuro | R01 no celular (390 px) |

A faixa da barra no meio dos prints de página inteira vem da captura (a barra é fixa no topo).
