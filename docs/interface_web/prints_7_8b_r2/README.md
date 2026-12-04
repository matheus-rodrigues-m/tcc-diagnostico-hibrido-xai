# Interface web, etapa 7.8b (segunda rodada)

Registro de 2026-12-04, depois da D7.32. O detector de radiografia fora do domínio, nos blocos
intermediários das redes, foi aprovado no teste pré-registrado e passou a decidir. A radiografia
diferente das do treino sai como "inconclusiva" nos dois sentidos, e o negativo dentro do
domínio volta a aparecer como negativo. Prints gerados como os da 7.8 (Playwright + Edge, servidor
real, exemplos de `casos_teste/`). Radiografias do Kermany (CC BY 4.0).

| arquivo | tema | tela |
|---|---|---|
| `01_fora_do_dominio_fechado.png` | escuro | imagem muito larga (R04, falso positivo da rede): título inconclusivo, alerta de domínio em primeiro lugar, leitura da rede fechada |
| `02_fora_do_dominio_aberto.png` | escuro | o mesmo caso com a leitura da rede e os detalhes técnicos abertos (escore 1,94 contra limiar 1,40) |
| `03_negativo_dentro_do_dominio.png` | escuro | criança normal (R01): negativo de volta, alerta de escopo com a frase nova, escore 1,01 nos detalhes |
| `04_claro_negativo_desacordo.png` | claro | falso negativo do Kermany com as redes em desacordo (R06), dentro do domínio |
| `05_celular_fora_do_dominio.png` | escuro | R04 no celular (390 px) |
| `06_inicio_limites.png` | escuro | página inicial com o limite do módulo pediátrico atualizado |

A faixa da barra no meio dos prints de página inteira vem da captura (a barra é fixa no topo).
