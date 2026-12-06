# Interface web, etapa 7.8c.2 (perfil do hospital)

Registro de 2026-12-05, depois da D7.34. A tela de Raio-X ganhou a escolha do hospital, lida dos
perfis da validação local (7.8c.1, `models/hospitais/`). Prints gerados como os da 7.8
(Playwright + Edge, servidor real), com o caso R02 de `casos_teste/` (Kermany, CC BY 4.0) e os
dois perfis de demonstração.

| arquivo | tema | tela |
|---|---|---|
| `01_hospital_validado.png` | escuro | perfil "serve" (demonstração com a metade B do Kermany): limiar 84% na escala, linha "Limiar e probabilidade de…", nota da validação local e detalhes técnicos abertos com o limiar de margem (+7,64) e o monitoramento |
| `02_hospital_reprovado.png` | escuro | perfil "não serve" (demonstração com o VinDr): nenhuma probabilidade, mapa ou leitura; alerta "Módulo reprovado neste hospital" e o motivo |
| `03_celular_hospital_reprovado.png` | escuro | o mesmo caso no celular (390 px) |
| `04_claro_hospital_validado.png` | claro | perfil "serve" no tema claro |

A faixa da barra no meio dos prints de página inteira vem da captura (a barra é fixa no topo).
