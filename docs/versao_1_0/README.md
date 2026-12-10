# Versão 1.0 da interface (web): comparação com a beta

Registro de 2026-12-06, no fim da Fase 7 (etapa 7.11, D7.37). Mesmas 18 telas da beta
(`docs/versao_beta_streamlit/`, 2026-12-03), com os mesmos casos de `casos_teste/`, mais 3
telas novas (a 21 e a nova versão da 09 são da etapa 7.12). Prints gerados como os da beta (Playwright + Edge, 1.440 px de largura, página
inteira), servidor real na GPU. **Refeitos em 2026-12-10**, depois dos testes manuais do discente, para
mostrar a versão final: perfil Kermany com meta 0,95 (7.13), concordância "no limiar do módulo"
(D7.39), botão "Limpar campos" no Raio-X e arquivos próprios do R09 e do R11. Os resultados e os
textos das telas não mudaram; o print 18 saiu idêntico. Para refazer tudo (prints, resumos em PDF e
comparações): `python scripts/prints_versao_1_0.py` (sobe o servidor sozinho; `--cpu` sem GPU).
`alta_resolucao/`: as telas 04 e 14 com o dobro de pixels (`--alta`), de onde saem as capturas
da interface nas figuras do texto (etapa 8.2: 300 dpi em 16 cm). Radiografias do Kermany (CC BY 4.0); nenhuma do RSNA ou do VinDr.

Comparações lado a lado (beta à esquerda, refeitas com os prints finais): `comparacao_04.png` (pneumonia), `comparacao_05.png`
(falso positivo do atalho geométrico) e `comparacao_14.png` (resultado cardíaco).

| arquivo | tela | o que mudou desde a beta |
|---|---|---|
| `01_inicio.png` | Início | cartões por módulo com ação e exemplo; "como usar" em 3 passos; limites antes de usar |
| `02_raio_x_vazio.png` | Raio-X vazio | arrastar e soltar; idade em anos e meses com validação; escolha do hospital (7.8c); botão "Limpar campos" (depois da 7.13) |
| `03_raio_x_normal.png` | R01 | escala com o limiar; concordância das 3 redes; "Nenhuma evidência localizada" quando não há mapa (7.10) |
| `04_raio_x_pneumonia.png` | R02 | "> 99%" em vez de "100%" (D7.21); mapa com opacidade; alerta com título "Validado só em um hospital" (7.11) |
| `05_raio_x_falso_positivo_nota.png` | R04 | **a beta afirmava "Padrão compatível com pneumonia, 100%"; a 1.0 diz "inconclusivo"** (fora do domínio, D7.32), com a leitura da rede fechada e marcada como não validada |
| `06_raio_x_desacordo.png` | R06 | alerta de desacordo com o erro medido na validação |
| `07_raio_x_adulto.png` | R11 (imagem do R01 com 45 anos) | módulo adulto; inconclusivo fora do domínio |
| `08_raio_x_idade_fora.png` | R09 (imagem do R01 com 6 meses) | aviso de idade fora da faixa validada |
| `09_raio_x_tomografia.png` | R17 | **a beta e a 1.0 de antes só alertavam; agora a análise é recusada**: "o cabeçalho DICOM indica modalidade CT" (7.12, D7.38) |
| `10_raio_x_erro_arquivo.png` | R19 | erro na leitura do arquivo, antes de analisar, sem travar |
| `11_raio_x_detalhes.png` | R02 | margem com o limiar usado, margem de cada rede, distância do treino |
| `12_cardiaco_vazio.png` | Risco cardíaco vazio | ficha em 4 grupos, unidades, faixas do treino, ajuda por campo |
| `13_cardiaco_erro_em_branco.png` | C08 | cada campo obrigatório apontado no próprio campo; foco no primeiro |
| `14_cardiaco_resultado.png` | C01 | faixas da zona equívoca com os números; top-3 com direção em texto |
| `15_cardiaco_contribuicoes.png` | C01 | as 13 contribuições na mesma escala; notas de interpretação |
| `16_modelos_ficha_pediatrico.png` | Modelos e evidências | resumo dos 4 módulos sem códigos internos (7.11); fichas completas em abas |
| `17_modelos_explicacoes.png` | Modelos e evidências | SHAP × LIME e Grad-CAM com as figuras de evidência |
| `18_celular_inicio.png` | Início no celular | barra com os 4 destinos visíveis (7.11) |
| `19_novo_hospital_validado.png` | novo | limiar e probabilidade do hospital de demonstração Kermany (7.8c.2); refeito na 7.13 com a meta de sensibilidade 0,95 (limiar 69%) e a concordância "no limiar do módulo" (D7.39) |
| `20_novo_menu_acessibilidade.png` | novo | menu de acessibilidade (7.9) |
| `21_novo_foto_recusada.png` | novo (R23) | foto que não é radiografia: "Não é possível analisar: a imagem não parece uma radiografia de tórax" (7.12, D7.38) |

Além do que aparece nos prints:
- resumo imprimível (botão "Imprimir resumo" ou Ctrl+P);
- atalhos Alt+0…4;
- conformidade WCAG 2.2 AA verificada;
- 138 testes ponta a ponta;
- recusa do que não é radiografia de tórax, pelo cabeçalho DICOM e por um portão aprendido (7.12);
- funcionamento sem internet;
- início com um clique (`iniciar.bat`);
- "Limpar ficha" que esvazia também as listas e pesquisa nas listas pelas primeiras letras.
