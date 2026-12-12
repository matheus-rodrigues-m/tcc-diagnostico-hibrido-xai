# Referências do projeto

Lista única de tudo o que o projeto usou: artigos, livros, bases de dados, software, modelos
pré-treinados, normas e páginas. Gerada por `scripts/montar_referencias.py` a partir de
`configs/referencias.json` (etapa 8.4). Para incluir uma referência, edite o JSON e rode o
script; não edite este arquivo à mão.

## Como usar

- **No texto do TCC, entra só o que for citado** (NBR 6023). Esta lista é o acervo do projeto:
  copie dela as referências que o texto de fato citar.
- **Conferência:** cada referência traz a fonte em que os metadados foram conferidos e a data.
  Uma referência só conta como conferida se a fonte devolveu o mesmo primeiro autor e o mesmo
  ano da citação; o resto está em [Pendências](#pendências-verificar), nunca completado por
  suposição.
- **Onde aparece:** documentos, notebooks e código que citam a referência, achados por busca
  automática da forma "Autor ano". O teste `tests/test_referencias.py` confere que toda
  citação dessa forma tem referência aqui.
- **Acervo:** os PDFs ficam em `explore/`, fora do git por direitos autorais.

### Premissas da formatação (ABNT NBR 6023:2025)

- Destaque em **negrito** no título do periódico ou do livro.
- Prenomes abreviados; até 3 autores, todos; 4 ou mais, o primeiro seguido de *et al.*
- Data da publicação só com o ano; local do periódico omitido (não consta nos metadados do
  Crossref); local da editora só quando conferido.
- Trabalhos em evento: nome do evento em maiúsculas, sem número e cidade do evento (não
  constam nos metadados).
- DOI sempre que existe; sem DOI, link com data de acesso.
- Ordem alfabética dentro de cada grupo.

Pontos para decidir com o orientador: se a UFSJ pede o local dos periódicos, o número e a
cidade dos eventos ou os prenomes por extenso. O serviço de normalização da biblioteca confere
a versão final.


## 1. Artigos, livros e capítulos

ABGRALL, G. *et al.* Should AI models be explainable to clinicians? **Critical Care**, v. 28, n. 1, art. 301, 2024. DOI: https://doi.org/10.1186/s13054-024-05005-y.  
<sub>`Abgrall et al. 2024` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PERGUNTAS_E_RESPOSTAS; PLANO_DESENVOLVIMENTO; docs/identidade_visual/MANUAL_IDENTIDADE_VISUAL; docs/ux-discovery/2026-12-03-ferramenta-apoio-diagnostico-discovery; notebooks 04a, 04c, 04d, 05c, 06, 13g; código em src/ · explicabilidade para clínicos; tabela de boas práticas · PDF em `explore/`</sub>

ADEBAYO, J. *et al.* Sanity Checks for Saliency Maps. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2018. **Advances in Neural Information Processing Systems** 31. Curran Associates, 2018. p. 9505-9515. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Adebayo et al. 2018` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 12; código em src/ · testes de sanidade dos mapas de saliência (5.5)</sub>

AHMADIAN, H.; EMAMI, S.; NASIRI, H. From Black Box to Glass Box: SHAP-Explained XGBoost Model for Coronary Artery Disease Prediction. **Algorithms**, v. 18, n. 12, art. 771, 2025. DOI: https://doi.org/10.3390/a18120771.  
<sub>`Ahmadian et al. 2025` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 01, 03, 03b, 04b, 05, 06b; código em src/ · predição cardíaca auditada (2.x, 3.x) · PDF em `explore/`</sub>

AKIBA, T. *et al.* Optuna: A Next-generation Hyperparameter Optimization Framework. *In*: ACM SIGKDD INTERNATIONAL CONFERENCE ON KNOWLEDGE DISCOVERY & DATA MINING, 2019. **Proceedings** [...]. ACM, 2019. p. 2623-2631. DOI: https://doi.org/10.1145/3292500.3330701.  
<sub>`Akiba et al. 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 03 · Optuna</sub>

ALSABHAN, W.; ALFADHLY, A. Effectiveness of machine learning models in diagnosis of heart disease: a comparative study. **Scientific Reports**, v. 15, n. 1, art. 24568, 2025. DOI: https://doi.org/10.1038/s41598-025-09423-y.  
<sub>`Alsabhan & Alfadhly 2025` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 03, 03b, 04b; código em src/ · predição cardíaca auditada · PDF em `explore/`</sub>

ALTMAN, D. G.; BLAND, J. M. Statistics Notes: Diagnostic tests 1: sensitivity and specificity. **BMJ**, v. 308, n. 6943, p. 1552, 1994. DOI: https://doi.org/10.1136/bmj.308.6943.1552.  
<sub>`Altman & Bland 1994` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO · sensibilidade e especificidade · PDF em `explore/`</sub>

AMBROISE, C.; MCLACHLAN, G. J. Selection bias in gene extraction on the basis of microarray gene-expression data. **Proceedings of the National Academy of Sciences**, v. 99, n. 10, p. 6562-6566, 2002. DOI: https://doi.org/10.1073/pnas.102102699.  
<sub>`Ambroise & McLachlan 2002` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; PLANO_DESENVOLVIMENTO; notebooks 01, 02, 04b; código em src/ · viés de seleção de variáveis fora da validação cruzada</sub>

AMERSHI, S. *et al.* Guidelines for Human-AI Interaction. *In*: CHI CONFERENCE ON HUMAN FACTORS IN COMPUTING SYSTEMS, 2019. **Proceedings** [...]. ACM, 2019. p. 1-13. DOI: https://doi.org/10.1145/3290605.3300233.  
<sub>`Amershi et al. 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO · diretrizes de interação humano-IA</sub>

APLEY, D. W.; ZHU, J. Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models. **Journal of the Royal Statistical Society Series B: Statistical Methodology**, v. 82, n. 4, p. 1059-1086, 2020. DOI: https://doi.org/10.1111/rssb.12377.  
<sub>`Apley & Zhu 2020` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; código em src/ · ALE (3.5)</sub>

BENAVOLI, A. *et al.* Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis. **Journal of Machine Learning Research**, v. 18, n. 77, p. 1-36, 2017. Disponível em: https://jmlr.org/papers/v18/16-305.html. Acesso em: 11 dez. 2026.  
<sub>`Benavoli et al. 2017` · conferida: página do JMLR (18(77):1-36, 2017) (HTTP 200), 2026-12-11 · aparece em: NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 04; código em src/ · testes bayesianos com ROPE (2.3)</sub>

BERGSMA, W. A bias-correction for Cramér’s and Tschuprow’s. **Journal of the Korean Statistical Society**, v. 42, n. 3, p. 323-328, 2013. DOI: https://doi.org/10.1016/j.jkss.2012.10.002.  
<sub>`Bergsma 2013` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 01 · V de Cramér corrigido (1.1)</sub>

BERGSTRA, J. *et al.* Algorithms for Hyper-Parameter Optimization. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2011. **Advances in Neural Information Processing Systems** 24. Curran Associates, 2011. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Bergstra et al. 2011` · conferida: OpenAlex, 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 03 · TPE</sub>

BOUCKAERT, R. R.; FRANK, E. Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms. *In*: **Advances in Knowledge Discovery and Data Mining**. Springer, 2004. p. 3-12. DOI: https://doi.org/10.1007/978-3-540-24775-3_3.  
<sub>`Bouckaert & Frank 2004` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 03, 04; código em src/ · teste t corrigido</sub>

BREIMAN, L. Random Forests. **Machine Learning**, v. 45, n. 1, p. 5-32, 2001a. DOI: https://doi.org/10.1023/a:1010933404324.  
<sub>`Breiman 2001` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 03b, 06b · random forest; no texto, Breiman (2001a) · PDF em `explore/`</sub>

BREIMAN, L. Statistical Modeling: The Two Cultures (with comments and a rejoinder by the author). **Statistical Science**, v. 16, n. 3, p. 199-231, 2001b. DOI: https://doi.org/10.1214/ss/1009213726.  
<sub>`Breiman 2001b` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 03b, 06b · as duas culturas; efeito Rashomon</sub>

BROWN, L. D.; CAI, T. T.; DASGUPTA, A. Interval Estimation for a Binomial Proportion. **Statistical Science**, v. 16, n. 2, p. 101-133, 2001. DOI: https://doi.org/10.1214/ss/1009213286.  
<sub>`Brown, Cai & DasGupta 2001` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 14; código em src/ · intervalos para proporções (Wilson)</sub>

CARRIERO, A. *et al.* Explainable AI in healthcare: to explain, to predict, or to describe? **Diagnostic and Prognostic Research**, v. 9, n. 1, art. 29, 2025. DOI: https://doi.org/10.1186/s41512-025-00213-8.  
<sub>`Carriero et al. 2025` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; docs/ux-discovery/2026-12-03-ferramenta-apoio-diagnostico-discovery; notebooks 04c, 05, 06b; código em src/ · limites da leitura causal de explicações · PDF em `explore/`</sub>

CAWLEY, G. C.; TALBOT, N. L. C. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. **Journal of Machine Learning Research**, v. 11, n. 70, p. 2079-2107, 2010. Disponível em: http://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf. Acesso em: 11 dez. 2026.  
<sub>`Cawley & Talbot 2010` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 03, 04c, 09b · validação aninhada</sub>

CHEN, T.; GUESTRIN, C. XGBoost: A Scalable Tree Boosting System. *In*: ACM SIGKDD INTERNATIONAL CONFERENCE ON KNOWLEDGE DISCOVERY AND DATA MINING, 2016. **Proceedings** [...]. ACM, 2016. p. 785-794. DOI: https://doi.org/10.1145/2939672.2939785.  
<sub>`Chen & Guestrin 2016` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; notebooks 02, 03b, 04e; código em src/ · XGBoost · PDF em `explore/`</sub>

CHERIAN, T. *et al.* Standardized interpretation of paediatric chest radiographs for the diagnosis of pneumonia in epidemiological studies. **Bulletin of the World Health Organization**, v. 83, n. 5, p. 353-359, 2005. Disponível em: https://europepmc.org/article/PMC/PMC2626240. Acesso em: 11 dez. 2026.  
<sub>`Cherian et al. 2005` · conferida: Europe PMC, PMC2626240 (Bull. WHO 83(5):353-359, 2005), 2026-12-11 · aparece em: NOTAS_ARTIGO · padrão da OMS; concordância entre leitores (5C.4)</sub>

CHICCO, D.; JURMAN, G. The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation. **BMC Genomics**, v. 21, n. 1, art. 6, 2020. DOI: https://doi.org/10.1186/s12864-019-6413-7.  
<sub>`Chicco & Jurman 2020` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; notebooks 03, 04a; código em src/ · MCC · PDF em `explore/`</sub>

CINÀ, G. *et al.* Why we do need explainable AI for healthcare. **arXiv**, 2022. Preprint arXiv:2206.15363. Disponível em: https://arxiv.org/abs/2206.15363. Acesso em: 11 dez. 2026.  
<sub>`Cinà et al. 2022` · conferida: página conferida (HTTP 200), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 05, 06b · limites da explicabilidade; versão lida (arXiv). Publicado depois em Diagnostic and Prognostic Research, v. 9, art. 24, 2025, DOI: https://doi.org/10.1186/s41512-025-00209-4 (conferido no OpenAlex) · PDF em `explore/`</sub>

CLEVELAND, W. S.; MCGILL, R. Graphical Perception: Theory, Experimentation, and Application to the Development of Graphical Methods. **Journal of the American Statistical Association**, v. 79, n. 387, p. 531-554, 1984. DOI: https://doi.org/10.1080/01621459.1984.10478080.  
<sub>`Cleveland & McGill 1984` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 15 · percepção gráfica (8.2)</sub>

COHEN, J. *et al.* TorchXRayVision: A library of chest X-ray datasets and models. *In*: INTERNATIONAL CONFERENCE ON MEDICAL IMAGING WITH DEEP LEARNING, 2022. **Proceedings** [...]. 2022. Disponível em: https://proceedings.mlr.press/v172/cohen22a.html. Acesso em: 11 dez. 2026.  
<sub>`Cohen et al. 2022` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; código em src/ · TorchXRayVision (5C)</sub>

COLLINS, G. S. *et al.* TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. **BMJ**, v. 385, e078378, 2024. DOI: https://doi.org/10.1136/bmj-2023-078378.  
<sub>`Collins et al. 2024` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: NOTAS_ARTIGO · TRIPOD+AI</sub>

COLLINS, G. S.; OGUNDIMU, E. O.; ALTMAN, D. G. Sample size considerations for the external validation of a multivariable prognostic model: a resampling study. **Statistics in Medicine**, v. 35, n. 2, p. 214-226, 2016. DOI: https://doi.org/10.1002/sim.6787.  
<sub>`Collins et al. 2016` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; código em src/ · tamanho de amostra da validação externa (7.8c)</sub>

COOK, T. D.; CAMPBELL, D. T. **Quasi-experimentation**: design & analysis issues for field settings. Boston: Houghton Mifflin, 1979.  
<sub>`Cook & Campbell 1979` · conferida: Open Library (Houghton Mifflin, Boston, 1979) (HTTP 200), 2026-12-11 · aparece em: GLOSSARIO; LIMITACOES_E_AMEACAS; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO · tipos de validade (8.3)</sub>

CORANI, G.; BENAVOLI, A. A Bayesian approach for comparing cross-validated algorithms on multiple data sets. **Machine Learning**, v. 100, n. 2-3, p. 285-304, 2015. DOI: https://doi.org/10.1007/s10994-015-5486-z.  
<sub>`Corani & Benavoli 2015` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 04; código em src/ · teste bayesiano correlacionado com ROPE</sub>

CORTES, C.; VAPNIK, V. Support-vector networks. **Machine Learning**, v. 20, n. 3, p. 273-297, 1995. DOI: https://doi.org/10.1007/bf00994018.  
<sub>`Cortes & Vapnik 1995` · conferida: Crossref, 2026-12-11 · aparece em: notebooks 03b · SVM · PDF em `explore/`</sub>

DEGRAVE, A. J.; JANIZEK, J. D.; LEE, S.-I. AI for radiographic COVID-19 detection selects shortcuts over signal. **Nature Machine Intelligence**, v. 3, n. 7, p. 610-619, 2021. DOI: https://doi.org/10.1038/s42256-021-00338-7.  
<sub>`DeGrave, Janizek & Lee 2021` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; código em src/ · atalhos em redes de COVID-19 (5C.2c)</sub>

DELONG, E. R.; DELONG, D. M.; CLARKE-PEARSON, D. L. Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. **Biometrics**, v. 44, n. 3, p. 837-845, 1988. DOI: https://doi.org/10.2307/2531595.  
<sub>`DeLong et al. 1988` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 04, 11; código em src/ · comparação de AUCs</sub>

DEMŠAR, J. Statistical Comparisons of Classifiers over Multiple Data Sets. **Journal of Machine Learning Research**, v. 7, n. 1, p. 1-30, 2006. Disponível em: https://jmlr.csail.mit.edu/papers/volume7/demsar06a/demsar06a.pdf. Acesso em: 11 dez. 2026.  
<sub>`Demšar 2006` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 04 · Friedman e Nemenyi</sub>

DETRANO, R. *et al.* International application of a new probability algorithm for the diagnosis of coronary artery disease. **The American Journal of Cardiology**, v. 64, n. 5, p. 304-310, 1989. DOI: https://doi.org/10.1016/0002-9149(89)90524-9.  
<sub>`Detrano et al. 1989` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; docs/ux-discovery/2026-12-03-ferramenta-apoio-diagnostico-discovery; models/heart/model_card; notebooks 01, 03, 04c, 04d, 05, 05c, 06b; código em src/ · artigo original do Cleveland · PDF em `explore/`</sub>

DEVRIES, T.; TAYLOR, G. W. Improved Regularization of Convolutional Neural Networks with Cutout. **arXiv**, 2017. Preprint arXiv:1708.04552. Disponível em: https://arxiv.org/abs/1708.04552. Acesso em: 11 dez. 2026.  
<sub>`DeVries & Taylor 2017` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · Cutout (5.4b, 5.4c)</sub>

DIAMOND, G. A.; FORRESTER, J. S. Analysis of Probability as an Aid in the Clinical Diagnosis of Coronary-Artery Disease. **New England Journal of Medicine**, v. 300, n. 24, p. 1350-1358, 1979. DOI: https://doi.org/10.1056/nejm197906143002402.  
<sub>`Diamond & Forrester 1979` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 06b; código em src/ · probabilidade pré-teste</sub>

DWORK, C. *et al.* The reusable holdout: Preserving validity in adaptive data analysis. **Science**, v. 349, n. 6248, p. 636-638, 2015. DOI: https://doi.org/10.1126/science.aaa9375.  
<sub>`Dwork et al. 2015` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · reúso do conjunto de teste (T45)</sub>

ENNAB, M.; MCHEICK, H. Enhancing Pneumonia Diagnosis Through AI Interpretability: Comparative Analysis of Pixel-Level Interpretability and Grad-CAM on X-ray Imaging With VGG19. **IEEE Open Journal of the Computer Society**, v. 6, p. 1155-1165, 2025. DOI: https://doi.org/10.1109/ojcs.2025.3582726.  
<sub>`Ennab et al. 2025` · conferida: Crossref (busca pelo título), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 09, 12, 13, 13e, 13f; código em src/ · pneumonia auditada · PDF em `explore/`</sub>

EWALD, B. Post hoc choice of cut points introduced bias to diagnostic research. **Journal of Clinical Epidemiology**, v. 59, n. 8, p. 798-801, 2006. DOI: https://doi.org/10.1016/j.jclinepi.2005.11.025.  
<sub>`Ewald 2006` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 04a, 11; código em src/ · limiar escolhido depois de ver os dados</sub>

FAWCETT, T. An introduction to ROC analysis. **Pattern Recognition Letters**, v. 27, n. 8, p. 861-874, 2006. DOI: https://doi.org/10.1016/j.patrec.2005.10.010.  
<sub>`Fawcett 2006` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; notebooks 03; código em src/ · curva ROC · PDF em `explore/`</sub>

FEI-FEI, L.; FERGUS, R.; PERONA, P. Learning generative visual models from few training examples: an incremental Bayesian approach tested on 101 object categories. *In*: CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION WORKSHOP, 2004. **Proceedings** [...]. IEEE, 2004. p. 178. DOI: https://doi.org/10.1109/CVPR.2004.383.  
<sub>`Fei-Fei, Fergus & Perona 2004` · conferida: Crossref (DOI; evento "2004 Conference on Computer Vision and Pattern Recognition Workshop"), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · Caltech-101 (7.12)</sub>

GARDNER, M. J.; ALTMAN, D. G. Confidence intervals rather than P values: estimation rather than hypothesis testing. **BMJ**, v. 292, n. 6522, p. 746-750, 1986. DOI: https://doi.org/10.1136/bmj.292.6522.746.  
<sub>`Gardner & Altman 1986` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 14 · IC em vez de valor-p (8.1)</sub>

GEIRHOS, R. *et al.* Shortcut learning in deep neural networks. **Nature Machine Intelligence**, v. 2, n. 11, p. 665-673, 2020. DOI: https://doi.org/10.1038/s42256-020-00257-z.  
<sub>`Geirhos et al. 2020` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 10, 11, 13f · aprendizado por atalho</sub>

GELMAN, A.; LOKEN, E. **The garden of forking paths**: why multiple comparisons can be a problem, even when there is no "fishing expedition" or "p-hacking" and the research hypothesis was posited ahead of time. New York: Columbia University, Department of Statistics, 2013. Manuscrito. Disponível em: http://www.stat.columbia.edu/~gelman/research/unpublished/p_hacking.pdf. Acesso em: 11 dez. 2026.  
<sub>`Gelman & Loken 2013` · conferida: página conferida (HTTP 200), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · escolhas depois de ver os dados (T42)</sub>

GEMAN, S.; BIENENSTOCK, E.; DOURSAT, R. Neural Networks and the Bias/Variance Dilemma. **Neural Computation**, v. 4, n. 1, p. 1-58, 1992. DOI: https://doi.org/10.1162/neco.1992.4.1.1.  
<sub>`Geman et al. 1992` · conferida: Crossref, 2026-12-11 · aparece em: notebooks 04e · viés e variância</sub>

GHORBANI, A.; ABID, A.; ZOU, J. Interpretation of Neural Networks Is Fragile. **Proceedings of the AAAI Conference on Artificial Intelligence**, v. 33, n. 01, p. 3681-3688, 2019. DOI: https://doi.org/10.1609/aaai.v33i01.33013681.  
<sub>`Ghorbani et al. 2019` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; código em src/ · fragilidade das interpretações</sub>

GOLDBERG, D. What every computer scientist should know about floating-point arithmetic. **ACM Computing Surveys**, v. 23, n. 1, p. 5-48, 1991. DOI: https://doi.org/10.1145/103162.103163.  
<sub>`Goldberg 1991` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · aritmética de ponto flutuante (7.12)</sub>

GOLDBERGER, A. L. *et al.* PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. **Circulation**, v. 101, n. 23, p. E215-E220, 2000. DOI: https://doi.org/10.1161/01.cir.101.23.e215.  
<sub>`Goldberger et al. 2000` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · PhysioNet (citação pedida pelos termos de uso do VinDr-PCXR)</sub>

GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. **Deep learning**. [S. l.]: MIT Press, 2016. Disponível em: https://www.deeplearningbook.org. Acesso em: 11 dez. 2026.  
<sub>`Goodfellow, Bengio & Courville 2016` · conferida: Open Library e página do livro (MIT Press, 2016) (HTTP 200), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 09, 11b, 11c; código em src/ · livro-texto de redes profundas · links ou cópia em `explore/`</sub>

GULRAJANI, I.; LÓPEZ-PAZ, D. In Search of Lost Domain Generalization. *In*: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2021. **Proceedings** [...]. 2021. Disponível em: https://openreview.net/forum?id=lQdXeXDoWtI. Acesso em: 11 dez. 2026.  
<sub>`Gulrajani & Lopez-Paz 2021` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; código em src/ · generalização de domínio (5C)</sub>

GUO, C. *et al.* On Calibration of Modern Neural Networks. *In*: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 2017. **Proceedings** [...]. 2017. p. 1321-1330. Disponível em: http://proceedings.mlr.press/v70/guo17a/guo17a.pdf. Acesso em: 11 dez. 2026.  
<sub>`Guo et al. 2017` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 10, 11, 13e; código em src/ · temperature scaling</sub>

HANLEY, J. A.; MCNEIL, B. J. The meaning and use of the area under a receiver operating characteristic (ROC) curve. **Radiology**, v. 143, n. 1, p. 29-36, 1982. DOI: https://doi.org/10.1148/radiology.143.1.7063747.  
<sub>`Hanley & McNeil 1982` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 14; código em src/ · IC da AUC (8.1)</sub>

HARRIS, C. R. *et al.* Array programming with NumPy. **Nature**, v. 585, n. 7825, p. 357-362, 2020. DOI: https://doi.org/10.1038/s41586-020-2649-2.  
<sub>`Harris et al. 2020` · conferida: Crossref, 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · NumPy</sub>

HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. **The Elements of Statistical Learning** 2. ed. New York: Springer, 2009. DOI: https://doi.org/10.1007/978-0-387-84858-7.  
<sub>`Hastie, Tibshirani & Friedman 2009` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 04e; código em src/ · viés e variância (2.5c)</sub>

HAWKINS, D. M.; BASAK, S. C.; MILLS, D. Assessing Model Fit by Cross-Validation. **Journal of Chemical Information and Computer Sciences**, v. 43, n. 2, p. 579-586, 2003. DOI: https://doi.org/10.1021/ci025626i.  
<sub>`Hawkins et al. 2003` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; PERGUNTAS_E_RESPOSTAS; PLANO_DESENVOLVIMENTO; notebooks 04e · teste fixo × validação cruzada com n pequeno</sub>

HE, K. *et al.* Deep Residual Learning for Image Recognition. *In*: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2016. **Proceedings** [...]. IEEE, 2016. p. 770-778. DOI: https://doi.org/10.1109/cvpr.2016.90.  
<sub>`He et al. 2016` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 08b, 09, 10; código em src/ · ResNet · PDF em `explore/`</sub>

HENDRYCKS, D.; GIMPEL, K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. *In*: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2017. **Proceedings** [...]. 2017. Disponível em: https://arxiv.org/abs/1610.02136. Acesso em: 11 dez. 2026.  
<sub>`Hendrycks & Gimpel 2017` · conferida: arXiv 1610.02136 ("Published as a conference paper at ICLR 2017"), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · detecção fora da distribuição (7.12)</sub>

HENDRYCKS, D.; MAZEIKA, M.; DIETTERICH, T. Deep anomaly detection with outlier exposure. *In*: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2019. **Proceedings** [...]. 2019. Disponível em: https://arxiv.org/abs/1812.04606. Acesso em: 11 dez. 2026.  
<sub>`Hendrycks, Mazeika & Dietterich 2019` · conferida: arXiv 1812.04606 ("ICLR 2019"), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO · outlier exposure (7.12)</sub>

HOLM, S. A simple sequentially rejective multiple test procedure. **Scandinavian Journal of Statistics**, v. 6, p. 65-70, 1979.  
<sub>`Holm 1979` · conferida: OpenAlex (Scand. J. Stat. 6:65-70, 1979), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 01, 04; código em src/ · correção para comparações múltiplas</sub>

HUANG, G. *et al.* Densely Connected Convolutional Networks. *In*: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2017. **Proceedings** [...]. IEEE, 2017. p. 2261-2269. DOI: https://doi.org/10.1109/cvpr.2017.243.  
<sub>`Huang et al. 2017` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 08b, 09, 10; código em src/ · DenseNet · PDF em `explore/`</sub>

HUNTER, J. D. Matplotlib: A 2D Graphics Environment. **Computing in Science & Engineering**, v. 9, n. 3, p. 90-95, 2007. DOI: https://doi.org/10.1109/mcse.2007.55.  
<sub>`Hunter 2007` · conferida: Crossref, 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · matplotlib</sub>

KE, G. *et al.* LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2017. **Advances in Neural Information Processing Systems** 30. Curran Associates, 2017. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Ke et al. 2017` · conferida: OpenAlex, 2026-12-11 · aparece em: notebooks 03b; código em src/ · LightGBM · PDF em `explore/`</sub>

KERMANY, D. S. *et al.* Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. **Cell**, v. 172, n. 5, p. 1122-1131.e9, 2018. DOI: https://doi.org/10.1016/j.cell.2018.02.010.  
<sub>`Kermany et al. 2018` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; README; REPRODUTIBILIDADE; models/xray/pediatrico/model_card; notebooks 07b, 09, 09b, 11, 12, 13b, 13f; código em src/ · base pediátrica de radiografias · PDF em `explore/`</sub>

KINDERMANS, P.-J. *et al.* The (Un)reliability of Saliency Methods. *In*: **Explainable AI**: Interpreting, Explaining and Visualizing Deep Learning. Springer, 2019. p. 267-280. DOI: https://doi.org/10.1007/978-3-030-28954-6_14.  
<sub>`Kindermans et al. 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 12; código em src/ · fragilidade dos mapas de saliência</sub>

KISH, L. **Survey sampling**. New York: John Wiley & Sons, 1965.  
<sub>`Kish 1965` · conferida: Open Library (J. Wiley, New York, 1965) (HTTP 200), 2026-12-11 · aparece em: NOTAS_ARTIGO · tamanho efetivo da amostra (3.4)</sub>

KLUYVER, T. *et al.* Jupyter Notebooks: a publishing format for reproducible computational workflows. *In*: INTERNATIONAL CONFERENCE ON ELECTRONIC PUBLISHING, 2016. **Positioning and power in academic publishing**: players, agents and agendas. IOS Press, 2016. p. 87-90. DOI: https://doi.org/10.3233/978-1-61499-649-1-87.  
<sub>`Kluyver et al. 2016` · conferida: Crossref (DOI e livro) e Semantic Scholar (evento, autores e p. 87-90), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · Jupyter</sub>

KOLESNIKOV, A. *et al.* Big Transfer (BiT): General Visual Representation Learning. *In*: **Computer Vision – ECCV 2020**. Springer, 2020. p. 491-507. DOI: https://doi.org/10.1007/978-3-030-58558-7_29.  
<sub>`Kolesnikov et al. 2020` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 09; código em src/ · BiT; cabeça iniciada com zeros</sub>

KUHN, M.; JOHNSON, K. **Applied Predictive Modeling** New York: Springer, 2013. DOI: https://doi.org/10.1007/978-1-4614-6849-3.  
<sub>`Kuhn & Johnson 2013` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 01, 02, 03, 09b, 11, 13b, 13c; código em src/ · livro-base de modelagem · PDF em `explore/`</sub>

KUNDU, R. *et al.* Pneumonia detection in chest X-ray images using an ensemble of deep learning models. **PLOS ONE**, v. 16, n. 9, e0256630, 2021. DOI: https://doi.org/10.1371/journal.pone.0256630.  
<sub>`Kundu et al. 2021` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 07b, 09, 09b, 13, 13b; código em src/ · pneumonia auditada · PDF em `explore/`</sub>

LEDOIT, O.; WOLF, M. A well-conditioned estimator for large-dimensional covariance matrices. **Journal of Multivariate Analysis**, v. 88, n. 2, p. 365-411, 2004. DOI: https://doi.org/10.1016/s0047-259x(03)00096-4.  
<sub>`Ledoit & Wolf 2004` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; código em src/ · encolhimento da covariância (7.8b)</sub>

LEE, K. *et al.* A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2018. **Advances in Neural Information Processing Systems** 31. Curran Associates, 2018. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Lee et al. 2018` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; models/xray/adulto/model_card; models/xray/pediatrico/model_card; código em src/ · Mahalanobis nas características da rede (7.8b)</sub>

LEMAÎTRE, G.; NOGUEIRA, F.; ARIDAS, C. K. Imbalanced-learn: a Python toolbox to tackle the curse of imbalanced datasets in machine learning. **Journal of Machine Learning Research**, v. 18, n. 17, p. 1-5, 2017. Disponível em: https://jmlr.org/papers/v18/16-365.html. Acesso em: 11 dez. 2026.  
<sub>`Lemaître, Nogueira & Aridas 2017` · conferida: página do JMLR (18(17):1-5, 2017) (HTTP 200), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · imbalanced-learn (SMOTE, replicação do vazamento)</sub>

LIAN, J. *et al.* A Structure-Aware Relation Network for Thoracic Diseases Detection and Segmentation. **IEEE Transactions on Medical Imaging**, v. 40, n. 8, p. 2042-2052, 2021. DOI: https://doi.org/10.1109/tmi.2021.3070847.  
<sub>`Lian et al. 2021` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; código em src/ · ChestX-Det (5C.2c)</sub>

LOSHCHILOV, I.; HUTTER, F. Decoupled weight decay regularization. *In*: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2019. **Proceedings** [...]. 2019. Disponível em: https://arxiv.org/abs/1711.05101. Acesso em: 11 dez. 2026.  
<sub>`Loshchilov & Hutter 2019` · conferida: página conferida (HTTP 200), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · AdamW; a página do arXiv registra "Published as a conference paper at ICLR 2019"</sub>

LUNDBERG, S. M. *et al.* From local explanations to global understanding with explainable AI for trees. **Nature Machine Intelligence**, v. 2, n. 1, p. 56-67, 2020. DOI: https://doi.org/10.1038/s42256-019-0138-9.  
<sub>`Lundberg et al. 2020` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 05, 05b, 05c; código em src/ · TreeSHAP · PDF em `explore/`</sub>

LUNDBERG, S.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2017. **Advances in Neural Information Processing Systems** 30. Curran Associates, 2017. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Lundberg & Lee 2017` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 05, 05b; código em src/ · SHAP · PDF em `explore/`</sub>

MACHADO, G. M.; OLIVEIRA, M. M.; FERNANDES, L. A Physiologically-based Model for Simulation of Color Vision Deficiency. **IEEE Transactions on Visualization and Computer Graphics**, v. 15, n. 6, p. 1291-1298, 2009. DOI: https://doi.org/10.1109/tvcg.2009.113.  
<sub>`Machado, Oliveira & Fernandes 2009` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; docs/identidade_visual/MANUAL_IDENTIDADE_VISUAL; docs/identidade_visual/TOKENS_GERADOS · simulação de daltonismo (7.7)</sub>

MCKINNEY, W. Data Structures for Statistical Computing in Python. *In*: PYTHON IN SCIENCE CONFERENCE, 2010. **Proceedings** [...]. SciPy, 2010. p. 56-61. DOI: https://doi.org/10.25080/majora-92bf1922-00a.  
<sub>`McKinney 2010` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · pandas</sub>

MICIKEVICIUS, P. *et al.* Mixed precision training. *In*: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2018. **Proceedings** [...]. 2018. Disponível em: https://arxiv.org/abs/1710.03740. Acesso em: 11 dez. 2026.  
<sub>`Micikevicius et al. 2018` · conferida: arXiv 1710.03740 ("Published as a conference paper at ICLR 2018"), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · precisão mista</sub>

MILANI FARD, M. *et al.* Launch and Iterate: Reducing Prediction Churn. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2016. **Advances in Neural Information Processing Systems** 29. Curran Associates, 2016. p. 3179-3187. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2016/hash/dc5c768b5dc76a084531934b34601977-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Milani Fard et al. 2016` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 10 · instabilidade de predição (5.3)</sub>

MITCHELL, M. *et al.* Model Cards for Model Reporting. *In*: CONFERENCE ON FAIRNESS, ACCOUNTABILITY, AND TRANSPARENCY, 2019. **Proceedings** [...]. ACM, 2019. p. 220-229. DOI: https://doi.org/10.1145/3287560.3287596.  
<sub>`Mitchell et al. 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: notebooks 04c · model cards</sub>

MOLNAR, C. **Interpretable machine learning**: a guide for making black box models explainable. 3. ed. 2025. Disponível em: https://christophm.github.io/interpretable-ml-book/. Acesso em: 11 dez. 2026.  
<sub>`Molnar 2025` · conferida: página conferida (HTTP 200), 2026-12-11 · aparece em: GLOSSARIO · livro on-line de explicabilidade (3.ª edição, de 2025-03-11, conferida no CHANGELOG da cópia em explore/) · links ou cópia em `explore/`</sub>

NADEAU, C.; BENGIO, Y. Inference for the Generalization Error. **Machine Learning**, v. 52, n. 3, p. 239-281, 2003. DOI: https://doi.org/10.1023/a:1024068626366.  
<sub>`Nadeau & Bengio 2003` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 03, 04, 14; código em src/ · teste t corrigido; IC corrigido (8.1)</sub>

NISSA, N.; JAMWAL, S.; NESHAT, M. A Technical Comparative Heart Disease Prediction Framework Using Boosting Ensemble Techniques. **Computation**, v. 12, n. 1, art. 15, 2024. DOI: https://doi.org/10.3390/computation12010015.  
<sub>`Nissa et al. 2024` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO · predição cardíaca auditada · PDF em `explore/`</sub>

OJALA, M.; GARRIGA, G. C. Permutation Tests for Studying Classifier Performance. **Journal of Machine Learning Research**, v. 11, n. 62, p. 1833-1863, 2010. Disponível em: https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf. Acesso em: 11 dez. 2026.  
<sub>`Ojala & Garriga 2010` · conferida: OpenAlex, 2026-12-11 · aparece em: PLANO_DESENVOLVIMENTO; notebooks 02 · testes de permutação</sub>

PASZKE, A. *et al.* PyTorch: An Imperative Style, High-Performance Deep Learning Library. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2019. **Advances in Neural Information Processing Systems** 32. Curran Associates, 2019. p. 8026-8037. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Paszke et al. 2019` · conferida: OpenAlex, 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · PyTorch</sub>

PEDREGOSA, F. *et al.* Scikit-learn: machine learning in Python. **Journal of Machine Learning Research**, v. 12, n. 85, p. 2825-2830, 2011. Disponível em: https://jmlr.org/papers/v12/pedregosa11a.html. Acesso em: 11 dez. 2026.  
<sub>`Pedregosa et al. 2011` · conferida: página do JMLR (12(85):2825-2830, 2011) (HTTP 200), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · scikit-learn</sub>

PEDUZZI, P. *et al.* A simulation study of the number of events per variable in logistic regression analysis. **Journal of Clinical Epidemiology**, v. 49, n. 12, p. 1373-1379, 1996. DOI: https://doi.org/10.1016/s0895-4356(96)00236-3.  
<sub>`Peduzzi et al. 1996` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; PERGUNTAS_E_RESPOSTAS · eventos por variável</sub>

PHAM, H. H. *et al.* PediCXR: An open, large-scale chest radiograph dataset for interpretation of common thoracic diseases in children. **Scientific Data**, v. 10, n. 1, art. 240, 2023. DOI: https://doi.org/10.1038/s41597-023-02102-5.  
<sub>`Pham et al. 2023` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: NOTAS_ARTIGO · artigo do VinDr-PCXR</sub>

PINEAU, J. *et al.* Improving reproducibility in machine learning research (a report from the NeurIPS 2019 Reproducibility Program). **Journal of Machine Learning Research**, v. 22, n. 164, p. 1-20, 2021. Disponível em: https://jmlr.org/papers/v22/20-303.html. Acesso em: 11 dez. 2026.  
<sub>`Pineau et al. 2021` · conferida: página do JMLR (22(164):1-20, 2021) (HTTP 200), 2026-12-11 · aparece em: NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; código em src/ · lista de reprodutibilidade (8.3)</sub>

PLATT, J. C. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *In*: SMOLA, A. J. *et al.* (ed.). **Advances in large margin classifiers**. [S. l.]: MIT Press, 2000. p. 61-74.  
<sub>`Platt 2000` · conferida: OpenAlex (capítulo) e Open Library (Advances in Large Margin Classifiers, org. Smola, MIT Press, 2000), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 04a; código em src/ · recalibração de Platt</sub>

PROKHORENKOVA, L. *et al.* CatBoost: unbiased boosting with categorical features. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2018. **Advances in Neural Information Processing Systems** 31. Curran Associates, 2018. p. 6639-6649. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Prokhorenkova et al. 2018` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; notebooks 02, 03b; código em src/ · CatBoost · PDF em `explore/`</sub>

REIS, E. P. *et al.* BRAX, Brazilian labeled chest x-ray dataset. **Scientific Data**, v. 9, n. 1, art. 487, 2022. DOI: https://doi.org/10.1038/s41597-022-01608-8.  
<sub>`Reis et al. 2022` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO · BRAX (não usado; D5C.14)</sub>

RIBEIRO, M. T.; SINGH, S.; GUESTRIN, C. "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *In*: ACM SIGKDD INTERNATIONAL CONFERENCE ON KNOWLEDGE DISCOVERY AND DATA MINING, 2016. **Proceedings** [...]. ACM, 2016. p. 1135-1144. DOI: https://doi.org/10.1145/2939672.2939778.  
<sub>`Ribeiro, Singh & Guestrin 2016` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 06; código em src/ · LIME · PDF em `explore/`</sub>

RILEY, R. D. *et al.* Calculating the sample size required for developing a clinical prediction model. **BMJ**, v. 368, m441, 2020. DOI: https://doi.org/10.1136/bmj.m441.  
<sub>`Riley et al. 2020` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: NOTAS_ARTIGO · tamanho de amostra de modelos de predição</sub>

ROUGIER, N. P.; DROETTBOOM, M.; BOURNE, P. E. Ten Simple Rules for Better Figures. **PLoS Computational Biology**, v. 10, n. 9, e1003833, 2014. DOI: https://doi.org/10.1371/journal.pcbi.1003833.  
<sub>`Rougier, Droettboom & Bourne 2014` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 15 · regras para figuras (8.2)</sub>

SALEHI, M. *et al.* Automated detection of pneumonia cases using deep transfer learning with paediatric chest X-ray images. **The British Journal of Radiology**, v. 94, n. 1121, art. 20201263, 2021. DOI: https://doi.org/10.1259/bjr.20201263.  
<sub>`Salehi et al. 2021` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 07b, 13b; código em src/ · pneumonia auditada · PDF em `explore/`</sub>

SCULLEY, D. *et al.* Hidden technical debt in Machine learning systems. *In*: CONFERENCE ON NEURAL INFORMATION PROCESSING SYSTEMS, 2015. **Advances in Neural Information Processing Systems** 28. Curran Associates, 2015. p. 2503-2511. Disponível em: https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html. Acesso em: 11 dez. 2026.  
<sub>`Sculley et al. 2015` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; models/xray/adulto/model_card; models/xray/pediatrico/model_card; notebooks 02, 03, 04c; código em src/ · dívida técnica em sistemas de ML · PDF em `explore/`</sub>

SEABOLD, S.; PERKTOLD, J. Statsmodels: Econometric and Statistical Modeling with Python. *In*: PYTHON IN SCIENCE CONFERENCE, 2010. **Proceedings** [...]. SciPy, 2010. p. 92-96. DOI: https://doi.org/10.25080/majora-92bf1922-011.  
<sub>`Seabold & Perktold 2010` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · statsmodels</sub>

SEBASTIAN, N.; ANKAYARKANNI, B. Enhanced ResNet-50 with Multi-Feature Fusion for Robust Detection of Pneumonia in Chest X-Ray Images. **Diagnostics**, v. 15, n. 16, art. 2041, 2025. DOI: https://doi.org/10.3390/diagnostics15162041.  
<sub>`Sebastian & Ankayarkanni 2025` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 07, 07b, 08b, 09, 11, 13b; código em src/ · pneumonia auditada · PDF em `explore/`</sub>

SELVARAJU, R. R. *et al.* Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *In*: IEEE INTERNATIONAL CONFERENCE ON COMPUTER VISION (ICCV), 2017. **Proceedings** [...]. IEEE, 2017. p. 618-626. DOI: https://doi.org/10.1109/iccv.2017.74.  
<sub>`Selvaraju et al. 2017` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 12; código em src/ · Grad-CAM</sub>

SHAVKATOVICH BURIBOEV, A.; ABDUVAITOV, A.; JEON, H. S. Binary Classification of Pneumonia in Chest X-Ray Images Using Modified Contrast-Limited Adaptive Histogram Equalization Algorithm. **Sensors**, v. 25, n. 13, art. 3976, 2025. DOI: https://doi.org/10.3390/s25133976.  
<sub>`Buriboev et al. 2025` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 08, 09b, 11 · pneumonia auditada (CLAHE) · PDF em `explore/`</sub>

SHIH, G. *et al.* Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia. **Radiology: Artificial Intelligence**, v. 1, n. 1, e180041, 2019. DOI: https://doi.org/10.1148/ryai.2019180041.  
<sub>`Shih et al. 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 13, 13c, 13e; código em src/ · anotações do RSNA · PDF em `explore/`</sub>

SHORTEN, C.; KHOSHGOFTAAR, T. M. A survey on Image Data Augmentation for Deep Learning. **Journal of Big Data**, v. 6, n. 1, art. 60, 2019. DOI: https://doi.org/10.1186/s40537-019-0197-0.  
<sub>`Shorten & Khoshgoftaar 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 07, 08b, 11b, 11c; código em src/ · revisão de aumentação de dados · PDF em `explore/`</sub>

STEYERBERG, E. W. **Clinical Prediction Models**: A Practical Approach to Development, Validation, and Updating. 2. ed. Cham: Springer, 2019. DOI: https://doi.org/10.1007/978-3-030-16399-0.  
<sub>`Steyerberg 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 04a, 04c; código em src/ · modelos de predição clínica; recalibração (7.8c)</sub>

SUMMERS, C.; DINNEEN, M. J. Nondeterminism and Instability in Neural Network Optimization. *In*: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 2021. **Proceedings** [...]. 2021. p. 9913-9922. Disponível em: http://proceedings.mlr.press/v139/summers21a/summers21a.pdf. Acesso em: 11 dez. 2026.  
<sub>`Summers & Dinneen 2021` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 10 · instabilidade entre sementes (5.3)</sub>

SUN, X.; XU, W. Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves. **IEEE Signal Processing Letters**, v. 21, n. 11, p. 1389-1393, 2014. DOI: https://doi.org/10.1109/lsp.2014.2337313.  
<sub>`Sun & Xu 2014` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 04; código em src/ · DeLong rápido</sub>

TAN, M.; LE, Q. V. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *In*: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 2019. **Proceedings** [...]. 2019. Disponível em: https://proceedings.mlr.press/v97/tan19a.html. Acesso em: 11 dez. 2026.  
<sub>`Tan & Le 2019` · conferida: OpenAlex, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 08b, 10; código em src/ · EfficientNet · PDF em `explore/`</sub>

TEJANI, A. S. *et al.* Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. **Radiology: Artificial Intelligence**, v. 6, n. 4, e240300, 2024. DOI: https://doi.org/10.1148/ryai.240300.  
<sub>`Tejani et al. 2024` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: NOTAS_ARTIGO; notebooks 14 · CLAIM 2024</sub>

TERPILOWSKI, M. scikit-posthocs: Pairwise multiple comparison tests in Python. **Journal of Open Source Software**, v. 4, n. 36, art. 1169, 2019. DOI: https://doi.org/10.21105/joss.01169.  
<sub>`Terpilowski 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · scikit-posthocs</sub>

TUKEY, J. W. **Exploratory data analysis**. Reading, MA: Addison-Wesley, 1977.  
<sub>`Tukey 1977` · conferida: Open Library (Addison-Wesley, Reading, MA; 1970 é a edição preliminar) (HTTP 200), 2026-12-11 · aparece em: notebooks 01 · cercas do boxplot (1.1)</sub>

UPADHYAYULA, S. K.; POTHUGUNTA, R. Harnessing Transformer Models for Cardiovascular Disease Prediction: A Comparison with Conventional Methods. **medRxiv**, 2025. Preprint. DOI: https://doi.org/10.1101/2025.08.03.25332878.  
<sub>`Upadhyayula & Pothugunta 2025` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 04b; código em src/ · predição cardíaca auditada (vazamento) · PDF em `explore/`</sub>

VAN CALSTER, B. *et al.* Calibration: the Achilles heel of predictive analytics. **BMC Medicine**, v. 17, n. 1, art. 230, 2019. DOI: https://doi.org/10.1186/s12916-019-1466-7.  
<sub>`Van Calster et al. 2019` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 04a, 04c; código em src/ · calibração</sub>

VARMA, S.; SIMON, R. Bias in error estimation when using cross-validation for model selection. **BMC Bioinformatics**, v. 7, n. 1, art. 91, 2006. DOI: https://doi.org/10.1186/1471-2105-7-91.  
<sub>`Varma & Simon 2006` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 03, 04b, 04c; código em src/ · viés de escolher e avaliar nos mesmos dados</sub>

VERGOUWE, Y. *et al.* Substantial effective sample sizes were required for external validation studies of predictive logistic regression models. **Journal of Clinical Epidemiology**, v. 58, n. 5, p. 475-483, 2005. DOI: https://doi.org/10.1016/j.jclinepi.2004.06.017.  
<sub>`Vergouwe et al. 2005` · conferida: Crossref, 2026-12-11 · aparece em: NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; código em src/ · tamanho de amostra da validação externa (7.8c)</sub>

VIRTANEN, P. *et al.* SciPy 1.0: fundamental algorithms for scientific computing in Python. **Nature Methods**, v. 17, n. 3, p. 261-272, 2020. DOI: https://doi.org/10.1038/s41592-019-0686-2.  
<sub>`Virtanen et al. 2020` · conferida: Crossref, 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · SciPy</sub>

WANG, X. *et al.* ChestX-Ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. *In*: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2017. **Proceedings** [...]. IEEE, 2017. p. 3462-3471. DOI: https://doi.org/10.1109/cvpr.2017.369.  
<sub>`Wang et al. 2017` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · NIH ChestX-ray14 (origem das imagens do RSNA)</sub>

WASKOM, M. seaborn: statistical data visualization. **Journal of Open Source Software**, v. 6, n. 60, art. 3021, 2021. DOI: https://doi.org/10.21105/joss.03021.  
<sub>`Waskom 2021` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: não citada nos documentos (só no acervo) · seaborn</sub>

WILSON, E. B. Probable Inference, the Law of Succession, and Statistical Inference. **Journal of the American Statistical Association**, v. 22, n. 158, p. 209-212, 1927. DOI: https://doi.org/10.1080/01621459.1927.10502953.  
<sub>`Wilson 1927` · conferida: Crossref, 2026-12-11 · aparece em: código em src/ · intervalo de Wilson (8.1)</sub>

WOHLIN, C. *et al.* **Experimentation in Software Engineering** Berlin: Springer, 2012. DOI: https://doi.org/10.1007/978-3-642-29044-2.  
<sub>`Wohlin et al. 2012` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; LIMITACOES_E_AMEACAS; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO · ameaças à validade (8.3)</sub>

YEO, I.-K.; JOHNSON, R. A. A new family of power transformations to improve normality or symmetry. **Biometrika**, v. 87, n. 4, p. 954-959, 2000. DOI: https://doi.org/10.1093/biomet/87.4.954.  
<sub>`Yeo & Johnson 2000` · conferida: Crossref (DOI) e Semantic Scholar (o Crossref omite o segundo autor), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 02 · transformação Yeo-Johnson</sub>

YOUDEN, W. J. Index for rating diagnostic tests. **Cancer**, v. 3, n. 1, p. 32-35, 1950. DOI: https://doi.org/10.1002/1097-0142(1950)3:1<32::aid-cncr2820030106>3.0.co;2-3.  
<sub>`Youden 1950` · conferida: Crossref, 2026-12-11 · aparece em: notebooks 04a; código em src/ · índice de Youden</sub>

YOUSSEF, A. *et al.* External validation of AI models in health should be replaced with recurring local validation. **Nature Medicine**, v. 29, n. 11, p. 2686-2687, 2023. DOI: https://doi.org/10.1038/s41591-023-02540-z.  
<sub>`Youssef et al. 2023` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; código em src/ · validação local recorrente (7.8c)</sub>

ZECH, J. R. *et al.* Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. **PLOS Medicine**, v. 15, n. 11, e1002683, 2018. DOI: https://doi.org/10.1371/journal.pmed.1002683.  
<sub>`Zech et al. 2018` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; PLANO_DESENVOLVIMENTO; notebooks 10, 13f, 13g; código em src/ · generalização entre hospitais</sub>

ZEILER, M. D.; FERGUS, R. Visualizing and Understanding Convolutional Networks. *In*: **Computer Vision – ECCV 2014**. Springer, 2014. p. 818-833. DOI: https://doi.org/10.1007/978-3-319-10590-1_53.  
<sub>`Zeiler & Fergus 2014` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 12; código em src/ · visualização de CNNs; oclusão</sub>

ZHANG, C. *et al.* Understanding deep learning requires rethinking generalization. *In*: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2017. **Proceedings** [...]. 2017. Disponível em: https://arxiv.org/abs/1611.03530. Acesso em: 11 dez. 2026.  
<sub>`Zhang et al. 2017` · conferida: página conferida (HTTP 200), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; notebooks 09 · redes decoram rótulos aleatórios (5.1); a página do arXiv registra "Published in ICLR 2017"</sub>

ZHANG, L. *et al.* Generalizing Deep Learning for Medical Image Segmentation to Unseen Domains via Deep Stacked Transformation. **IEEE Transactions on Medical Imaging**, v. 39, n. 7, p. 2531-2540, 2020. DOI: https://doi.org/10.1109/tmi.2020.2973595.  
<sub>`Zhang et al. 2020` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; código em src/ · aumentação empilhada para hospitais não vistos (5C.2d)</sub>

ZHAO, H. *et al.* Pyramid Scene Parsing Network. *In*: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2017. **Proceedings** [...]. IEEE, 2017. p. 6230-6239. DOI: https://doi.org/10.1109/cvpr.2017.660.  
<sub>`Zhao et al. 2017` · conferida: Crossref + OpenAlex (páginas), 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; código em src/ · PSPNet (5C.2c)</sub>

ZHONG, Z. *et al.* Random Erasing Data Augmentation. **Proceedings of the AAAI Conference on Artificial Intelligence**, v. 34, n. 07, p. 13001-13008, 2020. DOI: https://doi.org/10.1609/aaai.v34i07.7000.  
<sub>`Zhong et al. 2020` · conferida: Crossref, 2026-12-11 · aparece em: GLOSSARIO; NOTAS_ARTIGO; código em src/ · random erasing (5.4b, 5.4c)</sub>

ZUIDERVELD, K. Contrast limited adaptive histogram equalization. *In*: HECKBERT, P. S. (ed.). **Graphics gems IV**. Elsevier, 1994. p. 474-485. DOI: https://doi.org/10.1016/B978-0-12-336156-1.50061-6.  
<sub>`Zuiderveld 1994` · conferida: Crossref (DOI, p. 474-485) e Open Library (Graphics Gems IV, org. Paul Heckbert), 2026-12-11 · aparece em: GLOSSARIO; notebooks 08, 09b; código em src/ · CLAHE (4.3, 5.2) · PDF em `explore/`</sub>


## 2. Bases de dados

BANSAL, P. **Intel Image Classification**: image scene classification of multiclass. Kaggle, 2018. Conjunto de dados. Disponível em: https://www.kaggle.com/datasets/puneet6060/intel-image-classification. Acesso em: 11 dez. 2026.  
<sub>`Bansal 2018` · conferida: página conferida (HTTP 200), 2026-12-11 · paisagens como não radiografias do portão (7.12) · acesso: aberto (conta no Kaggle)</sub>

HEART disease dataset. Kaggle, 2019. Conjunto de dados publicado pelo usuário johnsmith88. Disponível em: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset. Acesso em: 11 dez. 2026.  
<sub>`Kaggle heart.csv` · conferida: página conferida (HTTP 200), 2026-12-11 · só para replicar o vazamento da literatura (2.6): é o Cleveland com 723 duplicatas · acesso: conta no Kaggle</sub>

JANOSI, A. *et al.* **Heart Disease**. UCI Machine Learning Repository, 1989. Conjunto de dados. DOI: https://doi.org/10.24432/C52P4X.  
<sub>`Janosi et al. 1989` · conferida: DataCite e página da UCI (citação recomendada: Janosi, Steinbrunn, Pfisterer e Detrano, 1989; doação em 1988), 2026-12-11 · UCI Heart Disease (Cleveland e outros 3 centros); módulo cardíaco; a UCI pede a citação com o ano de 1989 (doada em 1988) · acesso: aberto; CC BY 4.0</sub>

KERMANY, D.; ZHANG, K.; GOLDBAUM, M. **Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification**. Versão 2. Mendeley Data, 2018. Conjunto de dados. DOI: https://doi.org/10.17632/rscbjbr9sj.2.  
<sub>`Kermany, Zhang & Goldbaum 2018` · conferida: DataCite (DOI) e página do Mendeley Data (três autores; o DataCite registra só o primeiro), 2026-12-11 · Chest X-Ray (Kermany): radiografias pediátricas; usada pela cópia do Kaggle paultimothymooney/chest-xray-pneumonia · acesso: aberto; CC BY 4.0</sub>

LI, F.-F. *et al.* **Caltech 101**. Versão 1.0. CaltechDATA, 2022. Conjunto de dados. DOI: https://doi.org/10.22002/D1.20086.  
<sub>`Li et al. 2022` · conferida: DataCite, 2026-12-11 · Caltech-101 (versão do CaltechDATA): não radiografias do portão (7.12) · acesso: aberto</sub>

PHAM, H. H.; TRAN, T. T.; NGUYEN, H. Q. **VinDr-PCXR**: An open, large-scale pediatric chest X-ray dataset for interpretation of common thoracic diseases. Versão 1.0.0. PhysioNet, 2022. Conjunto de dados. DOI: https://doi.org/10.13026/k8qc-na36.  
<sub>`Pham et al. 2022` · conferida: DataCite, 2026-12-11 · VinDr-PCXR 1.0.0 (PhysioNet): hospital novo do módulo pediátrico · acesso: conta no PhysioNet e termo de uso (Restricted Health Data Use Agreement 1.5.0)</sub>

RADIOLOGICAL SOCIETY OF NORTH AMERICA. **RSNA Pneumonia Detection Challenge (2018)**: mapeamento para o NIH ChestX-ray14, anotações adjudicadas e DICOMs. RSNA, 2018. Disponível em: https://www.rsna.org/rsnai/ai-image-challenge/rsna-pneumonia-detection-challenge-2018. Acesso em: 11 dez. 2026.  
<sub>`RSNA 2018b` · conferida: página conferida (HTTP 200), 2026-12-11 · pacientes reais e teste novo do adulto (5.9a) · acesso: download manual pela página da RSNA</sub>

RADIOLOGICAL SOCIETY OF NORTH AMERICA. **RSNA Pneumonia Detection Challenge**. Kaggle, 2018. Competição e conjunto de dados. Disponível em: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge. Acesso em: 11 dez. 2026.  
<sub>`RSNA 2018` · conferida: página conferida (HTTP 200), 2026-12-11 · validação externa e módulo adulto · acesso: aceitar as regras da competição; imagens não podem ser redistribuídas</sub>

REIS, E. P. *et al.* **BRAX, a Brazilian labeled chest X-ray dataset**. Versão 1.1.0. PhysioNet, 2022. Conjunto de dados. DOI: https://doi.org/10.13026/grwk-yh18.  
<sub>`Reis 2022` · conferida: DataCite (busca pelo título), 2026-12-11 · BRAX (PhysioNet): previsto, não usado (D5C.14) · acesso: credenciamento no PhysioNet (Credentialed Health Data License 1.5.0)</sub>


## 3. Normas, diretrizes e regulação

ASSOCIAÇÃO BRASILEIRA DE NORMAS TÉCNICAS. **NBR 14724**: informação e documentação: trabalhos acadêmicos: apresentação. Rio de Janeiro: ABNT, 2024.  
<sub>`ABNT 2024` · conferida: edição vigente em guias de bibliotecas universitárias (NBR 14724, 4.ª ed., 16 dez. 2024; NBR 6023, 3.ª ed., 21 maio 2025), 2026-12-11 · apresentação do TCC; figuras sem título interno (8.2)</sub>

ASSOCIAÇÃO BRASILEIRA DE NORMAS TÉCNICAS. **NBR 6023**: informação e documentação: referências: elaboração. Rio de Janeiro: ABNT, 2025.  
<sub>`ABNT 2025` · conferida: edição vigente em guias de bibliotecas universitárias (NBR 14724, 4.ª ed., 16 dez. 2024; NBR 6023, 3.ª ed., 21 maio 2025), 2026-12-11 · formato deste documento (8.4)</sub>

BRASIL. Agência Nacional de Vigilância Sanitária. Resolução de Diretoria Colegiada - RDC nº 657, de 24 de março de 2022. Dispõe sobre a regularização de software como dispositivo médico (Software as a Medical Device - SaMD). **Diário Oficial da União**: n. 61, Brasília, DF, 30 mar. 2022. Disponível em: https://www.in.gov.br/en/web/dou/-/resolucao-de-diretoria-colegiada-rdc-n-657-de-24-de-marco-de-2022-389603457. Acesso em: 11 dez. 2026.  
<sub>`Brasil 2022a` · conferida: texto compilado e perguntas e respostas da ANVISA (DOU n. 61, de 30 mar. 2022) (HTTP 200), 2026-12-11 · caminho até o produto (regulação)</sub>

BRASIL. Agência Nacional de Vigilância Sanitária. Resolução de Diretoria Colegiada - RDC nº 751, de 15 de setembro de 2022. Dispõe sobre a classificação de risco, os regimes de notificação e de registro, e os requisitos de rotulagem e instruções de uso de dispositivos médicos. **Diário Oficial da União**: seção 1, Brasília, DF, n. 180, p. 172, 21 set. 2022. Disponível em: https://www.in.gov.br/en/web/dou/-/resolucao-de-diretoria-colegiada-rdc-n-751-de-15-de-setembro-de-2022-430797145. Acesso em: 11 dez. 2026.  
<sub>`Brasil 2022b` · conferida: texto compilado da ANVISA (DOU n. 180, seção 1, p. 172, de 21 set. 2022) (HTTP 200), 2026-12-11 · caminho até o produto (regulação)</sub>

INTERNATIONAL ELECTROTECHNICAL COMMISSION. **IEC 62304:2006+AMD1:2015**: medical device software: software life cycle processes. [S. l.]: IEC, 2015.  
<sub>`IEC 62304` · conferida: página conferida (HTTP 200), 2026-12-11 · caminho até o produto</sub>

INTERNATIONAL ELECTROTECHNICAL COMMISSION. **IEC 62366-1:2015+AMD1:2020**: medical devices: part 1: application of usability engineering to medical devices. [S. l.]: IEC, 2020.  
<sub>`IEC 62366` · conferida: página conferida (HTTP 200), 2026-12-11 · caminho até o produto</sub>

INTERNATIONAL ORGANIZATION FOR STANDARDIZATION. **ISO 13485:2016**: medical devices: quality management systems: requirements for regulatory purposes. [S. l.]: ISO, 2016.  
<sub>`ISO 13485` · conferida: páginas oficiais da ISO (iso.org barra robôs) (HTTP 200), 2026-12-11 · caminho até o produto</sub>

INTERNATIONAL ORGANIZATION FOR STANDARDIZATION. **ISO 14971:2019**: medical devices: application of risk management to medical devices. [S. l.]: ISO, 2019.  
<sub>`ISO 14971` · conferida: páginas oficiais da ISO (iso.org barra robôs) (HTTP 200), 2026-12-11 · caminho até o produto</sub>

NATIONAL ELECTRICAL MANUFACTURERS ASSOCIATION. **Digital Imaging and Communications in Medicine (DICOM)**: PS3.3, information object definitions. NEMA, [2025]. Disponível em: https://dicom.nema.org/medical/dicom/current/output/html/part03.html. Acesso em: 11 dez. 2026.  
<sub>`NEMA PS3.3` · conferida: página conferida (HTTP 200), 2026-12-11 · campos Modality e Body Part Examined do portão (7.12)</sub>

WORLD WIDE WEB CONSORTIUM. **Understanding WCAG 2.2**. W3C, 2023. Disponível em: https://www.w3.org/WAI/WCAG22/Understanding/. Acesso em: 11 dez. 2026.  
<sub>`W3C 2023b` · conferida: página conferida (HTTP 200), 2026-12-11 · critérios 1.4.4, 1.4.10, 1.4.12, 2.1.4, 2.4.11, 2.5.8 (7.9)</sub>

WORLD WIDE WEB CONSORTIUM. **Web Content Accessibility Guidelines (WCAG) 2.2**. W3C, 2023. Recomendação W3C. Disponível em: https://www.w3.org/TR/WCAG22/. Acesso em: 11 dez. 2026.  
<sub>`W3C 2023` · conferida: página conferida (HTTP 200), 2026-12-11 · acessibilidade da interface (7.9, 7.11)</sub>


## 4. Páginas, ferramentas e termos de uso

BRAILLE INSTITUTE OF AMERICA. **Atkinson Hyperlegible Next**. Fonte tipográfica. Braille Institute, [2025]. Disponível em: https://www.brailleinstitute.org/freefont/. Acesso em: 11 dez. 2026.  
<sub>`Braille Institute` · conferida: página conferida (HTTP 200), 2026-12-11 · fonte para baixa visão (7.7)</sub>

DEQUE SYSTEMS. **axe-core**: accessibility engine for automated web UI testing. Versão 4. Deque Systems, [2025]. Disponível em: https://github.com/dequelabs/axe-core. Acesso em: 11 dez. 2026.  
<sub>`Deque Systems` · conferida: página conferida (HTTP 200), 2026-12-11 · testes automáticos de acessibilidade (7.9, 7.10)</sub>

KUHN, M.; JOHNSON, K. **Feature engineering and selection**: a practical approach for predictive models. [S. l.]: Chapman and Hall/CRC, 2019. Disponível em: http://feat.engineering. Acesso em: 11 dez. 2026.  
<sub>`Kuhn & Johnson 2019` · conferida: Open Library (Chapman and Hall/CRC, 2019) e página do livro (HTTP 200), 2026-12-11 · leitura de apoio (só em explore/, não citada nos documentos) · links ou cópia em `explore/`</sub>

NIELSEN, J. **10 usability heuristics for user interface design**. Nielsen Norman Group, 24 abr. 1994. Disponível em: https://www.nngroup.com/articles/ten-usability-heuristics/. Acesso em: 11 dez. 2026.  
<sub>`Nielsen 1994` · conferida: página da Nielsen Norman Group (publicado em 24 abr. 1994) (HTTP 200), 2026-12-11 · auditoria de UX (7.11)</sub>

NV ACCESS. **NVDA**: NonVisual Desktop Access. Leitor de tela. NV Access, [2025]. Disponível em: https://www.nvaccess.org/. Acesso em: 11 dez. 2026.  
<sub>`NV Access` · conferida: página conferida (HTTP 200), 2026-12-11 · roteiro com leitor de tela (7.9)</sub>

OTTOSSON, B. **A perceptual color space for image processing**. 2020. Disponível em: https://bottosson.github.io/posts/oklab/. Acesso em: 11 dez. 2026.  
<sub>`Ottosson 2020` · conferida: página conferida (HTTP 200), 2026-12-11 · OKLab, base dos tokens de cor (7.7)</sub>

PHYSIONET. **PhysioNet Restricted Health Data License 1.5.0**. PhysioNet, [2024]. Disponível em: https://physionet.org/about/licenses/physionet-restricted-health-data-license-150/. Acesso em: 11 dez. 2026.  
<sub>`PhysioNet DUA` · conferida: página conferida (HTTP 200), 2026-12-11 · termo assinado para o VinDr-PCXR em 2026-11-30 (nas NOTAS chamado de Restricted Health Data Use Agreement 1.5.0)</sub>


## 5. Software e bibliotecas

Versões exatas: `uv.lock` (Python) e `web/package-lock.json` (interface). A coluna "referência" aponta a publicação que os autores pedem que se cite, quando existe.

| software | versão | uso no projeto | endereço | referência |
|---|---|---|---|---|
| python | 3.12 | linguagem (3.12) | https://www.python.org | — |
| uv | — | ambiente e travamento das versões (uv.lock) | https://docs.astral.sh/uv/ | — |
| numpy | 2.5.4 | cálculo numérico | https://numpy.org | Harris et al. 2020 |
| pandas | 3.1.1 | tabelas | https://pandas.pydata.org | McKinney 2010 |
| scipy | 1.18.1 | estatística | https://scipy.org | Virtanen et al. 2020 |
| scikit-learn | 1.9.1 | modelos tabulares, validação cruzada, calibração | https://scikit-learn.org | Pedregosa et al. 2011 |
| statsmodels | 0.15.0 | estatística (testes, LOWESS) | https://www.statsmodels.org | Seabold & Perktold 2010 |
| scikit-posthocs | 0.17.1 | testes post hoc (Nemenyi) | https://github.com/maximtrp/scikit-posthocs | Terpilowski 2019 |
| imbalanced-learn | 0.14.2 | SMOTE na replicação do vazamento (2.6) | https://imbalanced-learn.org | Lemaître, Nogueira & Aridas 2017 |
| xgboost | 3.4.1 | XGBoost | https://xgboost.readthedocs.io | Chen & Guestrin 2016 |
| lightgbm | 4.7.0 | LightGBM | https://lightgbm.readthedocs.io | Ke et al. 2017 |
| catboost | 1.2.10 | CatBoost | https://catboost.ai | Prokhorenkova et al. 2018 |
| optuna | 5.0.0 | busca de hiperparâmetros | https://optuna.org | Akiba et al. 2019 |
| shap | 0.54.1 | SHAP | https://github.com/shap/shap | Lundberg & Lee 2017 |
| lime | 0.2.0.1 | LIME | https://github.com/marcotcr/lime | Ribeiro, Singh & Guestrin 2016 |
| matplotlib | 3.11.2 | figuras | https://matplotlib.org | Hunter 2007 |
| seaborn | 0.13.2 | figuras estatísticas | https://seaborn.pydata.org | Waskom 2021 |
| torch | 2.11.0+cu128 | redes neurais (CUDA 12.8) | https://pytorch.org | Paszke et al. 2019 |
| torchvision | 0.26.0+cu128 | EfficientNet-B0, ResNet-50, DenseNet-121 e pesos ImageNet | https://pytorch.org/vision | Paszke et al. 2019 |
| torchxrayvision | 1.5.7 | rede e segmentação pré-treinadas em radiografias (5C) | https://github.com/mlmed/torchxrayvision | Cohen et al. 2022 |
| grad-cam | 1.5.7 | Grad-CAM | https://github.com/jacobgil/pytorch-grad-cam | Selvaraju et al. 2017 |
| opencv-python-headless | 5.0.0.93 | CLAHE e processamento de imagem | https://opencv.org | Zuiderveld 1994 |
| pydicom | 3.0.2 | leitura de DICOM (RSNA, VinDr) | https://pydicom.github.io | — |
| pylibjpeg | 2.1.0 | decodificação JPEG dos DICOM do VinDr | https://github.com/pydicom/pylibjpeg | — |
| pillow | 13.0.0 | leitura de imagens | https://python-pillow.org | — |
| imagehash | 4.3.2 | duplicatas por hash perceptual | https://github.com/JohannesBuchner/imagehash | — |
| jupyterlab | 4.6.6 | notebooks | https://jupyter.org | Kluyver et al. 2016 |
| streamlit | 1.67.0 | interface da versão beta (7.2) | https://streamlit.io | — |
| fastapi | 0.165.1 | API local da ferramenta | https://fastapi.tiangolo.com | — |
| uvicorn | 0.54.0 | servidor da API | https://www.uvicorn.org | — |
| pydantic | 2.14.3 | validação das entradas da API | https://docs.pydantic.dev | — |
| pytest | 9.2.0 | testes Python | https://pytest.org | — |
| ruff | 0.17.4 | estilo e erros do código | https://docs.astral.sh/ruff/ | — |
| react | 19.3.1 | interface web | https://react.dev | — |
| vite | 8.4.1 | empacotamento da interface | https://vite.dev | — |
| tailwindcss | 4.3.5 | estilos | https://tailwindcss.com | — |
| @radix-ui/react-select | 2.4.1 | componentes acessíveis (Radix) | https://www.radix-ui.com | — |
| typescript | 7.0.2 | linguagem da interface | https://www.typescriptlang.org | — |
| vitest | 5.1.2 | testes de componentes | https://vitest.dev | — |
| @playwright/test | 1.57.0 | testes de ponta a ponta e prints (Edge) | https://playwright.dev | — |
| axe-core | 4.14.1 | testes automáticos de acessibilidade | https://github.com/dequelabs/axe-core | Deque Systems |
| @fontsource-variable/atkinson-hyperlegible-next | 5.3.0 | fonte para baixa visão, embutida | https://fontsource.org | Braille Institute |
| @fontsource-variable/ibm-plex-sans | 5.3.0 | fonte da interface, embutida | https://www.ibm.com/plex/ | — |
| lucide-react | 1.87.0 | ícones | https://lucide.dev | — |

### Modelos pré-treinados

| modelo | uso | onde obter | referência |
|---|---|---|---|
| ImageNet (torchvision) | pesos iniciais da EfficientNet-B0, ResNet-50 e DenseNet-121 (Fase 5) | https://pytorch.org/vision/stable/models.html | Tan & Le 2019; He et al. 2016; Huang et al. 2017 |
| TorchXRayVision DenseNet-121 "all" | rede pré-treinada em radiografias de vários hospitais (5C); SHA-256 conferido ao carregar | https://github.com/mlmed/torchxrayvision | Cohen et al. 2022 |
| TorchXRayVision PSPNet | segmentação dos pulmões para o recorte (5C.2c) | https://github.com/mlmed/torchxrayvision | Zhao et al. 2017; Lian et al. 2021 |

## 6. Acervo da pasta `explore/`

Arquivos de leitura juntados pelo discente (fora do git). Cada um aponta a referência acima ou diz por que não tem uma.

| arquivo | referência |
|---|---|
| `1. Visão Computacional e Deep Learning (Transfer Learning e Redes Neurais Convolucionais)/1512.03385v1.pdf` | `He et al. 2016` |
| `1. Visão Computacional e Deep Learning (Transfer Learning e Redes Neurais Convolucionais)/1608.06993v5.pdf` | `Huang et al. 2017` |
| `1. Visão Computacional e Deep Learning (Transfer Learning e Redes Neurais Convolucionais)/1905.11946v5.pdf` | `Tan & Le 2019` |
| `1. Visão Computacional e Deep Learning (Transfer Learning e Redes Neurais Convolucionais)/Deep_Learning_Book_Pages.txt` | `Goodfellow, Bengio & Courville 2016` |
| `2. Machine Learning Tabular e Algoritmos de Boosting/1603.02754v3.pdf` | `Chen & Guestrin 2016` |
| `2. Machine Learning Tabular e Algoritmos de Boosting/1706.09516v5.pdf` | `Prokhorenkova et al. 2018` |
| `2. Machine Learning Tabular e Algoritmos de Boosting/A_1010933404324.pdf` | `Breiman 2001` |
| `2. Machine Learning Tabular e Algoritmos de Boosting/BF00994018.pdf` | `Cortes & Vapnik 1995` |
| `2. Machine Learning Tabular e Algoritmos de Boosting/NIPS-2017-lightgbm-a-highly-efficient-gradient-boosting-decision-tree-Paper.pdf` | `Ke et al. 2017` |
| `3. Explicabilidade e Interpretabilidade (XAI)/1602.04938v3.pdf` | `Ribeiro, Singh & Guestrin 2016` |
| `3. Explicabilidade e Interpretabilidade (XAI)/1705.07874v2.pdf` | `Lundberg & Lee 2017` |
| `3. Explicabilidade e Interpretabilidade (XAI)/interpretable-ml-book-master.zip` | `Molnar 2025` |
| `3. Explicabilidade e Interpretabilidade (XAI)/interpretable-ml-book-master/` | `Molnar 2025` (repositório do livro, extraído) |
| `3. Explicabilidade e Interpretabilidade (XAI)/link_interpretable-ml-book.txt` | link do livro de Molnar |
| `3. Explicabilidade e Interpretabilidade (XAI)/lundberg2020.pdf` | `Lundberg et al. 2020` |
| `4. Engenharia e Pré-Processamento de Dados/Links - Feature Engineering and Selection A Practical Approach for Predictive Models.txt` | `Kuhn & Johnson 2019` |
| `4. Engenharia e Pré-Processamento de Dados/s40537-019-0197-0.pdf` | `Shorten & Khoshgoftaar 2019` |
| `4. Engenharia e Pré-Processamento de Dados/zuiderveld1994.pdf` | `Zuiderveld 1994` |
| `5. Datasets Benchmark/1-s2.0-0002914989905249-main.pdf` | `Detrano et al. 1989` |
| `5. Datasets Benchmark/PIIS0092867418301545.pdf` | `Kermany et al. 2018` |
| `5. Datasets Benchmark/heart+disease.zip` | `Janosi et al. 1989` (arquivo da UCI) |
| `5. Datasets Benchmark/heart+disease/` | `Janosi et al. 1989` (arquivos da UCI extraídos: dados e documentação dos 4 centros) |
| `5. Datasets Benchmark/links.txt` | links do Kaggle (Kermany, RSNA) e da UCI; ver Conjuntos de dados |
| `5. Datasets Benchmark/shih-et-al-2019-augmenting-the-national-institutes-of-health-chest-radiograph-dataset-with-expert-annotations-of.pdf` | `Shih et al. 2019` |
| `6. Métricas de Avaliação Médica/altman1994.pdf` | `Altman & Bland 1994` |
| `6. Métricas de Avaliação Médica/fawcett2006.pdf` | `Fawcett 2006` |
| `6. Métricas de Avaliação Médica/s12864-019-6413-7.pdf` | `Chicco & Jurman 2020` |
| `7. Arquitetura de Software e Interfaces para Sistemas Médicos/3290605.3300334.pdf` | DOI 10.1145/3290605.3300334; não citado nos documentos (pendência opcional: trocar por Amershi et al. 2019) |
| `7. Arquitetura de Software e Interfaces para Sistemas Médicos/NIPS-2015-hidden-technical-debt-in-machine-learning-systems-Paper.pdf` | `Sculley et al. 2015` |
| `PROPOSTA-TRABALHO-TCCI.pdf` | proposta do próprio TCC I (não é referência) |
| `Referências na Proposta de Trabalho/13054_2024_Article_5005.pdf` | `Abgrall et al. 2024` |
| `Referências na Proposta de Trabalho/1602.04938v3.pdf` | cópia do LIME (Ribeiro, Singh & Guestrin 2016) |
| `Referências na Proposta de Trabalho/1705.07874v2.pdf` | cópia do SHAP (Lundberg & Lee 2017) |
| `Referências na Proposta de Trabalho/2025.08.03.25332878.full.pdf` | `Upadhyayula & Pothugunta 2025` |
| `Referências na Proposta de Trabalho/41512_2025_Article_213.pdf` | `Carriero et al. 2025` |
| `Referências na Proposta de Trabalho/Comparison_of_Xgboost_Random_Forest_and_Logistic_R.pdf` | da proposta do TCC I; não citado nos documentos |
| `Referências na Proposta de Trabalho/Enhancing_Pneumonia_Diagnosis_Through_AI_Interpretability_Comparative_Analysis_of_Pixel-Level_Interpretability_and_Grad-CAM_on_X-ray_Imaging_With_VGG19.pdf` | `Ennab et al. 2025` |
| `Referências na Proposta de Trabalho/[2206.15363] Why we do need Explainable AI for Healthcare.pdf` | `Cinà et al. 2022` |
| `Referências na Proposta de Trabalho/algorithms-18-00771.pdf` | `Ahmadian et al. 2025` |
| `Referências na Proposta de Trabalho/bjr.20201263.pdf` | `Salehi et al. 2021` |
| `Referências na Proposta de Trabalho/computation-12-00015.pdf` | `Nissa et al. 2024` |
| `Referências na Proposta de Trabalho/diagnostics-15-02041-v2.pdf` | `Sebastian & Ankayarkanni 2025` |
| `Referências na Proposta de Trabalho/journal.pone.0256630.pdf` | `Kundu et al. 2021` |
| `Referências na Proposta de Trabalho/s41598-025-09423-y.pdf` | `Alsabhan & Alfadhly 2025` |
| `Referências na Proposta de Trabalho/sensors-25-03976.pdf` | `Buriboev et al. 2025` |
| `applied-predictive-modeling-max-kuhn-kjell-johnson_1518.pdf` | `Kuhn & Johnson 2013` |

## Pendências [VERIFICAR]

Nenhuma.

---
156 referências conferidas, 0 pendentes. Busca feita em 2026-12-11.
