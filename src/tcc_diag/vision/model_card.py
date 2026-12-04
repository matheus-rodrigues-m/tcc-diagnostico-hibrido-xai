"""*Model card* dos módulos de raio-X, gerado a partir do manifesto (etapa 6.2).

Estrutura: os 10 itens da Tabela 1 de Abgrall et al. (2024, p. 5), "Top 10 must-knows for
clinicians using AI models": objetivo e escopo; estrutura do modelo; fonte dos dados; avaliação e
validação; limitações; integração clínica; equidade; aspectos regulatórios; manutenção e
auditoria; retorno e notificação.

O texto é **função do manifesto** (`render(manifest)`): um teste confere que o arquivo gravado é
igual ao gerado. Assim, número nenhum do card pode ficar desatualizado em relação ao artefato — o
problema encontrado no card cardíaco na 6.2, cujo SHA-256 ficou o da 2.5 depois do novo export da
2.5b (D6.5).
"""

from __future__ import annotations


def fmt(v, nd: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if v != v:  # NaN
        return "—"
    return f"{v:.{nd}f}".replace(".", ",")


def sci(v: float) -> str:
    """Notação científica com vírgula decimal (diferenças numéricas pequenas)."""
    return f"{v:.1e}".replace(".", ",")


def _pct(v) -> str:
    return f"{100 * v:.0f}%"


def _bullets(items) -> str:
    return "\n".join(f"- {s}" for s in items)


def _sub(items) -> str:
    return "\n".join(f"  - {s}" for s in items)


def _faixas(f: dict | None) -> str:
    if not f:
        return ""
    sides = ", ".join(f"{k} {fmt(v, 3)}" for k, v in f["bordas_max"].items())
    return (f"- **Aviso de fora da distribuição** (D5.38, D7.2): {f['regra']} "
            f"({f['n_normais_treino']} normais). Proporção {fmt(f['proporcao'][0], 2)}–"
            f"{fmt(f['proporcao'][1], 2)}; bordas lisas máximas (fração da imagem): {sides}. Na "
            f"validação, o aviso aparece em {_pct1(f['aviso_na_validacao']['normais'])} das "
            f"normais e {_pct1(f['aviso_na_validacao']['positivas'])} das positivas.")


def _pct1(v: float) -> str:
    return f"{100 * v:.1f}%".replace(".", ",")


def _perf_table(rows: list[dict]) -> str:
    head = ("| conjunto | n (positivos) | AUC (IC 95%) | sensibilidade | especificidade | "
            "acurácia | ECE |\n|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        auc = fmt(r.get("auc")) + (f" ({r['auc_ic']})" if r.get("auc_ic") else "")
        n = f"{r['n']} ({r['positivos']})" if r.get("n") else "—"
        lines.append(f"| {r['conjunto']} | {n} | {auc} | {fmt(r.get('sens'))} | "
                     f"{fmt(r.get('esp'))} | {fmt(r.get('acc'))} | {fmt(r.get('ece'))} |")
    return "\n".join(lines)


def _equity_table(rows: list[dict]) -> str:
    lines = ["| conjunto | grupo | n (positivos) | AUC | sensibilidade | especificidade |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['conjunto']} | {r['grupo']} | {r['n']} ({r['positivos']}) | "
                     f"{fmt(r['auc'])} | {fmt(r['sens'])} | {fmt(r['esp'])} |")
    return "\n".join(lines)


DOMAIN_SETS = {"kermany_B": "Kermany, metade B", "vindr_dev": "VinDr-PCXR, treino e validação",
               "vindr_teste": "VinDr-PCXR, teste", "rsna_teste_novo": "RSNA, teste novo",
               "validacao": "validação do módulo"}


def _dominio(d: dict | None) -> str:
    """Domínio de aplicabilidade (7.8b): regra, limiar, veredito e frações marcadas."""
    if not d:
        return ""
    use = ("fora do domínio, o resultado é **inconclusivo** nos dois sentidos (a leitura da rede "
           "fica como informação secundária, não validada)" if d["uso"] == "decide" else
           "reprovado nos critérios pré-registrados: só informa, sem mudar o resultado")
    res = "; ".join(f"{DOMAIN_SETS.get(k, k)} {_pct1(v['fracao_marcada'])} de {v['n']}"
                    for k, v in d["resultados"].items())
    rnd = (" A primeira rodada (penúltima camada) foi reprovada; esta é a segunda, pré-registrada "
           "depois da análise exploratória e conferida em imagens que não entraram na escolha "
           "(D7.31–D7.32)." if d.get("rodada") == 2 else "")
    return (f"- **Domínio de aplicabilidade (7.8b):** {d['metodo']}.{rnd} Limiar "
            f"{fmt(d['limiar'], 3)} ({d['regra_limiar']}). Veredito: {d['veredito']}; {use}. "
            f"Marcadas como fora do domínio: {res}. Arquivo `{d['arquivo']['nome']}` "
            f"(`{d['arquivo']['sha256'][:16]}…`, fora do git; `DomainDetector.load` confere o "
            "SHA-256).")


def render(m: dict) -> str:
    op, arq, ent, uso, dados = (m["ponto_operacao"], m["arquitetura"], m["entrada"], m["uso"],
                                m["dados"])
    seeds = ", ".join(str(w["semente"]) for w in m["pesos"])
    pesos = "\n".join(f"| `{w['arquivo']}` | {w['semente']} | {w['epoca']} | "
                      f"`{w['sha256'][:16]}…` | `{w['origem']}` |" for w in m["pesos"])
    other_thr = "".join(
        f"\n- Limiar relatado, **não usado pela ferramenta**: margem {fmt(t['margem'], 3)} "
        f"({t['regra']})." for t in m.get("limiares_relatados", []))
    par = m["paridade_experimento"]
    gold = m["golden"]
    xai = m["explicabilidade"]
    parts = [
        f"# Model card — {m['titulo']}",
        "",
        "> **Apoio à decisão, não diagnóstico.** Sinalização de radiografias para revisão por "
        "médico, desenvolvida num TCC de Engenharia Mecatrônica (UFSJ). Não aprovada por agência "
        "reguladora.",
        "",
        "> Arquivo gerado por `scripts/export_xray_modules.py` a partir de `manifest.json` "
        "(`tcc_diag.vision.model_card.render`); não editar à mão.",
        "",
        "## 1. Objetivo e escopo",
        f"- **Propósito:** {uso['pretendido']}",
        f"- **População-alvo:** {uso['populacao_alvo']}",
        f"- **Roteamento na ferramenta:** {uso['roteamento']}",
        f"- **Saída:** \"{uso['saida_positiva']}\" (margem ≥ {fmt(op['limiar_margem'], 1)}) ou "
        f"\"{uso['saida_negativa']}\", com a probabilidade calibrada.",
        "- **Não usar:**",
        _sub(uso["nao_usar"]),
        "",
        "## 2. Estrutura do modelo",
        f"- **Rede:** {arq['nome']}, {arq['pesos_iniciais']}, ajuste fino completo; dropout "
        f"{fmt(arq['dropout'], 1)} na cabeça; classes {' × '.join(arq['classes'])}.",
        f"- **Conjunto de {len(m['pesos'])} redes** (sementes {seeds}): {m['conjunto']['regra']}",
        f"- **Calibração:** {op['regra_p']}, com T = {fmt(op['T'], 3)} ajustada na "
        f"{op['ajustada_em']}.",
        f"- **Limiar:** margem ≥ {fmt(op['limiar_margem'], 1)} (equivale a p ≥ "
        f"{fmt(op['prob_equivalente'], 2)}); {op['regra_limiar']}.{other_thr}",
        f"- **Entrada:** {ent['descricao']}",
        _sub(ent["leitura"]),
        _faixas(ent.get("faixas_normais_treino")),
        *([_dominio(m["dominio"])] if m.get("dominio") else []),
        f"- **Inferência:** {m['precisao']['descricao']}",
        f"- **Explicabilidade:** {xai['metodo']}; {xai['resultados']}. Legenda fixa na interface: "
        f"\"{xai['legenda']}\".",
        "",
        "## 3. Fonte dos dados",
        f"- **Origem:** {dados['origem']}",
        f"- **Treino:** {dados['treino']}",
        f"- **Validação** (temperatura e parada antecipada): {dados['validacao']}",
        f"- **Teste do módulo:** {dados['teste']}",
        f"- **Adaptação local:** {dados['adaptacao_local']}",
        f"- **Código aberto:** {dados['codigo']}",
        "",
        "## 4. Avaliação e validação",
        _perf_table(m["desempenho"]["tabela"]),
        "",
        _bullets(m["desempenho"]["notas"]),
        "- **Validação prospectiva/clínica:** não realizada; resultados retrospectivos.",
        "",
        "## 5. Limitações",
        _bullets(m["limitacoes"]),
        "",
        "## 6. Integração clínica",
        _bullets(m["integracao"]),
        "",
        "## 7. Equidade",
        _equity_table(m["equidade"]["tabela"]) if m["equidade"]["tabela"] else "",
        "",
        _bullets(m["equidade"]["notas"]),
        "",
        "## 8. Aspectos regulatórios",
        _bullets(m["regulatorio"]),
        "",
        "## 9. Manutenção e auditoria",
        "| arquivo | semente | época | SHA-256 | origem |",
        "|---|---|---|---|---|",
        pesos,
        "",
        "- Pesos fora do git (`*.pt`); regeneráveis dos checkpoints de treino por "
        "`scripts/export_xray_modules.py`. `XrayModule.load` recusa arquivos cujo SHA-256 difere "
        "do manifesto.",
        f"- **Predições de referência:** `{gold['arquivo']}` ({gold['n']} imagens; "
        f"{gold['amostra']}; {gold['precisao']}); conferidas pela suíte de testes.",
        f"- **Paridade com o experimento** ({par['conjunto']}, {par['n']} imagens): com a mesma "
        f"precisão do experimento (float16), diferença máxima de margem "
        f"{sci(par['amp_max_abs_diff'])}, dentro de 2 ULP do float16 "
        f"({100 * par['amp_fracao_identica_1e-5']:.0f}% idênticas); em float32, diferença "
        f"máxima {fmt(par['fp32_max_abs_diff'], 3)}, "
        f"ΔAUC {sci(par['fp32_delta_auc'])}, {par['fp32_decisoes_trocadas']} decisões trocadas "
        f"de {par['n_avaliacao']} (D6.4).",
        "- Versões: " + ", ".join(f"{k} {v}" for k, v in m["versoes"].items()) + ".",
        "- Qualquer retreino deve repetir o protocolo pré-registrado, a temperatura e o limiar "
        "na validação (Sculley et al. 2015, p. 7: limiares fixos ficam inválidos quando o "
        "modelo muda).",
        f"- Criado em {m['criado']}; decisões {', '.join(m['decisoes'])}.",
        "",
        "## 10. Retorno e notificação",
        _bullets(m["retorno"]),
        "",
    ]
    return "\n".join(parts)
