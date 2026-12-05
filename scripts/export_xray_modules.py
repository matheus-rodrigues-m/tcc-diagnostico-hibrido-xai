"""Exporta os módulos de raio-X da ferramenta para `models/xray/<módulo>/` (etapa 6.2).

Uso:
    python scripts/export_xray_modules.py                  # os dois módulos + índice geral
    python scripts/export_xray_modules.py --modulo adulto

Para cada módulo:
1. **Origem conferida:** recalcula a temperatura a partir das validações salvas das 3 sementes e
   exige que seja igual à congelada na Fase 5 (garante que os checkpoints são os avaliados).
2. **Pesos:** `state_dict` de cada `best.pt` → `efficientnet_b0_s<semente>.pt` (SHA-256; conferido
   tensor a tensor contra a origem).
3. **Paridade com o experimento:** o artefato prevê de novo o conjunto de teste do módulo a partir
   do cache de 256 px; com a precisão mista da Fase 5 tem de reproduzir as margens gravadas, e em
   float32 (inferência canônica, D6.4) mede-se a diferença. Não é uma nova leitura do teste: nada é
   escolhido com estes números.
4. **Predições de referência** (48 imagens fixas do teste, 24 por classe; float32 na CPU).
5. **Manifesto** e ***model card*** (gerado do manifesto).
Por fim, regrava o índice `models/manifest.json` (todos os módulos da ferramenta, D6.6).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from tcc_diag import model_index as MI
from tcc_diag.inference import texts as TX
from tcc_diag.paths import KERMANY_RAW_DIR, METRICS_DIR, PROJECT_ROOT, TABLES_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import adult as AD
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision import model_card as MC
from tcc_diag.vision import prepare as PR
from tcc_diag.vision import vindr as VD
from tcc_diag.vision.preprocess import read_png

ARCH = "efficientnet_b0"
N_GOLDEN_PER_CLASS = 24
LIBS = ("torch", "torchvision", "numpy", "pillow", "pydicom", "opencv-python-headless",
        "pylibjpeg", "scikit-learn")
SUMMARY = METRICS_DIR / "62_artefatos_raiox.json"
GROUP_LABEL = {"sex": "sexo", "age_band": "idade (anos)", "faixa_idade": "idade (anos)",
               "view": "incidência"}
ORDER = {"age_band": ["<1", "1-5", "6-17", "sem idade"], "sex": ["F", "M"]}


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()


def jload(name: str) -> dict:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def versions() -> dict:
    out = {"python": platform.python_version()}
    for lib in LIBS:
        try:
            out[lib] = version(lib)
        except Exception:  # noqa: BLE001
            out[lib] = "ausente"
    return out


def val_T(dirs: list[Path]) -> float:
    v = V.val_ensemble(dirs)
    return V.fit_temperature(v["margin"], v["y"])


def tensors_from_cache(paths) -> torch.Tensor:
    return torch.stack([PR.to_tensor(read_png(D.CACHE_DIR / p), "raw") for p in paths])


def rates(y, m, thr=0.0) -> tuple[float, float]:
    y, pred = np.asarray(y).astype(int), (np.asarray(m) >= thr).astype(int)
    return float(np.mean(pred[y == 1] == 1)), float(np.mean(pred[y == 0] == 0))


def equity_rows(conjunto: str, df: pd.DataFrame, col: str, margin: np.ndarray) -> list[dict]:
    rows = []
    groups = df.groupby(col, dropna=False, observed=True).indices
    first = [g for g in ORDER.get(col, []) if g in groups]
    order = first + [g for g in groups if g not in first]
    for g in order:
        idx = groups[g]
        y = df["y"].to_numpy()[idx].astype(int)
        m = margin[idx]
        if len(idx) < 20:
            continue
        auc = float(roc_auc_score(y, m)) if 0 < y.sum() < len(y) else float("nan")
        se, sp = rates(y, m)
        label = GROUP_LABEL.get(col, col)
        name = g if g == g else "ausente"  # NaN ≠ NaN
        rows.append({"conjunto": conjunto, "grupo": f"{label}: {name}",
                     "n": int(len(idx)), "positivos": int(y.sum()), "auc": auc,
                     "sens": se if y.sum() else float("nan"),
                     "esp": sp if (y == 0).any() else float("nan")})
    return rows


def input_ranges(train_normals: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Faixa das normais do treino do próprio módulo (D5.38, D7.2): proporção original entre os
    percentis 1 e 99 e, por lado, o p99 da fração de bordas lisas na imagem de 256 px. Mede
    também quantas imagens da validação do módulo receberiam o aviso (descritivo)."""
    smalls = [read_png(D.CACHE_DIR / p) for p in train_normals["cache_path"]]
    b = pd.DataFrame([AR.border_fractions(x) for x in smalls])
    ranges = {"proporcao": [float(np.quantile(train_normals["aspect"], 0.01)),
                            float(np.quantile(train_normals["aspect"], 0.99))],
              "bordas_max": {s: float(np.quantile(b[s], 0.99)) for s in AR.SIDES}}
    flags = [AR.out_of_range(a, read_png(D.CACHE_DIR / p), ranges)
             for a, p in zip(val["aspect"], val["cache_path"], strict=True)]
    any_flag = np.array([f["proporcao"] is not None or bool(f["bordas"]) for f in flags])
    y = val["y"].to_numpy().astype(int)
    return {**ranges, "regra": "aviso se a proporção sai de [p1, p99] ou se algum lado tem faixa "
                               "lisa maior que o p99 desse lado, nas normais do treino do módulo",
            "n_normais_treino": len(train_normals),
            "aviso_na_validacao": {"normais": float(any_flag[y == 0].mean()),
                                   "positivas": float(any_flag[y == 1].mean())}}


def adult_aspects(df: pd.DataFrame) -> pd.Series:
    """Proporção original das DICOMs do RSNA/NIH (largura/altura), dos inventários."""
    from tcc_diag.paths import INTERIM_DIR
    from tcc_diag.vision import rsna_nih as N

    inv = pd.concat([pd.read_csv(INTERIM_DIR / "rsna_inventory.csv")[["patientId", "rows", "cols"]],
                     pd.read_csv(N.NIH_DIR / "novas_metadados.csv")[["patientId", "rows", "cols"]]])
    s = inv.drop_duplicates("patientId").set_index("patientId")
    return (s.loc[df["patientId"], "cols"] / s.loc[df["patientId"], "rows"]).to_numpy()


# ------------------------------------------------------------------ especificação dos módulos


def spec_pediatrico() -> dict:
    op_all = jload("13d_pontos_operacao.json")
    op = op_all["coorte_54c"]
    s13d = jload("13d_adaptacao_resumo.json")
    b = next(r for r in s13d["B"] if r["braço"] == "adaptação + aug. 5.4c" and r["limiar"] == 0)
    rsna = next(r for r in s13d["rsna_teste_novo"] if r["braço"] == "adaptação + aug. 5.4c")
    vd = jload("13f_vindr_externo_resumo.json")
    vdp = next(r for r in vd["principal"] if r["modelo"].startswith("pediátrico"))
    loc = {r["mapa"]: r for r in vd["localizacao"]["tabela"]}
    picos = vd["localizacao"]["picos"]

    def pg(mapa: str) -> float:
        return loc[mapa]["pointing game"]

    ref = pd.read_csv(TABLES_DIR / "11_teste_modelos.csv").set_index("modelo").loc[
        "ens_efficientnet_b0"]
    K = A.ab_table()
    tr, va = K[K[A.SPLIT_COL] == "train"], K[K[A.SPLIT_COL] == "val"]
    B = K[K["ab_part"] == "B"].reset_index(drop=True)
    bp = pd.read_csv(A.B_PREDS)
    if not bp["relpath"].equals(B["relpath"]):
        raise RuntimeError("ordem de B diferente da tabela de divisões")
    # equidade: Kermany sem sexo/idade por imagem; VinDr (externo) por sexo e faixa
    P = pd.read_csv(VD.PREDS)
    P = P[VD.in_population(P)].reset_index(drop=True)
    vm = P[[f"coorte_54c_percentil_s{s}" for s in E.SEEDS]].mean(axis=1).to_numpy()
    eq = (equity_rows("VinDr-PCXR (externo)", P, "sex", vm)
          + equity_rows("VinDr-PCXR (externo)", P, "age_band", vm))
    return {
        "modulo": "pediatrico",
        "titulo": "Pneumonia em radiografia de tórax pediátrica (EfficientNet-B0, conjunto de 3)",
        "etapa_origem": "5.9b (braço coorte_54c)",
        "decisoes": ["D5.62", "D5.67", "D5.69", "D5.73", "D5.83", "D5C.12", "D6.1", "D6.4"],
        "origens": [A.run_dir("coorte_54c", s) for s in E.SEEDS],
        "op": {"T": op["T"], "fonte": "reports/metrics/13d_pontos_operacao.json",
               "criado_em": op_all["criado_em"],
               "ajustada_em": "validação (desenvolvimento + A_val, 825 imagens), margem média "
                              "das 3 sementes",
               "regra_limiar": "regra pré-registrada da 5.9b (margem 0)"},
        "limiares_relatados": [{"margem": op["thr_secundario"],
                                "regra": "maior margem com sensibilidade ≥ 0,95 em A_val; "
                                         "análise secundária da 5.9b"}],
        "classes": ["normal", "pneumonia"],
        "uso": {
            "pretendido": "sinalizar, para revisão médica, radiografias de tórax de crianças com "
                          "padrão compatível com pneumonia (bacteriana ou viral).",
            "populacao_alvo": "crianças de 1 a 5 anos, radiografia anteroposterior, do perfil do "
                              "Guangzhou Women and Children's Medical Center (Kermany et al. "
                              "2018).",
            "roteamento": "idade < 18 anos (D5.67); só de 1 a 5 anos é uso validado; 6–17 anos e "
                          "menores de 1 ano recebem aviso de uso fora da população validada.",
            "saida_positiva": TX.XRAY_OUTPUT["pediatrico"][0],
            "saida_negativa": TX.XRAY_OUTPUT["pediatrico"][1],
            "nao_usar": [
                "para **descartar** pneumonia: no teste externo (VinDr-PCXR) deixou passar 91% "
                "das pneumonias;",
                "em adultos (use o módulo adulto);",
                "em hospitais diferentes do Kermany sem validação local (D5.73).",
            ],
        },
        "dados": {
            "origem": "Kermany et al. 2018 (Guangzhou, China; CC BY 4.0), divisão por paciente "
                      "(etapa 4.2); duplicatas tratadas como grupo.",
            "treino": f"{len(tr)} imagens ({int(tr['y'].sum())} pneumonias): treino do "
                      f"desenvolvimento + 3/4 da metade A do teste oficial; augmentation da 5.3 "
                      f"+ estiramento aleatório da proporção e faixas (5.4c).",
            "validacao": f"{len(va)} imagens ({int(va['y'].sum())} pneumonias): validação do "
                         f"desenvolvimento + A_val.",
            "teste": f"metade B do teste oficial ({len(B)} imagens, {int(B['y'].sum())} "
                     f"pneumonias; pacientes sem imagem no treino), lida uma vez (5.9b).",
            "adaptacao_local": "o treino inclui metade do teste oficial do Kermany (A): o "
                               "desempenho em B é 'com adaptação local' e não substitui o "
                               "resultado principal do artigo (5.4, sem adaptação; T34).",
            "codigo": "scripts/run_xray_59.py --etapa 5.9b (treino) e "
                      "scripts/export_xray_modules.py (artefato).",
        },
        "desempenho": {
            "tabela": [
                {"conjunto": "Kermany, metade B (com adaptação local; 5.9b)", "n": len(B),
                 "positivos": int(B["y"].sum()), "auc": b["AUC"], "auc_ic": b["AUC IC"],
                 "sens": b["sens"], "esp": b["esp"], "acc": b["acurácia"], "ece": b["ECE"]},
                {"conjunto": "VinDr-PCXR, teste externo (Vietnã; 5.9d)",
                 "n": vd["dados"]["populacao_principal"], "positivos": vd["dados"]["positivos"],
                 "auc": vdp["AUC"], "auc_ic": vdp["AUC IC"], "sens": vdp["sensibilidade"],
                 "esp": vdp["especificidade"], "acc": vdp["acurácia"], "ece": vdp["ECE"]},
                {"conjunto": "contexto: referência sem adaptação, teste oficial (5.4)", "n": 624,
                 "positivos": 390, "auc": ref["auc"], "sens": ref["sensitivity"],
                 "esp": ref["specificity"], "acc": ref["accuracy"], "ece": ref["ece"]},
            ],
            "notas": [
                "IC 95% por bootstrap de grupos de paciente (B) e de imagens (VinDr), 2000 "
                "reamostras.",
                "**Reprovado no teste externo pediátrico** (critérios pré-registrados da 5.9d): "
                "no VinDr-PCXR a sensibilidade foi 0,088 (IC 0,048–0,132).",
                f"No RSNA (adultos, fora do uso pretendido) a AUC foi {MC.fmt(rsna['AUC geral'])}, "
                f"mas a margem separa as incidências AP × PA nas normais (AUC "
                f"{MC.fmt(rsna['AP × PA nas normais'])}): detector de incidência em adultos "
                f"(D5.64).",
                "A metade B entrou na escolha só pelas 4 metas do plano; a escolha entre braços "
                "foi feita no RSNA de seleção, antes de ler B (D5.60–D5.62).",
            ],
        },
        "limitacoes": [
            "**Um só hospital.** Validado só na população do Kermany; reprovado no VinDr-PCXR "
            "(D5.73). Nenhuma alternativa testada atingiu os critérios para substituí-lo: a "
            "adaptação ao VinDr (5.9e, D5.83) e a receita da Fase 5C (rede pré-treinada em "
            "radiografias, com recorte dos pulmões: AUC 0,768 no VinDr sem adaptação e 0,823 "
            "com adaptação; D5C.12).",
            "**Especificidade sem folga** em B: 0,855 (IC 0,788–0,916).",
            "**Proporção da imagem:** fora da faixa das normais do treino (largura/altura "
            "0,93–1,53), a imagem recebe aviso na interface (D5.38).",
            "**Atalhos de aquisição:** no Kermany, normais e pneumonias diferem na proporção e "
            "nas bordas da imagem (5.4b); o augmentation da 5.4c, usado neste módulo, removeu o "
            "atalho das bordas (C6). Rótulos sem adjudicação independente.",
            "**Confiança:** a probabilidade calibrada (T) vale para a população do Kermany; em "
            "outro hospital não está calibrada (ECE 0,125 no VinDr).",
        ],
        "integracao": [
            "Sinalização para revisão por médico; nunca substitui a leitura da radiografia.",
            "A interface mostra a probabilidade calibrada, a concordância entre as 3 redes, o "
            "Grad-CAM com legenda fixa e os avisos de população e proporção.",
            "Resultado negativo não exclui pneumonia (sensibilidade externa 0,088).",
        ],
        "equidade": {
            "tabela": eq,
            "notas": [
                "O Kermany não traz sexo nem idade por imagem: equidade não auditável na "
                "população de validação.",
                "No VinDr (externo) o módulo falha em todos os subgrupos; não há subgrupo em que "
                "o uso seja seguro.",
            ],
        },
        "explicabilidade": {
            "metodo": "Grad-CAM sobre a margem, na última camada convolucional (`features[-1]`); "
                      "o método passou no teste de randomização dos pesos (5.5)",
            "resultados": f"no VinDr, pointing game {MC.fmt(pg('módulo pediátrico'))} (mapa "
                          f"médio das caixas {MC.fmt(pg('mapa médio das caixas'))}); pico no "
                          f"abdome em {MC._pct(picos['pico no terço inferior (abdome)'])} das "
                          f"pneumonias",
            "legenda": TX.GRADCAM_LEGEND,
        },
        "regulatorio": [
            "Protótipo acadêmico, sem registro na ANVISA; uso em pacientes exigiria validação "
            "clínica e enquadramento como software como dispositivo médico (SaMD).",
            "Requisito da Fase 7: processar a imagem localmente, sem gravar imagens nem "
            "metadados.",
            "Dados de treino públicos (Kermany, CC BY 4.0). O VinDr-PCXR (PhysioNet) foi usado "
            "só na avaliação; nenhuma imagem dele está no artefato nem no repositório.",
            "Responsabilidade pela decisão clínica: do médico que interpreta o exame.",
        ],
        "retorno": [
            "Sem canal de retorno clínico (protótipo acadêmico). Problemas e resultados "
            "inesperados: issues do repositório do projeto.",
            "Antes de qualquer uso local: medir sensibilidade e especificidade numa amostra "
            "rotulada do próprio hospital e, se necessário, recalibrar o limiar (5.9b mostrou "
            "que só o limiar local já recupera a especificidade no Kermany; na 5C.3, o limiar "
            "fixado num hospital deixou passar 91% das pneumonias no outro).",
        ],
        "paridade": {"conjunto": "Kermany, metade B",
                     "tabela": B, "stored": bp, "cols": [f"coorte_54c_s{s}" for s in E.SEEDS],
                     "eval_mask": np.ones(len(B), bool)},
        "golden_raw": lambda r: KERMANY_RAW_DIR / r["relpath"],
        "golden_key": "relpath",
        "faixas": input_ranges(tr[tr["y"] == 0], va),
    }


def spec_adulto() -> dict:
    op = jload("13e_ponto_operacao.json")
    s = jload("13e_modulo_adulto_resumo.json")
    tn = {r["index"]: r for r in s["teste_novo"]}
    vd = jload("13f_vindr_externo_resumo.json")
    vda = next(r for r in vd["principal"] if r["modelo"].startswith("módulo adulto"))
    loc = {r["mapa"]: r for r in s["localizacao"]}
    P = AD.parts()
    te = P["test"]
    tp = pd.read_csv(AD.TEST_PREDS)
    if not tp["patientId"].equals(te["patientId"]):
        raise RuntimeError("ordem do teste do adulto diferente da tabela v2")
    main = (te["adulto"].astype(bool) & te["primary_label"].notna()).to_numpy()
    tm = te[main].reset_index(drop=True).assign(y=lambda d: d["primary_label"].astype(int))
    mm = tp.loc[main, [f"adulto_s{x}" for x in E.SEEDS]].mean(axis=1).to_numpy()
    tm["faixa_idade"] = pd.cut(tm["age"], [17, 39, 59, 200], labels=["18–39", "40–59", "≥ 60"])
    eq = (equity_rows("RSNA teste novo", tm, "sex", mm)
          + equity_rows("RSNA teste novo", tm, "faixa_idade", mm)
          + equity_rows("RSNA teste novo", tm, "view", mm))
    tr, va = P["train"], P["val"]
    ci = lambda k: f"{MC.fmt(tn[k]['IC inf'])}–{MC.fmt(tn[k]['IC sup'])}"  # noqa: E731
    return {
        "modulo": "adulto",
        "titulo": "Opacidade pulmonar em radiografia de tórax de adultos (EfficientNet-B0, "
                  "conjunto de 3)",
        "etapa_origem": "5.9c",
        "decisoes": ["D5.65", "D5.66", "D5.67", "D5.68", "D5.69", "D6.1", "D6.2", "D6.4"],
        "origens": [AD.run_dir(x) for x in E.SEEDS],
        "op": {"T": op["T"], "fonte": "reports/metrics/13e_ponto_operacao.json",
               "criado_em": op["criado_em"],
               "ajustada_em": f"validação ({op['n_val']} imagens, equilibrada por "
                              f"incidência), margem média das 3 sementes",
               "regra_limiar": "regra pré-registrada da 5.9c (margem 0)"},
        "limiares_relatados": [],
        "classes": ["normal", "opacidade"],
        "uso": {
            "pretendido": "sinalizar, para revisão médica, radiografias de tórax de adultos com "
                          "opacidade pulmonar compatível com pneumonia ou outra anormalidade "
                          "(D5.68).",
            "populacao_alvo": "adultos (≥ 18 anos), incidências AP e PA, do perfil do NIH "
                              "Clinical Center (RSNA Pneumonia Detection Challenge, rótulos de "
                              "radiologistas).",
            "roteamento": "idade ≥ 18 anos (D5.67).",
            "saida_positiva": TX.XRAY_OUTPUT["adulto"][0],
            "saida_negativa": TX.XRAY_OUTPUT["adulto"][1],
            "nao_usar": [
                "como diagnóstico de pneumonia: 61% das radiografias com outras doenças "
                "(\"não normal\" sem opacidade) também ficam acima do limiar;",
                "em crianças: no VinDr-PCXR a especificidade foi 0,290;",
                "em hospitais diferentes sem validação local.",
            ],
        },
        "dados": {
            "origem": "RSNA Pneumonia Detection Challenge (imagens do NIH ChestX-ray14, EUA), "
                      "divisão v2 pelo paciente real do NIH (5.8), só adultos.",
            "treino": f"{len(tr)} imagens ({int(tr['y'].sum())} opacidades), equilibradas por "
                      f"classe e incidência (AP × PA); protocolo da 5.3 (augmentation, pesos do "
                      f"ImageNet).",
            "validacao": f"{len(va)} imagens ({int(va['y'].sum())} opacidades), mesmo equilíbrio.",
            "teste": f"teste_novo: {int(main.sum())} imagens adultas da tarefa principal "
                     f"({int(tm['y'].sum())} opacidades), pacientes sem imagem no treino, lido "
                     f"uma vez (5.9c).",
            "adaptacao_local": "não há: treino, validação e teste vêm da mesma fonte (RSNA/NIH).",
            "codigo": "scripts/run_xray_59.py --etapa 5.9c (treino) e "
                      "scripts/export_xray_modules.py (artefato).",
        },
        "desempenho": {
            "tabela": [
                {"conjunto": "RSNA teste_novo, adultos (5.9c)", "n": int(main.sum()),
                 "positivos": int(tm["y"].sum()), "auc": tn["AUC geral"]["valor"],
                 "auc_ic": ci("AUC geral"), "sens": tn["sensitivity"]["valor"],
                 "esp": tn["specificity"]["valor"], "acc": tn["accuracy"]["valor"],
                 "ece": tn["ece"]["valor"]},
                {"conjunto": "VinDr-PCXR, crianças (fora do uso; 5.9d)",
                 "n": vd["dados"]["populacao_principal"], "positivos": vd["dados"]["positivos"],
                 "auc": vda["AUC"], "auc_ic": vda["AUC IC"], "sens": vda["sensibilidade"],
                 "esp": vda["especificidade"], "acc": vda["acurácia"], "ece": vda["ECE"]},
            ],
            "notas": [
                "Critérios pré-registrados C1–C5 aprovados (D5.66): AUC em AP "
                f"{MC.fmt(tn['AUC AP']['valor'])} e em PA {MC.fmt(tn['AUC PA']['valor'])}; VPP "
                f"{MC.fmt(tn['ppv']['valor'])}; VPN {MC.fmt(tn['npv']['valor'])}; nas normais, "
                f"AUC AP × PA {MC.fmt(tn['AP × PA nas normais']['valor'])} (incidência não "
                f"decide a saída).",
                f"Alvo oficial do RSNA (opacidade × todo o resto): AUC "
                f"{MC.fmt(s['descritivo']['alvo_oficial_auc'])}.",
                "IC 95% por bootstrap de imagens (sem ID de paciente no RSNA para o bootstrap "
                "por grupo; T11), 2000 reamostras.",
                "Sem comparação com um modelo mais simples ou interpretável (o projeto não tem "
                "linha de base não profunda para imagens). No mesmo teste: pediátrico sem ajuste "
                "0,920 (5.9b); ajuste fino da 5.6 nas imagens limpas, 0,967.",
            ],
        },
        "limitacoes": [
            "**Opacidade não é pneumonia:** o treino é opacidade × normal (D4.3); outras "
            "doenças que opacificam o pulmão também disparam o alerta (61% dos 'não normais').",
            "**Uma só fonte** (NIH Clinical Center, rótulos do desafio RSNA); sem teste externo "
            "em adultos.",
            "**Incidência:** pior localização em PA (pointing game "
            f"{MC.fmt(loc['módulo adulto — PA']['pointing game'])} × "
            f"{MC.fmt(loc['módulo adulto — AP']['pointing game'])} em AP).",
            "**Decodificação:** DICOMs JPEG com perdas são lidos com o Pillow, como no treino "
            "(D6.2).",
        ],
        "integracao": [
            "Sinalização para revisão por médico; nunca substitui a leitura da radiografia.",
            "A interface mostra a probabilidade calibrada, a concordância entre as 3 redes e o "
            "Grad-CAM com legenda fixa.",
            "A idade é obrigatória para o roteamento (pediátrico × adulto).",
        ],
        "equidade": {
            "tabela": eq,
            "notas": [
                "Análise descritiva feita na 6.2 com as predições já gravadas do teste (nenhuma "
                "decisão depende dela).",
                "Raça/etnia e nível socioeconômico não estão disponíveis: equidade não auditável "
                "nessas dimensões.",
            ],
        },
        "explicabilidade": {
            "metodo": "Grad-CAM sobre a margem, na última camada convolucional (`features[-1]`); "
                      "o método passou no teste de randomização dos pesos (5.5)",
            "resultados": f"pointing game {MC.fmt(loc['módulo adulto']['pointing game'])} × "
                          f"{MC.fmt(loc['mapa médio das caixas (treino)']['pointing game'])} do "
                          f"mapa médio das caixas (5.9c)",
            "legenda": TX.GRADCAM_LEGEND,
        },
        "regulatorio": [
            "Protótipo acadêmico, sem registro na ANVISA; uso em pacientes exigiria validação "
            "clínica e enquadramento como software como dispositivo médico (SaMD).",
            "Requisito da Fase 7: processar a imagem localmente, sem gravar imagens nem "
            "metadados.",
            "Dados do RSNA Pneumonia Detection Challenge (regras da competição no Kaggle) e do "
            "NIH ChestX-ray14; nenhuma imagem está no artefato nem no repositório.",
            "Responsabilidade pela decisão clínica: do médico que interpreta o exame.",
        ],
        "retorno": [
            "Sem canal de retorno clínico (protótipo acadêmico). Problemas e resultados "
            "inesperados: issues do repositório do projeto.",
            "Antes de qualquer uso local: medir sensibilidade e especificidade numa amostra "
            "rotulada do próprio hospital.",
        ],
        "paridade": {"conjunto": "RSNA teste_novo, todas as imagens", "tabela": te,
                     "stored": tp, "cols": [f"adulto_s{x}" for x in E.SEEDS],
                     "eval_mask": main},
        "golden_raw": None,
        "golden_key": "patientId",
        "faixas": input_ranges(tr[tr["y"] == 0].assign(aspect=adult_aspects(tr[tr["y"] == 0])),
                               va.assign(aspect=adult_aspects(va))),
    }


SPECS = {"pediatrico": spec_pediatrico, "adulto": spec_adulto}


# ------------------------------------------------------------------ exportação


def export(name: str, dev: torch.device, log=print) -> dict:
    sp = SPECS[name]()
    out = AR.module_dir(name)
    out.mkdir(parents=True, exist_ok=True)

    # 1. origem conferida
    T_check = val_T(sp["origens"])
    if abs(T_check - sp["op"]["T"]) > 1e-6:
        raise RuntimeError(f"{name}: T recalculada {T_check} ≠ congelada {sp['op']['T']}")
    log(f"[{name}] T recalculada das validações = congelada ({T_check:.6f})")

    # 2. pesos
    pesos, dropout = [], None
    for s, d in zip(E.SEEDS, sp["origens"], strict=True):
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        if ck["config"]["arch"] != ARCH or ck["config"]["seed"] != s:
            raise RuntimeError(f"checkpoint inesperado: {d}")
        dropout = ck["config"]["dropout"]
        sd = AR.strip_checkpoint(d / "best.pt")
        path = out / AR.weights_name(ARCH, s)
        sha = AR.save_weights(sd, path)
        if not AR.same_weights(sd, torch.load(path, map_location="cpu", weights_only=True)):
            raise RuntimeError(f"pesos regravados diferem da origem: {path}")
        pesos.append({"semente": s, "arquivo": path.name, "sha256": sha,
                      "bytes": path.stat().st_size, "origem": rel(d / "best.pt"),
                      "origem_sha256": AR.sha256_file(d / "best.pt"), "epoca": int(ck["epoch"])})
        log(f"[{name}] s{s}: {path.name} {sha[:16]}… (época {ck['epoch']})")

    manifest = {
        "modulo": name, "titulo": sp["titulo"], "versao": "1.0", "criado": date.today().isoformat(),
        "etapa_origem": sp["etapa_origem"], "decisoes": sp["decisoes"],
        "arquitetura": {"arch": ARCH, "nome": "EfficientNet-B0 (torchvision)", "dropout": dropout,
                        "pesos_iniciais": "inicializada com os pesos do ImageNet",
                        "classes": sp["classes"]},
        "entrada": {
            "descricao": "arquivo → `tcc_diag.vision.prepare.prepare` (caminho único da 6.1, com "
                         "paridade bit a bit com o cache do treino):",
            "leitura": ["JPEG/PNG: tons de cinza (PIL 'L') com a orientação EXIF aplicada;",
                        "DICOM com até 8 bits: leitor do RSNA (Pillow para JPEG com perdas; "
                        "inverte MONOCHROME1);",
                        "DICOM com mais de 8 bits: LUT de modalidade + janela pelos percentis "
                        "0,5–99,5 (D6.1);",
                        "redimensionamento por área para 256 × 256 → 224 × 224 → 3 canais "
                        "normalizados pelo ImageNet; sem equalização de contraste (5.2)."],
            "contraste": "raw", "cache_px": 256, "entrada_px": D.INPUT_SIZE,
            "normalizacao": {"media": list(D.IMAGENET_MEAN), "desvio": list(D.IMAGENET_STD)},
            "minimo_px": PR.MIN_SIDE,
            "faixas_normais_treino": sp["faixas"],
        },
        "conjunto": {"sementes": list(E.SEEDS),
                     "regra": "margem = média, sobre as sementes, de (logit da classe positiva − "
                              "logit da normal)."},
        "ponto_operacao": {"T": sp["op"]["T"], "limiar_margem": 0.0, "prob_equivalente": 0.5,
                           "regra_p": "p = σ(margem / T)", "ajustada_em": sp["op"]["ajustada_em"],
                           "regra_limiar": sp["op"]["regra_limiar"],
                           "fonte": {"arquivo": sp["op"]["fonte"],
                                     "sha256": AR.sha256_file(PROJECT_ROOT / sp["op"]["fonte"]),
                                     "criado_em": sp["op"]["criado_em"]}},
        "limiares_relatados": sp["limiares_relatados"],
        "precisao": {"canonica": "float32",
                     "descricao": "float32 na CPU ou na GPU (D6.4); a avaliação da Fase 5 usou "
                                  "precisão mista float16 na GPU (diferença medida na §9)."},
        "pesos": pesos,
        "uso": sp["uso"], "dados": sp["dados"], "desempenho": sp["desempenho"],
        "limitacoes": sp["limitacoes"], "integracao": sp["integracao"],
        "equidade": sp["equidade"], "explicabilidade": sp["explicabilidade"],
        "regulatorio": sp["regulatorio"], "retorno": sp["retorno"],
    }
    if (out / AR.MANIFEST).is_file():  # o detector de domínio (7.8b) é ajustado à parte
        old_dom = AR.read_manifest(out).get("dominio")
        if old_dom:
            manifest["dominio"] = old_dom
    (out / AR.MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")

    # 3. paridade com o experimento
    mod = AR.XrayModule.load(name, dev)
    par = sp["paridade"]
    X = tensors_from_cache(par["tabela"]["cache_path"])
    stored = par["stored"][par["cols"]].to_numpy(np.float64)
    amp = mod.seed_margins(X, batch=64, amp=True)  # mesmo lote da avaliação da Fase 5
    f32 = mod.seed_margins(X, amp=False)
    ev = par["eval_mask"]
    y = par["tabela"]["y"].to_numpy()[ev].astype(int) if name == "pediatrico" else \
        par["tabela"]["primary_label"].to_numpy()[ev].astype(int)
    ms, mf = stored.mean(axis=1)[ev], f32.mean(axis=1)[ev]
    parity = {
        "conjunto": par["conjunto"], "n": int(len(X)), "n_avaliacao": int(ev.sum()),
        "amp_max_abs_diff": float(np.abs(amp - stored).max()),
        "fp32_max_abs_diff": float(np.abs(f32 - stored).max()),
        "fp32_mediana_abs_diff": float(np.median(np.abs(f32 - stored))),
        "fp32_delta_auc": float(roc_auc_score(y, mf) - roc_auc_score(y, ms)),
        "fp32_decisoes_trocadas": int(np.sum((mf >= 0) != (ms >= 0))),
        "fp32_max_abs_diff_proba": float(np.abs(AR.sigmoid(mf / mod.T)
                                                - AR.sigmoid(ms / mod.T)).max()),
        "amplitude_margens": float(ms.max() - ms.min()),
    }
    if name == "pediatrico":
        thr2 = sp["limiares_relatados"][0]["margem"]
        parity["fp32_decisoes_trocadas_limiar_secundario"] = int(np.sum((mf >= thr2)
                                                                        != (ms >= thr2)))
    # float16: o passo entre números vizinhos (ULP) cresce com o valor (1/32 entre 32 e 64);
    # tolerância de 2 ULP do valor gravado + o arredondamento do CSV (6 casas)
    tol = 2 * np.spacing(np.abs(stored).astype(np.float16)).astype(np.float64) + 1e-5
    parity["amp_dentro_de_2_ulp_fp16"] = bool(np.all(np.abs(amp - stored) <= tol))
    parity["amp_fracao_identica_1e-5"] = float(np.mean(np.abs(amp - stored) <= 1e-5))
    if not parity["amp_dentro_de_2_ulp_fp16"]:
        raise RuntimeError(f"{name}: artefato não reproduz o experimento {parity}")
    log(f"[{name}] paridade: {parity}")
    del X

    # 4. predições de referência (CPU, float32)
    cpu = AR.XrayModule.load(name, "cpu")
    T = par["tabela"].copy()
    T["y"] = T["y"] if name == "pediatrico" else T["primary_label"]
    pool = T[ev]
    g = pd.concat([pool[pool["y"] == c].sample(N_GOLDEN_PER_CLASS, random_state=0)
                   for c in (0, 1)]).sort_index()
    gx = tensors_from_cache(g["cache_path"])
    gm = cpu.seed_margins(gx)
    golden = pd.DataFrame({"key": g[sp["golden_key"]].to_numpy(),
                           "cache_path": g["cache_path"].to_numpy(),
                           "y": g["y"].astype(int).to_numpy()})
    for j, s in enumerate(E.SEEDS):
        golden[f"margem_s{s}"] = gm[:, j]
    preds = cpu.decide(gm)
    golden["margem"] = [p.margin for p in preds]
    golden["proba"] = [p.proba for p in preds]
    golden["alerta"] = [int(p.positive) for p in preds]
    if sp["golden_raw"] is not None:  # caminho completo arquivo → predição (6.1 + 6.2)
        raw = [cpu.predict_file(sp["golden_raw"](r)) for _, r in g.iterrows()]
        d_raw = float(np.abs(np.array([r[0].margin for r in raw])
                             - golden["margem"].to_numpy()).max())
        parity["golden_arquivo_bruto_max_abs_diff"] = d_raw  # 1 imagem × lote de 48 (CPU)
        if d_raw > 1e-4:
            raise RuntimeError(f"arquivo bruto e cache dão margens diferentes ({d_raw})")
    gp = out / AR.GOLDEN
    golden.to_csv(gp, index=False, float_format="%.9g")
    manifest["golden"] = {"arquivo": AR.GOLDEN, "sha256": AR.sha256_file(gp), "n": len(golden),
                          "amostra": f"{N_GOLDEN_PER_CLASS} por classe do teste do módulo, "
                                     f"random_state 0",
                          "precisao": "float32 na CPU",
                          "tolerancia_teste": 1e-4}
    manifest["paridade_experimento"] = parity
    manifest["versoes"] = versions()
    (out / AR.MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    (out / AR.CARD).write_text(MC.render(manifest), encoding="utf-8")
    log(f"[{name}] manifesto, predições de referência e model card gravados em {rel(out)}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modulo", choices=AR.MODULES, nargs="*", default=list(AR.MODULES))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {}
    for name in a.modulo:
        m = export(name, dev)
        summary[name] = {"pesos": [{k: w[k] for k in ("arquivo", "sha256", "origem_sha256")}
                                   for w in m["pesos"]],
                         "paridade_experimento": m["paridade_experimento"],
                         "equidade": m["equidade"]["tabela"]}
    idx = MI.write_index()
    print(f"índice: {len(idx['modulos'])} módulos em models/manifest.json")
    old = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.is_file() else {}
    SUMMARY.write_text(json.dumps({**old, **summary}, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
