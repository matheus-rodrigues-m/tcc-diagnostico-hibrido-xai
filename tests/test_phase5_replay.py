"""Etapa 6.3: replay da Fase 5 — o código de `src/` refaz, a partir dos arquivos guardados, cada
decisão congelada e cada número publicado, e o protocolo de pré-registro é conferido.

Três camadas:
1. **Protocolo** (arquivos versionados; sempre roda): critérios congelados antes dos pontos de
   operação, e estes antes da leitura do teste; SHA-256 registrados nos manifestos iguais aos dos
   arquivos versionados (predições e pontos de operação não mudaram depois da leitura);
   verificações internas de todos os notebooks da Fase 5 aprovadas.
2. **Números publicados** (predições versionadas; o VinDr só localmente, pelo termo de uso):
   métricas do teste recalculadas com `evaluation.metrics_at` e o bootstrap do projeto.
3. **Decisões** (execuções de treino locais, fora do git): escolha da ablação (5.2), da
   arquitetura (5.3), pontos de operação (5.4, 5.6, 5.9b, 5.9c, 5.9e) e aceitação das remediações
   (5.4b, 5.4c) recalculados a partir das predições de validação salvas.

É a "paridade notebook ↔ src" do plano: os notebooks e scripts da Fase 5 tomaram as decisões; este
arquivo prova que o código consolidado chega às mesmas decisões com os mesmos dados.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import METRICS_DIR, TABLES_DIR
from tcc_diag.vision import evaluation as V

SEEDS = (42, 43, 44)
EXACT = 1e-12


def J(name: str) -> dict:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def ens(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return df[[f"{prefix}_s{s}" for s in SEEDS]].mean(axis=1).to_numpy()


def need(*paths):
    missing = [p for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"arquivos locais ausentes: {missing[0].name}")


# ================================================================== 1. protocolo


def test_preregistration_order():
    """Critérios → (preparo) → pontos de operação → leitura do teste, em todas as etapas."""
    chains = {
        "5.4": [J("11_pontos_operacao.json")["criado_em"],
                J("11_teste_manifesto.json")["teste_iniciado_em"],
                J("11_teste_manifesto.json")["teste_concluido_em"]],
        "5.6": [J("13_criterios_rsna.json")["criado_em"], J("13_pontos_operacao.json")["criado_em"],
                J("13_teste_manifesto.json")["teste_iniciado_em"],
                J("13_teste_manifesto.json")["teste_concluido_em"]],
        "5.9b": [J("13d_criterios_adaptacao.json")["criado_em"],
                 J("13d_pontos_operacao.json")["criado_em"],
                 J("13d_teste_manifesto.json")["inicio"], J("13d_teste_manifesto.json")["fim"]],
        "5.9c": [J("13e_criterios_adulto.json")["criado_em"],
                 J("13e_ponto_operacao.json")["criado_em"],
                 J("13e_teste_manifesto.json")["inicio"], J("13e_teste_manifesto.json")["fim"]],
        "5.9d": [J("13f_criterios_vindr.json")["criado_em"],
                 J("13f_vindr_preparo.json")["criado_em"],
                 J("13f_teste_manifesto.json")["inicio"], J("13f_teste_manifesto.json")["fim"]],
        "5.9e": [J("13g_criterios_vindr_adaptacao.json")["criado_em"],
                 J("13g_preparo.json")["criado_em"], J("13g_pontos_operacao.json")["criado_em"],
                 J("13g_teste_manifesto.json")["inicio"], J("13g_teste_manifesto.json")["fim"]],
        "5.4b": [J("11b_criterios.json")["criado_em"], J("11b_aceitacao.json")["avaliado_em"]],
        "5.4c": [J("11c_criterios.json")["criado_em"], J("11c_aceitacao.json")["avaliado_em"]],
    }
    for etapa, chain in chains.items():
        t = [ts(x) for x in chain]
        assert all(a <= b for a, b in zip(t, t[1:], strict=False)), (etapa, chain)
        assert t[0] < t[-1], etapa
    # os manifestos citam os mesmos horários dos arquivos congelados
    assert J("11_teste_manifesto.json")["pontos_operacao_criado_em"] == \
        J("11_pontos_operacao.json")["criado_em"]
    assert J("13f_teste_manifesto.json")["criterios_criado_em"] == \
        J("13f_criterios_vindr.json")["criado_em"]
    g = J("13g_teste_manifesto.json")
    assert g["criterios_criado_em"] == J("13g_criterios_vindr_adaptacao.json")["criado_em"]
    assert g["pontos_operacao_criado_em"] == J("13g_pontos_operacao.json")["criado_em"]
    for acc, crit in (("11b_aceitacao.json", "11b_criterios.json"),
                      ("11c_aceitacao.json", "11c_criterios.json")):
        assert J(acc)["criterios_criado_em"] == J(crit)["criado_em"]
    # a 5.6 registra a mesma ordem no próprio resumo
    o = J("13_rsna_resumo.json")["ordem"]
    assert o["pontos_operacao"] == J("13_pontos_operacao.json")["criado_em"]


@pytest.mark.parametrize("manifest,refs", [
    ("11_teste_manifesto.json", {"pontos_operacao_sha256": METRICS_DIR / "11_pontos_operacao.json",
                                 "predicoes_sha256": TABLES_DIR / "11_teste_predicoes.csv"}),
    ("13_teste_manifesto.json", {"pontos_operacao_sha256": METRICS_DIR / "13_pontos_operacao.json",
                                 "criterios_sha256": METRICS_DIR / "13_criterios_rsna.json",
                                 "predicoes_sha256": TABLES_DIR / "13_rsna_teste_predicoes.csv"}),
    ("13g_teste_manifesto.json",
     {"predicoes_b_sha256": TABLES_DIR / "13g_kermany_b_predicoes.csv"}),
])
def test_versioned_files_are_the_ones_read(manifest, refs):
    """SHA-256 registrado no momento da leitura = arquivo versionado hoje."""
    m = J(manifest)
    for key, path in refs.items():
        assert V.file_sha256(path) == m[key], (manifest, key)
    assert J("13_pontos_operacao.json")["criterios_sha256"] == \
        V.file_sha256(METRICS_DIR / "13_criterios_rsna.json")


@pytest.mark.parametrize("name,manifest,key", [
    ("13f_vindr_predicoes.csv", "13f_teste_manifesto.json", "predicoes_sha256"),
    ("13g_vindr_teste_predicoes.csv", "13g_teste_manifesto.json", "predicoes_vindr_sha256"),
])
def test_local_vindr_predictions_unchanged(name, manifest, key):
    """Predições do VinDr (fora do git pelo termo de uso) iguais às registradas na leitura."""
    need(TABLES_DIR / name)
    assert V.file_sha256(TABLES_DIR / name) == J(manifest)[key]


@pytest.mark.parametrize("name", [
    "09b_ablacao_resumo.json", "10_principal_resumo.json", "11_avaliacao_resumo.json",
    "11b_remediacao_resumo.json", "11c_remediacao_resumo.json", "12_gradcam_resumo.json",
    "13_rsna_resumo.json", "13b_vazamento_resumo.json", "13c_rsna_nih_resumo.json",
    "13d_adaptacao_resumo.json", "13e_modulo_adulto_resumo.json",
    "13f_vindr_externo_resumo.json", "13g_vindr_adaptacao_resumo.json",
])
def test_phase5_notebook_checks_passed(name):
    s = J(name)
    assert s["checks"] and all(c["ok"] for c in s["checks"]), name
    assert s.get("decisions"), name


# ================================================================== 2. números publicados


def test_54_kermany_official_test():
    """5.4 (resultado principal do artigo): as 9 redes e os 3 conjuntos no teste oficial."""
    P = pd.read_csv(TABLES_DIR / "11_teste_predicoes.csv")
    op = J("11_pontos_operacao.json")["modelos"]
    R = pd.read_csv(TABLES_DIR / "11_teste_modelos.csv").set_index("modelo")
    for name, row in R.iterrows():
        m = ens(P, name[4:]) if name.startswith("ens_") else P[name].to_numpy()
        got = V.metrics_at(P["y"], m, T=op[name]["T"])
        for k in ("auc", "pr_auc", "accuracy", "sensitivity", "specificity", "ppv", "npv", "f1",
                  "mcc", "brier", "ece"):
            assert got[k] == pytest.approx(row[k], abs=EXACT), (name, k)
    assert R.loc["ens_efficientnet_b0", "auc"] == pytest.approx(0.9740, abs=5e-5)


def test_56_rsna_zero_shot_with_bootstrap_ci():
    from tcc_diag.vision import external as X

    P = pd.read_csv(TABLES_DIR / "13_rsna_teste_predicoes.csv")
    P = P[P["y"].notna()].reset_index(drop=True)
    res = J("13_rsna_resumo.json")["resultados"]
    idx = X.boot_index(len(P))
    names = {"EfficientNet-B0 (referência)": "efficientnet_b0", "DenseNet-121": "densenet121",
             "ResNet-50": "resnet50"}
    for label, arch in names.items():
        m = ens(P, arch)
        got = X.auc_with_ci(P["y"], m, idx)
        ref = res[label]["geral"]
        assert (got["auc"], got["lo"], got["hi"]) == pytest.approx(
            (ref["auc"], ref["lo"], ref["hi"]), abs=EXACT), label
        for v in ("AP", "PA"):
            k = (P["view"] == v).to_numpy()
            assert roc_auc_score(P["y"][k], m[k]) == pytest.approx(res[label][v]["auc"], abs=EXACT)


ARM_59B = {"referência (5.3)": "referencia", "referência + limiar de A": "referencia",
           "remediação 5.4c": "rem54c", "adaptação (coorte)": "coorte",
           "adaptação + aug. 5.4c": "coorte_54c"}


def test_59b_half_b_and_selection():
    from tcc_diag.vision import adaptation as A

    s, op = J("13d_adaptacao_resumo.json"), J("13d_pontos_operacao.json")
    B = pd.read_csv(TABLES_DIR / "13d_b_predicoes.csv")
    y = B["y"].to_numpy()
    for table in ("B", "B_limiar_secundario"):
        for r in s[table]:
            arm = ARM_59B[r["braço"]]
            m = ens(B, arm)
            Tk = "recalibra" if "limiar de A" in r["braço"] else arm
            got = V.metrics_at(y, m, T=op[Tk]["T"], thr=r["limiar"])
            assert got["auc"] == pytest.approx(r["AUC"], abs=EXACT)
            assert got["sensitivity"] == pytest.approx(r["sens"], abs=EXACT)
            assert got["specificity"] == pytest.approx(r["esp"], abs=EXACT)
            assert got["accuracy"] == pytest.approx(r["acurácia"], abs=EXACT)
            assert got["ece"] == pytest.approx(r["ECE"], abs=EXACT)
            if table == "B":
                metas = all((got[k] >= v) for k, v in A.TARGETS.items())
                assert metas == r["metas"], r["braço"]
    # escolha pelo RSNA de seleção (CSV com 6 casas → tolerância 1e-5)
    sel = pd.read_csv(TABLES_DIR / "13d_rsna_selecao_predicoes.csv")
    auc = {a: A.within_view_auc(sel["y"], ens(sel, a), sel["view"])
           for a in op["escolha"]["auc_selecao"]}
    for a, v in op["escolha"]["auc_selecao"].items():
        assert auc[a] == pytest.approx(v, abs=1e-5)
    d = auc["coorte_54c"] - auc["coorte"]
    assert ("coorte_54c" if d >= A.TIE else "coorte") == op["escolha"]["escolhido"] == "coorte_54c"


def test_59c_adult_new_test_and_criteria():
    from tcc_diag.vision import adult as AD

    te = AD.parts()["test"]
    tp = pd.read_csv(AD.TEST_PREDS)
    assert tp["patientId"].equals(te["patientId"])
    k = (te["adulto"].astype(bool) & te["primary_label"].notna()).to_numpy()
    m, y = ens(tp, "adulto")[k], te.loc[k, "primary_label"].astype(int).to_numpy()
    view = te.loc[k, "view"].to_numpy()
    s = J("13e_modulo_adulto_resumo.json")
    tn = {r["index"]: r["valor"] for r in s["teste_novo"]}
    got = V.metrics_at(y, m, T=J("13e_ponto_operacao.json")["T"])
    for mine, theirs in (("auc", "AUC geral"), ("sensitivity", "sensitivity"),
                         ("specificity", "specificity"), ("accuracy", "accuracy"),
                         ("ppv", "ppv"), ("npv", "npv"), ("ece", "ece")):
        assert got[mine] == pytest.approx(tn[theirs], abs=EXACT), mine
    for v in ("AP", "PA"):
        assert roc_auc_score(y[view == v], m[view == v]) == pytest.approx(tn[f"AUC {v}"],
                                                                           abs=EXACT)
    appa = AD.auc_ap_pa_normals(m, view, y)
    assert appa == pytest.approx(tn["AP × PA nas normais"], abs=EXACT)
    L = AD.LIMITS
    verdict = (got["auc"] >= L["C1_auc"]
               and min(tn["AUC AP"], tn["AUC PA"]) >= L["C2_auc_por_incidencia"]
               and got["sensitivity"] >= L["C3_sens"] and got["specificity"] >= L["C3_esp"]
               and got["ece"] <= L["C4_ece"]
               and L["C5_incidencia_normais"][0] <= appa <= L["C5_incidencia_normais"][1])
    assert verdict is True and s["aprovado"] is True


def test_59d_vindr_external_test():
    from tcc_diag.vision import vindr as VD

    need(VD.PREDS)
    F = pd.read_csv(VD.PREDS)
    F = F[VD.in_population(F)].reset_index(drop=True)
    y = F["y"].astype(int).to_numpy()
    s = J("13f_vindr_externo_resumo.json")
    T54 = J("13d_pontos_operacao.json")["coorte_54c"]["T"]
    r = s["principal"][0]
    assert r["modelo"].startswith("pediátrico")
    got = V.metrics_at(y, ens(F, "coorte_54c_percentil"), T=T54)
    assert (got["auc"], got["sensitivity"], got["specificity"], got["ece"]) == pytest.approx(
        (r["AUC"], r["sensibilidade"], r["especificidade"], r["ECE"]), abs=EXACT)
    assert s["veredito"] == "reprovado"
    assert s["dados"]["populacao_principal"] == len(F) and s["dados"]["positivos"] == y.sum()


def test_59e_vindr_adaptation():
    from tcc_diag.vision import vindr as VD

    G = TABLES_DIR / "13g_vindr_teste_predicoes.csv"
    need(G)
    P = pd.read_csv(G)
    P = P[VD.in_population(P)].reset_index(drop=True)
    y = P["y"].astype(int).to_numpy()
    op = J("13g_pontos_operacao.json")
    s = J("13g_vindr_adaptacao_resumo.json")
    rows = [r for r in s["vindr"] if r["análise"] == "todas as imagens da tarefa"
            and r["modelo"].startswith("adaptado: Kermany") and r["limiar"] == "principal"]
    assert len(rows) == 1
    r = rows[0]
    o = op["kermany_vindr"]
    assert r["margem"] == pytest.approx(o["thr_principal"], abs=EXACT)
    got = V.metrics_at(y, ens(P, "kermany_vindr"), T=o["T"], thr=o["thr_principal"])
    assert (got["auc"], got["sensitivity"], got["specificity"]) == pytest.approx(
        (r["AUC"], r["sensibilidade"], r["especificidade"]), abs=EXACT)
    assert s["escolhido"] == op["escolha"]["escolhido"] == "kermany_vindr"
    assert s["substitui_na_ferramenta"] is False


# ================================================================== 3. decisões (execuções locais)


def _runs_present(dirs):
    need(*[d / "val_preds.csv" for d in dirs])


def test_52_ablation_choice():
    from tcc_diag.vision import ablation as AB

    _runs_present([AB.run_dir(**g) for g in AB.grid()])
    _, _, mg = AB.collect()
    sel = AB.select_config(mg)
    s = J("09b_ablacao_resumo.json")
    chosen = sel[sel["chosen"]].iloc[0]
    assert (chosen["strategy"], chosen["contrast"]) == (s["vencedor"]["strategy"],
                                                        s["vencedor"]["contrast"])
    ref = pd.DataFrame(s["escolha"]).set_index(["strategy", "contrast"])
    np.testing.assert_allclose(sel.set_index(["strategy", "contrast"]).loc[ref.index, "score"],
                               ref["score"], rtol=0, atol=EXACT)


def test_53_architecture_choice_and_54_operating_points():
    from tcc_diag.vision import experiment as E

    _runs_present([E.run_dir(**g) for g in E.grid()])
    rows, _, mg = E.collect()
    sa = E.select_arch(mg)
    assert sa.loc[sa["chosen"], "arch"].tolist() == [J("10_principal_resumo.json")["referencia"]
                                                     ["arch"]]
    frozen = J("11_pontos_operacao.json")
    assert V.array_sha256(mg["y"], *[mg[k] for k in sorted(k for k in mg if k != "y")]) == \
        frozen["val_sha256"]
    op = V.compute_operating_points(mg, E.ARCHS, E.SEEDS)
    for k, v in frozen["modelos"].items():
        for f in v:
            assert op[k][f] == pytest.approx(v[f], abs=EXACT), (k, f)
    ref = pd.DataFrame(J("10_principal_resumo.json")["execucoes"]).set_index(["arch", "seed"])
    np.testing.assert_allclose(rows.set_index(["arch", "seed"]).loc[ref.index, "val_auc"],
                               ref["val_auc"], rtol=0, atol=EXACT)


@pytest.mark.parametrize("stage", ["B", "C"])
def test_54bc_remediation_acceptance(stage):
    from tcc_diag.vision import remediation as R

    st = getattr(R, stage)
    _runs_present(list(R._runs(st).values()))
    need(st.cf_file)
    _, _, margins = R.collect(st)
    cf = R.counterfactual(st)  # lê o CSV versionado (não reexecuta as redes)
    bands = R.band_summary(st, R.band_diagnostic(st)) if "C6" in st.criteria["criterios"] \
        else None
    table = R.assess(st, margins, R.cf_summary(st, cf), R.rsna_margins(st), bands)
    acc = J(st.accept_file.name)
    ref = pd.DataFrame(acc["tabela"])
    for c in ref.columns:
        if ref[c].dtype == bool:
            assert table[c].tolist() == ref[c].tolist(), c
        elif ref[c].dtype.kind == "f":
            np.testing.assert_allclose(table[c], ref[c], rtol=0, atol=1e-9)  # JSON: 10 casas
    assert R.choose(st, margins, table)[0] == acc["escolhido"] is None
    assert J(st.criteria_file.name)["criterios"] == json.loads(json.dumps(st.criteria))[
        "criterios"]


def test_56_operating_points():
    from tcc_diag.vision import external as X

    _runs_present([*X.ft_models().values()])
    fv = X.ftval_margins()
    op = X.operating_points(fv)
    frozen = J("13_pontos_operacao.json")
    assert set(op) == set(frozen["modelos"])
    for k, v in frozen["modelos"].items():
        for f in v:
            assert op[k][f] == pytest.approx(v[f], abs=EXACT), (k, f)
    assert V.array_sha256(fv["y"], *[fv[k] for k in sorted(fv) if k not in ("y", "view")]) == \
        frozen["ftval_sha256"]


def test_59b_operating_points():
    from tcc_diag.vision import adaptation as A

    dirs = A.model_dirs()
    _runs_present([d for ds in dirs.values() for d in ds])
    op = J("13d_pontos_operacao.json")
    K = A.ab_table()
    val = K[K[A.SPLIT_COL] == "val"].reset_index(drop=True)
    is_aval = (val["ab_part"] == "A_val").to_numpy()
    for arm in ("referencia", *A.ARMS, "rem54c"):
        v = V.val_ensemble(dirs[arm])
        assert V.fit_temperature(v["margin"], v["y"]) == pytest.approx(op[arm]["T"], abs=EXACT)
        if arm in A.ARMS:
            assert np.array_equal(v["y"].to_numpy(), val["y"].to_numpy())
            thr = A.sens_threshold(v["margin"].to_numpy()[is_aval], v["y"].to_numpy()[is_aval])
            assert thr == pytest.approx(op[arm]["thr_secundario"], abs=EXACT)
            assert int(is_aval.sum()) == op[arm]["n_A_val"]
    # limiar recalibrado da referência, escolhido na metade A do teste oficial
    KT = pd.read_csv(TABLES_DIR / "11_teste_predicoes.csv").merge(K[["relpath", "ab_part"]],
                                                                  on="relpath")
    inA = KT["ab_part"].isin(["A", "A_val"]).to_numpy()
    ref = ens(KT, "efficientnet_b0")
    thr = A.sens_threshold(ref[inA], KT["y"].to_numpy()[inA])
    assert thr == pytest.approx(op["recalibra"]["thr_principal"], abs=EXACT)


def test_59c_and_59e_operating_points():
    from tcc_diag.vision import adaptation as A
    from tcc_diag.vision import adult as AD
    from tcc_diag.vision import vindr_adapt as VA

    dirs = [AD.run_dir(s) for s in SEEDS]
    _runs_present(dirs)
    v = V.val_ensemble(dirs)
    op = J("13e_ponto_operacao.json")
    assert V.fit_temperature(v["margin"], v["y"]) == pytest.approx(op["T"], abs=EXACT)
    assert len(v) == op["n_val"]

    vdirs = VA.model_dirs()
    _runs_present([d for ds in vdirs.values() for d in ds])
    op = J("13g_pontos_operacao.json")
    auc = {}
    for arm, ds in vdirs.items():
        v = V.val_ensemble(ds, keep=("image_id",))
        m, y = v["margin"].to_numpy(), v["y"].to_numpy()
        assert V.fit_temperature(m, y) == pytest.approx(op[arm]["T"], abs=EXACT)
        assert A.sens_threshold(m, y, VA.SENS_TARGET) == pytest.approx(op[arm]["thr_principal"],
                                                                       abs=EXACT)
        auc[arm] = float(roc_auc_score(y, m))
        assert auc[arm] == pytest.approx(op[arm]["auc_val"], abs=EXACT)
    assert VA.choose(auc) == op["escolha"]["escolhido"]


# ============================================================ 4. Grad-CAM (5.5), divisão v2 (5.8)


def test_55_gradcam_sanity_verdict_and_null_maps():
    from tcc_diag.vision import gradcam_study as GS

    s = J("12_gradcam_resumo.json")
    v = GS.sanity_verdict(pd.read_csv(GS.SANITY_FILE))
    for r in s["sanidade"]["veredito"]:
        assert bool(v.loc[r["arch"], "S1"]) is r["S1"] is True
        assert v.loc[r["arch"], "spearman_mediana"] == pytest.approx(r["spearman_mediana"],
                                                                     abs=EXACT)
    need(GS.OUT_DIR / "cams_test.npz")
    c = GS.load_cams("test")
    g = GS.groups(c["y"], GS.ensemble_margin(c, GS.REF))
    nulls = GS.null_mask(c, GS.REF).sum(axis=1)
    for r in s["mapas_nulos"]:
        for k in range(4):
            assert int(np.sum((g == r["grupo"]) & (nulls == k))) == r[f"{k} sementes nulas"]


def test_58_rsna_nih_split_rebuilt_from_raw_files():
    """A divisão por paciente real (que define o teste do módulo adulto) é refeita a partir dos
    arquivos brutos do NIH/RSNA e fica idêntica à versionada."""
    from tcc_diag.vision import rsna_nih as N

    need(N.MAPPING, N.ANN_ADJ, N.NIH_DIR / "novas_metadados.csv")
    T = N.build_table(pd.read_csv(N.NIH_DIR / "novas_metadados.csv"))
    S = N.splits_v2(T).set_index("patientId")
    ref = pd.read_csv(N.SPLITS_V2, dtype={"nih_patient": str})
    S = S.loc[ref["patientId"]]
    for c in ("split_v2", "balanced_v2", "adulto", "nih_patient", "cache_path", "origem"):
        assert S[c].tolist() == ref[c].tolist(), c
    assert S["class"].fillna("—").tolist() == ref["class"].fillna("—").tolist()
    np.testing.assert_array_equal(S["primary_label"].to_numpy(float),
                                  ref["primary_label"].to_numpy(float))
    s = J("13c_rsna_nih_resumo.json")
    assert N.label_agreement(T) == s["ingestao"]["concordancia_kaggle"]
    assert S["split_v2"].value_counts().to_dict() == s["v2"]["partes"]
    for a, b in (("teste_novo", "treino"), ("teste_novo", "validacao"), ("treino", "validacao")):
        assert N.patient_overlap(S.reset_index(), a, b) == 0.0
