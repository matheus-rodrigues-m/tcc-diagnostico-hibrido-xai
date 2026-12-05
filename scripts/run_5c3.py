"""Fase 5C.1c / 5C.3: teste final da Fase 5C (ver `tcc_diag.vision.final_test`).

Fases:
    python scripts/run_5c3.py --fase criterios  # 5C.1c: limiar do Kermany e pré-registro
    python scripts/run_5c3.py --fase margens    # 5C.3: segmentação, margens e Grad-CAM, sem rótulos
    python scripts/run_5c3.py --fase ler        # 5C.3: rótulos entram; as cinco leituras
    python scripts/run_5c3.py --fase figura     # 5C.3: redesenha a figura (nada é recalculado)
    python scripts/run_5c3.py --fase teto       # 5C.4: teto do limiar, descritivo (post hoc)

A fase `criterios` só lê a validação do Kermany (para o limiar de 90% de sensibilidade do
`lj_kermany`) e o SHA-256 dos arquivos de predição dos comparadores. Nenhum teste é lido.

A fase `margens` monta os conjuntos de teste só com identificador e caminho (sem rótulos), grava
segmentação, margens e Grad-CAM nativo e congela o SHA-256 de cada arquivo num manifesto. A fase
`ler` confere esses SHA-256 e os dos comparadores, junta os rótulos e aplica as regras congeladas.
Cada fase roda uma vez: o manifesto e o resumo recusam ser regravados.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from tcc_diag.paths import FIGURES_DIR, METRICS_DIR, TABLES_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision import final_reading as FR
from tcc_diag.vision import final_test as FT
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import hospital_shift as HS
from tcc_diag.vision import lung_crop as LC
from tcc_diag.vision import pooled_probe as PP
from tcc_diag.vision import vindr as VD
from tcc_diag.vision import vindr_adapt as VA
from tcc_diag.vision.ablation import _boot_indices

COMPARATOR_FILES = {
    "coorte_54c_vindr (5.9d)": TABLES_DIR / "13f_vindr_predicoes.csv",
    "coorte_54c_metade_b (5.9b)": TABLES_DIR / "13d_b_predicoes.csv",
    "kermany_vindr_vindr (5.9e)": TABLES_DIR / "13g_vindr_teste_predicoes.csv",
    "duplicatas_vindr (5.9e)": METRICS_DIR / "13g_duplicatas_phash.csv",
}


def kermany_threshold(log) -> tuple[float, dict]:
    """Limiar de 90% de sensibilidade do `lj_kermany` na validação do Kermany."""
    arrays, doc = PP.load_probe(PP.K_ONLY)
    df = HS.loho_sets()["k_validacao"]
    stats = pd.read_csv(LC.STATS_FILE)
    st = stats[stats["conjunto"] == "k_validacao"].set_index("cache_path").loc[df["cache_path"]]
    boxes = LC.boxes_for(st.reset_index(), mode="justo")
    paths, y = df["cache_path"].to_numpy(), df["y"].to_numpy()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = HS.xrv_outputs(paths, dev, dataset=LC.CropDataset(paths, y, boxes))[1]
    m = PP.margin(arrays, feats)
    t = PP.sens_threshold(y, m)
    op = PP.operating_point(y, m, t)
    log(f"lj_kermany na validação do Kermany: limiar {t:.4f}, sensibilidade "
        f"{op['sensibilidade']:.3f}, especificidade {op['especificidade']:.3f}")
    return t, {"n": int(len(y)), "positivos": int(y.sum()), "ponto": op,
               "auc": float(roc_auc_score(y, m))}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def frozen_criteria() -> dict:
    """Pré-registro da 5C.1c como gravado (nada é recalculado)."""
    return json.loads(FT.CRITERIA_FILE.read_text(encoding="utf-8"))


def checked_probes(crit: dict) -> dict:
    """{modelo: números}; recusa artefato cujo SHA-256 não é o do pré-registro."""
    out = {}
    for n in FR.MODELS:
        arrays, doc = PP.load_probe(n)  # confere o .npz contra o .json
        if not crit["modelos"][n].endswith(doc["sha256"]):
            raise SystemExit(f"{n}: SHA-256 diferente do pré-registrado")
        out[n] = arrays
    return out


# ------------------------------------------------------------------ 5C.3, fase 1: margens


def margins_phase(log) -> dict:
    crit = frozen_criteria()
    if FR.MANIFEST.exists():
        raise SystemExit(f"{FR.MANIFEST.name} já existe: as margens só são gravadas uma vez")
    probes = checked_probes(crit)
    S = FR.test_sets()
    sizes = {k: len(v) for k, v in S.items()}
    if sizes != FR.EXPECTED:
        raise SystemExit(f"tamanhos inesperados: {sizes}")
    if any("y" in df or "label" in df for df in S.values()):
        raise SystemExit("coluna de rótulo nos conjuntos da fase de margens")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = now()
    log(f"pré-registro de {crit['criado_em']}; início {start}; {sum(sizes.values())} imagens")

    seg = LC.load_segmenter()
    parts = []
    for k, df in S.items():
        st = LC.segment(df["cache_path"].to_numpy(), dev, model=seg)
        st.insert(1, "conjunto", k)
        st.insert(2, "id", df["id"].to_numpy())
        parts.append(st)
        log(f"{k}: {st['plausivel'].mean():.1%} com segmentação plausível")
    del seg
    torch.cuda.empty_cache()
    stats = pd.concat(parts, ignore_index=True)
    stats.to_csv(FR.STATS_TEST, index=False, float_format="%.6g")

    rows, boxes_of = [], {}
    for k, df in S.items():
        st = stats[stats["conjunto"] == k].reset_index(drop=True)
        boxes = LC.boxes_for(st, mode="justo")
        boxes_of[k] = boxes
        paths = df["cache_path"].to_numpy()
        ds = LC.CropDataset(paths, np.zeros(len(paths), int), boxes)
        feats = HS.xrv_outputs(paths, dev, dataset=ds)[1]
        out = pd.DataFrame({"conjunto": k, "id": df["id"].to_numpy(),
                            "plausivel": st["plausivel"].to_numpy(),
                            "x0": boxes[:, 0], "y0": boxes[:, 1], "w": boxes[:, 2],
                            "h": boxes[:, 3]})
        for n in FR.MODELS:
            out[f"m_{n}"] = PP.margin(probes[n], feats)
        rows.append(out)
        log(f"{k}: margens dos dois modelos")
    margins = pd.concat(rows, ignore_index=True)
    margins.to_csv(FR.MARGINS_TEST, index=False, float_format="%.8g")

    # Grad-CAM nativo de todas as imagens do teste do VinDr (sem rótulos)
    v = S["v_teste"]
    paths = v["cache_path"].to_numpy()
    ds = LC.CropDataset(paths, np.zeros(len(paths), int), boxes_of["v_teste"])
    loader = D.make_loader(ds, batch_size=16, num_workers=4)
    base = CP.load_base().to(dev).eval()
    acc: dict[str, tuple[list, list]] = {n: ([], []) for n in FR.MODELS}
    for x, _ in loader:
        r = FR.lj_gradcam(base, probes, x)
        for n in FR.MODELS:
            acc[n][0].append(r[n][0])
            acc[n][1].append(r[n][1])
    del base
    torch.cuda.empty_cache()
    cams = {"id": v["id"].to_numpy().astype(str), "boxes": boxes_of["v_teste"]}
    vm = margins[margins["conjunto"] == "v_teste"]
    dif = {}
    for n in FR.MODELS:
        cams[f"cam_{n}"] = np.concatenate(acc[n][0]).astype(np.float32)
        cams[f"margem_{n}"] = np.concatenate(acc[n][1])
        dif[n] = float(np.max(np.abs(cams[f"margem_{n}"] - vm[f"m_{n}"].to_numpy())))
    FR.CAMS_TEST.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FR.CAMS_TEST, **cams)
    log(f"Grad-CAM nativo: {len(v)} imagens do VinDr; maior diferença de margem "
        f"{max(dif.values()):.1e}")

    man = V.freeze_document(FR.MANIFEST, {
        "etapa": "5C.3 (margens, sem rótulos)", "criterios_criados_em": crit["criado_em"],
        "inicio": start, "fim": now(), "n": sizes,
        "plausiveis": {k: float(st["plausivel"].mean())
                       for k, st in stats.groupby("conjunto", sort=False)},
        "artefatos_sha256": {n: crit["modelos"][n].split()[-1] for n in FR.MODELS},
        "gradcam_margem_max_diferenca": dif,
        "arquivos_sha256": {FR.STATS_TEST.name: V.file_sha256(FR.STATS_TEST),
                            FR.MARGINS_TEST.name: V.file_sha256(FR.MARGINS_TEST),
                            FR.CAMS_TEST.name: V.file_sha256(FR.CAMS_TEST)},
        "rotulos_lidos": False})
    log(f"manifesto congelado em {man['criado_em']} ({FR.MANIFEST.name})")
    return man


# ------------------------------------------------------------------ 5C.3, fase 2: leitura


def _mean_seeds(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return df[[f"{prefix}_s{s}" for s in E.SEEDS]].mean(axis=1).to_numpy()


def _bands(y, ms: dict, band, thr: dict) -> list[dict]:
    out = []
    for b in ["<1", "1-5", "6-17", "sem idade"]:
        k = np.asarray(band) == b
        yy = y[k]
        ok = yy.sum() >= 10 and (yy == 0).sum() >= 10
        row = {"faixa": b, "n": int(k.sum()), "pneumonias": int(yy.sum())}
        for n, m in ms.items():
            row[f"auc_{n}"] = float(roc_auc_score(yy, m[k])) if ok else None
            if n in thr:
                row[f"sens_{n}"] = float(np.mean(m[k][yy == 1] >= thr[n])) if yy.sum() else None
                row[f"esp_{n}"] = float(np.mean(m[k][yy == 0] < thr[n]))
        out.append(row)
    return out


def read_phase(log) -> dict:
    crit, man = frozen_criteria(), json.loads(FR.MANIFEST.read_text(encoding="utf-8"))
    if FR.SUMMARY.exists():
        raise SystemExit(f"{FR.SUMMARY.name} já existe: o teste só é lido uma vez")
    start = now()
    C: dict[str, bool] = {}
    C["ordem: pré-registro → margens (sem rótulos) → leitura"] = (
        crit["criado_em"] < man["inicio"] <= man["criado_em"] <= start)
    C["margens, segmentação e Grad-CAM idênticos aos do manifesto (SHA-256)"] = all(
        V.file_sha256(p) == man["arquivos_sha256"][p.name]
        for p in (FR.STATS_TEST, FR.MARGINS_TEST, FR.CAMS_TEST))
    checked_probes(crit)
    C["artefatos dos dois modelos com o SHA-256 pré-registrado"] = True
    C["comparadores com o SHA-256 pré-registrado"] = all(
        CP.sha256(p) == crit["comparadores"]["sha256_dos_arquivos"][k]
        for k, p in COMPARATOR_FILES.items())
    if not all(C.values()):
        raise SystemExit(f"conferência falhou antes dos rótulos: {C}")
    log("conferências antes dos rótulos: OK")

    tK = float(crit["leitura_1_principal_hospital_novo"]["limiar_principal"]["valor"])
    tF = float(PP.load_probe(PP.FINAL)[1]["limiar"])
    C["limiar do modelo final é o −3,1094 da 5C.2e"] = abs(tF + 3.1094) < 5e-5
    M = pd.read_csv(FR.MARGINS_TEST)
    mk, mf = f"m_{PP.K_ONLY}", f"m_{PP.FINAL}"

    # ---------------- rótulos entram aqui
    T = VD.table()
    Mv = M[M["conjunto"] == "v_teste"].reset_index(drop=True)
    C["margens do VinDr na ordem da tabela"] = bool((Mv["id"] == T["image_id"]).all())
    P13f, P13g = pd.read_csv(VD.PREDS), pd.read_csv(VA.TEST_PREDS)
    m54_all, mkv_all = _mean_seeds(P13f, "coorte_54c_percentil"), _mean_seeds(P13g, "kermany_vindr")
    pop = VD.in_population(T)
    dup = pd.read_csv(COMPARATOR_FILES["duplicatas_vindr (5.9e)"])
    dup_j = set(dup.loc[dup["tipo"] == "treino_oficial x teste", "j"].astype(int))
    nodup = np.array([i not in dup_j for i in range(len(T))])
    y_all = T["y"].to_numpy()
    C["população: 1.073 (170 pneumonias); sem duplicatas: 972 (168)"] = (
        int(pop.sum()), int(np.nansum(y_all[pop])), int((pop & nodup).sum()),
        int(np.nansum(y_all[pop & nodup]))) == (1073, 170, 972, 168)
    y1 = y_all[pop].astype(int)
    auc54 = roc_auc_score(y1, m54_all[pop])
    akv_nd = roc_auc_score(y_all[pop & nodup].astype(int), mkv_all[pop & nodup])
    akv_all = roc_auc_score(y1, mkv_all[pop])
    pub = {"coorte_54c_vindr": auc54, "kermany_vindr_sem_dup": akv_nd,
           "kermany_vindr_todas": akv_all}

    # ---------------- leitura 1: lj_kermany no VinDr (1.073)
    mK1, m541 = Mv[mk].to_numpy()[pop], m54_all[pop]
    b1 = _boot_indices(y1, FT.N_BOOT, FT.BOOT_SEED)
    a1 = FR.auc_ci(y1, mK1, b1)
    h1 = FR.paired(y1, mK1, m541, b1)
    pts1 = FR.points(y1, mK1, {"principal (limiar do Kermany)": tK, "margem 0": 0.0,
                               "oráculo (diagnóstico)": PP.sens_threshold(y1, mK1)})
    v1 = FT.verdict(a1["auc"], pts1["principal (limiar do Kermany)"]["sensibilidade"],
                    pts1["principal (limiar do Kermany)"]["especificidade"])
    L1 = {"n": int(len(y1)), "pneumonias": int(y1.sum()), "auc": a1,
          "previsao_pela_validacao": FT.VALIDATION_PREDICTION_KV,
          "previsao_dentro_do_ic": bool(a1["ic95"][0] <= FT.VALIDATION_PREDICTION_KV
                                        <= a1["ic95"][1]),
          "H1_contra_coorte_54c": h1, "H1_confirmada": FR.h1(h1), "pontos": pts1,
          "calibracao": FR.calibration(y1, mK1), "classificacao": v1}
    log(f"leitura 1: AUC {a1['auc']:.3f} {a1['ic95']}; H1 Δ {h1['diferenca']:+.3f} "
        f"p {h1['p_delong']:.2g}; {v1}")

    # ---------------- leitura 2: lj_kermany_vindr no VinDr (972 principal; 1.073 secundária)
    L2 = {}
    for label, mask in (("sem_duplicatas_principal", pop & nodup), ("todas_secundaria", pop)):
        y = y_all[mask].astype(int)
        mF, mkv, m54 = Mv[mf].to_numpy()[mask], mkv_all[mask], m54_all[mask]
        b = _boot_indices(y, FT.N_BOOT, FT.BOOT_SEED)
        a = FR.auc_ci(y, mF, b)
        cmp = {"kermany_vindr (5.9e)": FR.paired(y, mF, mkv, b),
               "coorte_54c": FR.paired(y, mF, m54, b)}
        for c, p in zip(cmp.values(), V.holm([c["p_delong"] for c in cmp.values()]),
                        strict=True):
            c["p_holm"] = float(p)
        pts = FR.points(y, mF, {"principal (−3,1094)": tF, "margem 0": 0.0,
                                "limiar do Kermany": tK})
        pp = pts["principal (−3,1094)"]
        L2[label] = {"n": int(len(y)), "pneumonias": int(y.sum()), "auc": a, "comparacoes": cmp,
                     "pontos": pts, "calibracao": FR.calibration(y, mF),
                     "classificacao": FT.verdict(a["auc"], pp["sensibilidade"],
                                                 pp["especificidade"])}
    l2 = L2["sem_duplicatas_principal"]
    log(f"leitura 2 (972): AUC {l2['auc']['auc']:.3f} {l2['auc']['ic95']}; "
        f"{l2['classificacao']}")

    # ---------------- leitura 3: metade B do Kermany
    K = A.ab_table()
    B = K[K["ab_part"] == "B"].reset_index(drop=True)
    Mb = M[M["conjunto"] == "k_metade_b"].reset_index(drop=True)
    B13d = pd.read_csv(A.B_PREDS)
    C["metade B na mesma ordem nos três arquivos"] = bool(
        (Mb["id"] == B["relpath"]).all() and (B13d["relpath"] == B["relpath"]).all())
    yb = B["y"].astype(int).to_numpy()
    bb = V.group_bootstrap_indices(B["patient_key"].to_numpy(), FT.N_BOOT, FT.BOOT_SEED)
    m54b = _mean_seeds(B13d, "coorte_54c")
    pub["coorte_54c_metade_b"] = roc_auc_score(yb, m54b)
    L3 = {"n": int(len(yb)), "pneumonias": int(yb.sum()),
          "pacientes": int(B["patient_key"].nunique()),
          "coorte_54c": FR.auc_ci(yb, m54b, bb)}
    for n, col in ((PP.FINAL, mf), (PP.K_ONLY, mk)):
        m = Mb[col].to_numpy()
        L3[n] = {"auc": FR.auc_ci(yb, m, bb), "contra_coorte_54c": FR.paired(yb, m, m54b, bb),
                 "pontos": FR.points(yb, m, {"−3,1094": tF, "limiar do Kermany": tK}),
                 "calibracao": FR.calibration(yb, m)}
    log(f"leitura 3 (metade B): final {L3[PP.FINAL]['auc']['auc']:.3f}; "
        f"só Kermany {L3[PP.K_ONLY]['auc']['auc']:.3f}")

    # ---------------- leitura 4: crianças do RSNA (só descritivo)
    inv = pd.read_csv(FR.RSNA_INVENTORY, usecols=["patientId", "age", "view", "class"])
    ch = inv[inv["age"] < 18].reset_index(drop=True)
    Mr = M[M["conjunto"] == "rsna_criancas"].reset_index(drop=True)
    C["RSNA na mesma ordem do inventário"] = bool((Mr["id"] == ch["patientId"]).all())
    cls = ch["class"].to_numpy()
    task = np.isin(cls, ["Lung Opacity", "Normal"])
    yr = (cls[task] == "Lung Opacity").astype(int)
    view = ch["view"].to_numpy()[task]
    br = _boot_indices(yr, FT.N_BOOT, FT.BOOT_SEED)
    L4 = {"n": int(task.sum()), "opacidade": int(yr.sum()), "normal": int((yr == 0).sum()),
          "nao_normal_a_parte": int((~task).sum())}
    for n, col in ((PP.K_ONLY, mk), (PP.FINAL, mf)):
        m = Mr[col].to_numpy()
        mt = m[task]
        L4[n] = {"auc": FR.auc_ci(yr, mt, br),
                 **{f"auc_{w}": float(roc_auc_score(yr[view == w], mt[view == w]))
                    for w in ("AP", "PA")},
                 "acima_do_limiar": {c: {"limiar do Kermany": float(np.mean(m[cls == c] >= tK)),
                                         "−3,1094": float(np.mean(m[cls == c] >= tF))}
                                     for c in ("Lung Opacity", "Normal",
                                               "No Lung Opacity / Not Normal")}}
    log(f"leitura 4 (RSNA, descritiva): {L4[PP.K_ONLY]['auc']['auc']:.3f} e "
        f"{L4[PP.FINAL]['auc']['auc']:.3f}")

    # ---------------- descritivo
    st = pd.read_csv(FR.STATS_TEST)
    sv = st[st["conjunto"] == "v_teste"]["plausivel"].to_numpy()[pop]
    sb = st[st["conjunto"] == "k_metade_b"]["plausivel"].to_numpy()
    sr = st[st["conjunto"] == "rsna_criancas"]["plausivel"].to_numpy()[task]
    plaus = {
        "vindr_populacao": {"todas": float(sv.mean()), "pneumonias": float(sv[y1 == 1].mean()),
                            "sem_achados": float(sv[y1 == 0].mean()),
                            "auc_so_plausiveis": {n: float(roc_auc_score(
                                y1[sv], Mv[c].to_numpy()[pop][sv])) for n, c in
                                ((PP.K_ONLY, mk), (PP.FINAL, mf))}},
        "kermany_b": {"todas": float(sb.mean()), "pneumonias": float(sb[yb == 1].mean()),
                      "normais": float(sb[yb == 0].mean()),
                      "auc_so_plausiveis": {n: float(roc_auc_score(yb[sb], Mb[c].to_numpy()[sb]))
                                            for n, c in ((PP.K_ONLY, mk), (PP.FINAL, mf))}},
        "rsna_criancas": {"todas": float(sr.mean()), "opacidade": float(sr[yr == 1].mean()),
                          "normal": float(sr[yr == 0].mean())},
    }
    band = T["age_band"].to_numpy()[pop]
    bands = _bands(y1, {PP.K_ONLY: mK1, PP.FINAL: Mv[mf].to_numpy()[pop], "coorte_54c": m541},
                   band, {PP.K_ONLY: tK, PP.FINAL: tF})
    groups = {g: {"n": int((T["group"] == g).sum()),
                  PP.K_ONLY: float(np.mean(Mv[mk].to_numpy()[(T["group"] == g).to_numpy()] >= tK)),
                  PP.FINAL: float(np.mean(Mv[mf].to_numpy()[(T["group"] == g).to_numpy()] >= tF))}
              for g in ["pneumonia", "sem_achados", "bronquiolite", "bronquite", "outra"]}

    # Grad-CAM nas pneumonias da população com caixa (as mesmas 162 da 5.9d e da 5.9e)
    ann = pd.read_csv(VD.ANNOTATIONS)
    g = T[pop & (T["y"] == 1)].reset_index(drop=True)
    masks = VD.box_masks(g, ann)
    keep = masks.reshape(len(g), -1).any(1)
    g, masks = g[keep].reset_index(drop=True), masks[keep]
    Z = np.load(FR.CAMS_TEST, allow_pickle=False)
    pos = pd.Series(np.arange(len(Z["id"])), index=Z["id"]).loc[g["image_id"]].to_numpy()
    loc = {}
    for n in FR.MODELS:
        full = FR.to_full_frame(Z[f"cam_{n}"][pos], Z["boxes"][pos])
        loc[n] = FR.localization(G.to_mass(full), masks)
    for n, f in (("coorte_54c (5.9d)", VD.GRADCAM_FILE), ("kermany_vindr (5.9e)", VA.GRADCAM_FILE)):
        Zo = np.load(f, allow_pickle=True)
        C[f"Grad-CAM de {n} nas mesmas imagens"] = bool((Zo["image_id"] == g["image_id"]).all())
        up = G.to_mass(G.upsample(np.mean([Zo[f"massa_s{s}"] for s in E.SEEDS], axis=0)))
        loc[n] = FR.localization(up, masks)
    loc["acaso (uniforme)"] = {"pointing_game": float(masks.reshape(len(masks), -1).mean(1).mean())}
    C["Grad-CAM em 162 pneumonias com caixa"] = len(masks) == 162
    log(f"Grad-CAM: pointing game {loc[PP.K_ONLY]['pointing_game']:.3f} e "
        f"{loc[PP.FINAL]['pointing_game']:.3f}")

    # ---------------- conferência dos números publicados e decisão
    C["comparadores reproduzem as AUCs publicadas (0,698; 0,988; 0,846; 0,855)"] = all(
        abs(pub[k] - FR.PUBLISHED[k]) < FR.PUBLISHED_TOL for k in FR.PUBLISHED)
    pf = L3[PP.FINAL]["pontos"]["−3,1094"]
    S = FT.substitution(h1=L1["H1_confirmada"], kermany_b_auc=L3[PP.FINAL]["auc"]["auc"],
                        vindr_verdict=l2["classificacao"], kermany_b_sens=pf["sensibilidade"],
                        kermany_b_spec=pf["especificidade"])
    log(f"substituição: {S}")
    out = {"etapa": "5C.3", "criterios_criados_em": crit["criado_em"],
           "manifesto_criado_em": man["criado_em"], "leitura_inicio": start, "fim": now(),
           "limiares": {"lj_kermany (Kermany)": tK, "lj_kermany_vindr (5C.2e)": tF},
           "aucs_publicadas_recalculadas": pub,
           "leitura_1_principal_hospital_novo": L1, "leitura_2_adaptacao_local": L2,
           "leitura_3_kermany_metade_b": L3, "leitura_4_criancas_rsna": L4,
           "leitura_5_brax": "não lida: acesso ainda não saiu (5C.1b)",
           "descritivo": {"plausibilidade": plaus, "faixas_de_idade": bands,
                          "grupos_acima_do_limiar": groups, "gradcam": loc},
           "substituicao_na_ferramenta": S,
           "conferencias": [{"nome": k, "ok": bool(v)} for k, v in C.items()]}
    FR.SUMMARY.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"resumo: {FR.SUMMARY.name}")
    figure(out, vindr_arrays())
    bad = [k for k, v in C.items() if not v]
    if bad:
        log(f"CONFERÊNCIAS QUE FALHARAM: {bad}")
    else:
        log(f"{len(C)}/{len(C)} conferências OK")
    return out


def vindr_arrays() -> dict:
    """Margens gravadas (Lj e comparadores) e rótulos do teste do VinDr, para a figura."""
    T, M = VD.table(), pd.read_csv(FR.MARGINS_TEST)
    Mv = M[M["conjunto"] == "v_teste"].reset_index(drop=True)
    assert (Mv["id"] == T["image_id"]).all()
    dup = pd.read_csv(COMPARATOR_FILES["duplicatas_vindr (5.9e)"])
    dup_j = set(dup.loc[dup["tipo"] == "treino_oficial x teste", "j"].astype(int))
    pop = VD.in_population(T)
    nodup = np.array([i not in dup_j for i in range(len(T))])
    return {"y": T["y"].to_numpy(), "pop": pop, "pop_nodup": pop & nodup,
            "lj_kermany": Mv[f"m_{PP.K_ONLY}"].to_numpy(),
            "lj_kermany_vindr": Mv[f"m_{PP.FINAL}"].to_numpy(),
            "coorte_54c": _mean_seeds(pd.read_csv(VD.PREDS), "coorte_54c_percentil"),
            "kermany_vindr (5.9e)": _mean_seeds(pd.read_csv(VA.TEST_PREDS), "kermany_vindr")}


CEILING_FILE = METRICS_DIR / "5c4_teto_descritivo.json"
CEILING_SENS = (0.85, 0.90)


def ceiling_phase(log) -> dict:
    """5C.4 (gate da 5C.3): S3 falhou pela AUC ou pelo limiar? Usa só margens já gravadas."""
    a = vindr_arrays()
    sets = {"sem_duplicatas (972)": a["pop_nodup"], "todas (1.073)": a["pop"]}
    out = {"etapa": "5C.4", "criado_em": now(),
           "natureza": "descritivo post hoc, pedido no gate da 5C.3; não decide nada e não "
                       "muda a decisão D5C.12",
           "pergunta": "no teste do VinDr, algum limiar daria sensibilidade ≥ 0,85 com "
                       "especificidade ≥ 0,70 (a parte de limiar da régua de 'aprovado')?",
           "conjuntos": {}}
    for label, mask in sets.items():
        y = a["y"][mask].astype(int)
        out["conjuntos"][label] = {
            n: {"auc": float(roc_auc_score(y, a[n][mask])),
                **{f"melhor_especificidade_com_sens_{s:.2f}": FR.best_specificity(y, a[n][mask], s)
                   for s in CEILING_SENS}}
            for n in ("lj_kermany", "lj_kermany_vindr", "kermany_vindr (5.9e)", "coorte_54c")}
    CEILING_FILE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"teto do limiar: {CEILING_FILE.name}")
    return out


def figure(out: dict, a: dict) -> None:
    """ROC das leituras 1 e 2, AUC por população e Grad-CAM (sem radiografias: vai ao git).
    Cores: azul = lj_kermany, laranja = lj_kermany_vindr, cinzas = EfficientNet."""
    C_N, C_P, INK2, GRAY2, GRID = "#257de0", "#f47230", "#666666", "#b5b5b5", "#e6e6e6"
    fmt = lambda v: f"{v:.3f}".replace(".", ",")  # noqa: E731
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.0), layout="constrained")
    L1, L2 = out["leitura_1_principal_hospital_novo"], out["leitura_2_adaptacao_local"]
    y1 = a["y"][a["pop"]].astype(int)
    for name, col, lw in (("lj_kermany", C_N, 1.8), ("coorte_54c", INK2, 1.0)):
        m = a[name][a["pop"]]
        f, t, _ = roc_curve(y1, m)
        ax[0].plot(f, t, color=col, lw=lw, label=f"{name} ({fmt(roc_auc_score(y1, m))})")
    p = L1["pontos"]["principal (limiar do Kermany)"]
    ax[0].plot(1 - p["especificidade"], p["sensibilidade"], "o", color=C_N, ms=4)
    ax[0].set_title("A. Leitura 1: hospital novo (1.073)\nponto = limiar do Kermany")
    mask2 = a["pop_nodup"]
    y2 = a["y"][mask2].astype(int)
    for name, col, lw in (("lj_kermany_vindr", C_P, 1.8), ("kermany_vindr (5.9e)", GRAY2, 1.2),
                          ("coorte_54c", INK2, 1.0)):
        m = a[name][mask2]
        f, t, _ = roc_curve(y2, m)
        ax[1].plot(f, t, color=col, lw=lw, label=f"{name} ({fmt(roc_auc_score(y2, m))})")
    p = L2["sem_duplicatas_principal"]["pontos"]["principal (−3,1094)"]
    ax[1].plot(1 - p["especificidade"], p["sensibilidade"], "o", color=C_P, ms=4)
    ax[1].set_title("B. Leitura 2: adaptação local (972)\nponto = limiar −3,11")
    for ax_ in ax[:2]:
        ax_.plot([0, 1], [0, 1], color=GRID, lw=0.8)
        ax_.add_patch(plt.Rectangle((0, 0.85), 0.30, 0.15, fill=False, ls="--", ec=INK2,
                                    lw=0.8))
        ax_.set_xlabel("1 − especificidade")
        ax_.set_ylabel("sensibilidade")
        ax_.legend(loc="lower right", fontsize=7, frameon=False)
    pops = ["VinDr\n(1.073 / 972)", "Kermany\nmetade B", "crianças do\nRSNA*"]
    L3, L4 = out["leitura_3_kermany_metade_b"], out["leitura_4_criancas_rsna"]
    vals = {"lj_kermany": [L1["auc"], L3["lj_kermany"]["auc"], L4["lj_kermany"]["auc"]],
            "lj_kermany_vindr": [L2["sem_duplicatas_principal"]["auc"],
                                 L3["lj_kermany_vindr"]["auc"], L4["lj_kermany_vindr"]["auc"]]}
    xs = np.arange(3)
    for k, (n, col) in enumerate((("lj_kermany", C_N), ("lj_kermany_vindr", C_P))):
        a_ = np.array([v["auc"] for v in vals[n]])
        lo = a_ - np.array([v["ic95"][0] for v in vals[n]])
        hi = np.array([v["ic95"][1] for v in vals[n]]) - a_
        ax[2].bar(xs + (k - 0.5) * 0.38, a_, 0.38, color=col, label=n, yerr=[lo, hi],
                  error_kw={"lw": 0.8, "capsize": 2})
    ax[2].axhline(0.90, color=INK2, lw=0.8, ls="--")
    ax[2].axhline(0.80, color=INK2, lw=0.8, ls=":")
    ax[2].set_xticks(xs, pops)
    ax[2].set_ylim(0.5, 1.12)
    ax[2].set_title("C. AUC (IC 95%) por população\n*só descritivo (RSNA no pré-treino)")
    ax[2].legend(loc="upper center", ncol=2, fontsize=7, frameon=False)
    loc = out["descritivo"]["gradcam"]
    names = ["coorte_54c (5.9d)", "kermany_vindr (5.9e)", "lj_kermany", "lj_kermany_vindr",
             "acaso (uniforme)"]
    vals_pg = [loc[n]["pointing_game"] for n in names]
    ax[3].bar(range(5), vals_pg, color=[INK2, GRAY2, C_N, C_P, GRID])
    for i, v in enumerate(vals_pg):
        ax[3].text(i, v + 0.01, fmt(v), ha="center", fontsize=7)
    ax[3].set_xticks(range(5), ["coorte\n54c", "kermany\nvindr", "lj\nkermany",
                                "lj kermany\nvindr", "acaso"], fontsize=7)
    ax[3].set_ylim(0, max(0.7, max(vals_pg) + 0.1))
    ax[3].set_title("D. Grad-CAM: pico dentro da caixa\n(162 pneumonias do VinDr)")
    fig.savefig(FIGURES_DIR / "5c3_teste_final.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", required=True,
                    choices=["criterios", "margens", "ler", "figura", "teto"])
    a = ap.parse_args()

    def log(msg: str) -> None:
        print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)

    if a.fase == "margens":
        margins_phase(log)
        return
    if a.fase == "ler":
        read_phase(log)
        return
    if a.fase == "teto":
        ceiling_phase(log)
        return
    if a.fase == "figura":  # só redesenha, a partir do resumo e das margens gravadas
        figure(json.loads(FR.SUMMARY.read_text(encoding="utf-8")), vindr_arrays())
        return
    if not PP.SUMMARY_E.exists():
        raise SystemExit("rode antes a 5C.2e (scripts/run_5c2.py --fase final_treinar)")
    t, info = kermany_threshold(log)
    art = {n: PP.load_probe(n)[1]["sha256"] for n in (PP.K_ONLY, PP.FINAL)}
    comp = {k: CP.sha256(p) for k, p in COMPARATOR_FILES.items()}
    crit = V.freeze_document(FT.CRITERIA_FILE, FT.criteria(
        kermany_threshold=t, artifacts=art, comparators=comp) | {"limiar_do_kermany_info": info})
    log(f"teste final pré-registrado em {crit['criado_em']} ({FT.CRITERIA_FILE.name})")


if __name__ == "__main__":
    main()
