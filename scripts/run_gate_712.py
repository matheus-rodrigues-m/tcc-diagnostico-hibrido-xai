"""Etapa 7.12: portão "isto é uma radiografia de tórax?" (ver `tcc_diag.vision.xray_gate`).

Fases (nesta ordem):
    python scripts/run_gate_712.py --fase criterios  # congela a regra, antes de qualquer medida
    python scripts/run_gate_712.py --fase casos      # não radiografias sintéticas (R22–R25)
    python scripts/run_gate_712.py --fase medir      # traços, ajuste, limiar, teste único, veredito
    python scripts/run_gate_712.py --fase criterios2 # 2.ª rodada: congela a regra nova
    python scripts/run_gate_712.py --fase medir2     # 2.ª rodada: reaproveita os traços
    python scripts/run_gate_712.py --fase criterios3 # 3.ª rodada: só blocos 3–4 + estabilidade
    python scripts/run_gate_712.py --fase medir3

As imagens de não radiografia (Caltech-101, Intel) passam pelo mesmo caminho da ferramenta
(`vision.prepare.prepare`); as radiografias, pelo cache de 256 px (paridade da 6.1).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tcc_diag.paths import PROJECT_ROOT
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import adult as AD
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import data as D
from tcc_diag.vision import domain as DM
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import prepare as PR
from tcc_diag.vision import vindr as VD
from tcc_diag.vision import vindr_adapt as VA
from tcc_diag.vision import xray_gate as XG
from tcc_diag.vision.preprocess import read_png

CASOS = PROJECT_ROOT / "casos_teste" / "raio_x"
CASOS_NAO = {"R22_paisagem_sintetica.png": "paisagem", "R23_veiculo_sintetico.png": "veículo",
             "R24_planta_sintetica.png": "planta", "R25_paisagem_cinza.png": "paisagem em cinza"}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------ casos sintéticos


def build_cases() -> None:
    """Desenhos simples, sem direitos de terceiros, para os casos versionados."""
    w, h = 640, 420
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    for y in range(h):  # céu em degradê
        d.line([(0, y), (w, y)], fill=(90 + y // 6, 150 + y // 8, 235))
    d.ellipse([480, 50, 560, 130], fill=(255, 220, 80))
    d.polygon([(0, 300), (160, 150), (300, 300)], fill=(90, 110, 130))
    d.polygon([(180, 300), (380, 120), (600, 300)], fill=(70, 95, 115))
    d.polygon([(330, 170), (380, 120), (425, 165)], fill=(245, 245, 250))
    d.rectangle([0, 300, w, h], fill=(70, 150, 60))
    im.save(CASOS / "R22_paisagem_sintetica.png")
    im.convert("L").save(CASOS / "R25_paisagem_cinza.png")

    im = Image.new("RGB", (w, h), (200, 225, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 300, w, h], fill=(80, 80, 85))
    d.rectangle([110, 200, 530, 290], fill=(200, 40, 40))
    d.polygon([(200, 200), (250, 140), (420, 140), (470, 200)], fill=(190, 35, 35))
    d.polygon([(260, 195), (290, 152), (350, 152), (350, 195)], fill=(170, 210, 235))
    d.polygon([(365, 195), (365, 152), (410, 152), (440, 195)], fill=(170, 210, 235))
    for cx in (210, 430):
        d.ellipse([cx - 45, 245, cx + 45, 335], fill=(30, 30, 30))
        d.ellipse([cx - 20, 270, cx + 20, 310], fill=(170, 170, 170))
    im.save(CASOS / "R23_veiculo_sintetico.png")

    im = Image.new("RGB", (w, h), (250, 248, 235))
    d = ImageDraw.Draw(im)
    d.rectangle([250, 330, 390, h], fill=(170, 90, 50))
    d.line([(320, 330), (320, 150)], fill=(40, 130, 40), width=10)
    d.ellipse([230, 230, 315, 270], fill=(60, 160, 60))
    d.ellipse([325, 200, 410, 240], fill=(60, 160, 60))
    for k in range(10):
        a = k * np.pi / 5
        cx, cy = 320 + 55 * np.cos(a), 120 + 55 * np.sin(a)
        d.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=(250, 200, 40))
    d.ellipse([290, 90, 350, 150], fill=(120, 70, 30))
    im.save(CASOS / "R24_planta_sintetica.png")


# ------------------------------------------------------------------ traços


def load_module():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = AR.XrayModule.load("pediatrico", dev)
    sha = AR.sha256_file(AR.module_dir("pediatrico") / AR.MANIFEST)
    return mod, sha


def feats_of(mod, tensors: list[torch.Tensor]) -> np.ndarray:
    out = []
    for i in range(0, len(tensors), 256):
        x = torch.stack(tensors[i:i + 256])
        out.append(np.concatenate(DM.block_features(mod.models, x, mod.device, XG.BLOCKS),
                                  axis=1))
    return np.concatenate(out).astype(np.float32)


def from_cache(mod, paths, log, nome) -> np.ndarray:
    paths = list(paths)
    parts = []
    for i in range(0, len(paths), 2048):
        t = [PR.to_tensor(read_png(D.CACHE_DIR / p), mod.contrast) for p in paths[i:i + 2048]]
        parts.append(feats_of(mod, t))
    log(f"{nome}: {len(paths)} radiografias")
    return np.concatenate(parts)


def from_files(mod, files, log, nome) -> tuple[np.ndarray, np.ndarray]:
    """Arquivos pelo caminho da ferramenta; devolve (traços, lido?) — arquivo ilegível não
    entra na medida (seria recusado antes, pelo preparo)."""
    files = list(files)
    ok = np.zeros(len(files), bool)
    parts = []
    for i in range(0, len(files), 1024):
        t = []
        for j, f in enumerate(files[i:i + 1024]):
            try:
                t.append(PR.prepare(f, mod.contrast)[0])
                ok[i + j] = True
            except PR.InvalidImageError:
                pass
        if t:
            parts.append(feats_of(mod, t))
    log(f"{nome}: {int(ok.sum())} de {len(files)} arquivos lidos")
    return (np.concatenate(parts) if parts else np.zeros((0, 1))), ok


def measure(log) -> dict:
    crit = V.freeze_document(XG.CRITERIA_FILE, XG.CRITERIA)
    if XG.SUMMARY.exists():
        raise SystemExit(f"{XG.SUMMARY.name} já existe: o teste do portão é lido uma vez")
    start = now()
    mod, sha = load_module()
    rng = np.random.default_rng(XG.SEED)

    K = A.ab_table()
    k_tr = K[K[A.SPLIT_COL] == "train"]
    k_tr = k_tr.iloc[np.sort(rng.choice(len(k_tr), XG.N_POS_TRAIN["kermany"], replace=False))]
    P = AD.parts()
    TT = pd.read_csv(VA.TRAIN_TABLE)
    T = VD.table()
    pos = {"treino_kermany": k_tr["cache_path"], "treino_adulto": P["train"]["cache_path"],
           "val_kermany": K[K[A.SPLIT_COL] == "val"]["cache_path"],
           "val_adulto": P["val"]["cache_path"],
           "teste_kermany_B": K[K["ab_part"] == "B"]["cache_path"],
           "teste_adulto": P["test"]["cache_path"],
           "teste_vindr": pd.concat([TT["cache_percentil"], T["cache_percentil"]])}
    F = {k: from_cache(mod, v, log, k) for k, v in pos.items()}

    N = XG.negatives()
    fn, ok = from_files(mod, N["arquivo"], log, "não radiografias")
    N = N[ok].reset_index(drop=True)

    casos_rx = sorted(p for p in CASOS.glob("R*") if p.name[:3] not in ("R19", "R20", "R21")
                      and p.name not in CASOS_NAO)
    casos_nao = [CASOS / n for n in CASOS_NAO]
    f_rx, ok_rx = from_files(mod, casos_rx, log, "casos (radiografias)")
    f_nao, ok_nao = from_files(mod, casos_nao, log, "casos (não radiografias)")

    xtr = np.concatenate([F["treino_kermany"], F["treino_adulto"],
                          fn[(N["conjunto"] == "treino").to_numpy()]])
    ytr = np.r_[np.ones(len(F["treino_kermany"]) + len(F["treino_adulto"])),
                np.zeros(int((N["conjunto"] == "treino").sum()))].astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 2, 13), cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="roc_auc", max_iter=5000, class_weight="balanced"))
    clf.fit(xtr, ytr)
    arrays = XG.gate_arrays(clf)
    s = {k: XG.score(arrays, v) for k, v in F.items()}
    sn = XG.score(arrays, fn)
    t = XG.threshold_for(np.r_[s["val_kermany"], s["val_adulto"]])
    val_neg = sn[(N["conjunto"] == "validacao").to_numpy()]
    log(f"C {float(clf[-1].C_[0]):.4g}; limiar {t:.4f}; validação: aceita "
        f"{np.mean(np.r_[s['val_kermany'], s['val_adulto']] >= t):.4f} das radiografias, "
        f"recusa {np.mean(val_neg < t):.4f} das não radiografias")

    acc = {k.replace("teste_", ""): float(np.mean(s[k] >= t))
           for k in ("teste_kermany_B", "teste_adulto", "teste_vindr")}
    teste = (N["conjunto"] == "teste").to_numpy()
    rej = float(np.mean(sn[teste] < t))
    Nt = N[teste].assign(score=sn[teste])
    por_cat = {f"{r.fonte}/{r.categoria}": float(np.mean(g["score"] < t))
               for r, g in ((g.iloc[0], g) for _, g in Nt.groupby(["fonte", "categoria"]))}
    s_rx, s_nao = XG.score(arrays, f_rx), XG.score(arrays, f_nao)
    lidos = [p for p, o in zip(casos_rx, ok_rx, strict=True) if o]
    casos = {**{p.name: {"radiografia": True, "aceita": bool(v >= t), "escore": float(v)}
                for p, v in zip(lidos, s_rx, strict=True)},
             **{p.name: {"radiografia": False, "aceita": bool(v >= t), "escore": float(v)}
                for p, v in zip(casos_nao, s_nao, strict=True)}}
    cases_ok = all(c["aceita"] == c["radiografia"] for c in casos.values())
    ver = XG.verdict(acc, rej, por_cat, cases_ok)
    pior = sorted(por_cat.items(), key=lambda kv: kv[1])[:8]
    log(f"teste: aceita {acc}; recusa {rej:.4f} das não radiografias; piores categorias {pior}")
    log(f"casos: {'todos certos' if cases_ok else casos}; veredito {ver}")

    np.savez_compressed(XG.FEATURES_FILE, **{f"pos_{k}": v for k, v in F.items()}, neg=fn)
    out = {"etapa": "7.12", "criterios_criados_em": crit["criado_em"], "inicio": start,
           "fim": now(), "C": float(clf[-1].C_[0]), "limiar": t,
           "n": {**{k: len(v) for k, v in F.items()},
                 "nao_radiografias": {c: int((N["conjunto"] == c).sum())
                                      for c in ("treino", "validacao", "teste")}},
           "categorias_teste_caltech": sorted(N.loc[teste & (N["fonte"] == "caltech101"),
                                                    "categoria"].unique().tolist()),
           "validacao": {"aceita_radiografias": float(np.mean(
               np.r_[s["val_kermany"], s["val_adulto"]] >= t)),
               "recusa_nao_radiografias": float(np.mean(val_neg < t))},
           "teste": {"aceita_por_fonte": acc, "recusa_geral": rej,
                     "recusa_por_categoria": por_cat, "piores_categorias": pior},
           "escores_resumo": {"radiografias_min_por_fonte": {k: float(v.min())
                                                              for k, v in s.items()},
                              "nao_radiografias_teste_max": float(sn[teste].max())},
           "casos_teste": casos, "veredito": ver}
    if ver["aprovado"]:
        doc = XG.save_gate(clf, {"limiar": t, "C": out["C"], "criterios": XG.CRITERIA_FILE.name,
                                 "etapa": "7.12"}, sha)
        out["artefato"] = {"arquivo": doc["arquivo"], "sha256": doc["sha256"]}
        log(f"aprovado: portão gravado em {XG.GATE_DIR}")
    else:
        log("REPROVADO: o portão não é instalado (consequência pré-registrada)")
    XG.SUMMARY.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def measure_r2(log) -> dict:
    """2.ª rodada: mesmos traços; VinDr no treino e na validação; limiar no ponto médio."""
    crit = V.freeze_document(XG.CRITERIA_FILE_R2, XG.CRITERIA_R2)
    if XG.SUMMARY_R2.exists():
        raise SystemExit(f"{XG.SUMMARY_R2.name} já existe: o teste é lido uma vez")
    start = now()
    Z = np.load(XG.FEATURES_FILE)
    TT = pd.read_csv(VA.TRAIN_TABLE)
    fv = Z["pos_teste_vindr"]
    f_tt, f_test = fv[:len(TT)], fv[len(TT):]
    part = TT["part"].to_numpy()
    F = {"treino_kermany": Z["pos_treino_kermany"], "treino_adulto": Z["pos_treino_adulto"],
         "treino_vindr": f_tt[part == "treino"],
         "val_kermany": Z["pos_val_kermany"], "val_adulto": Z["pos_val_adulto"],
         "val_vindr": f_tt[part != "treino"],
         "teste_kermany_B": Z["pos_teste_kermany_B"], "teste_adulto": Z["pos_teste_adulto"],
         "teste_vindr": f_test}
    N = XG.negatives()
    fn = Z["neg"]
    assert len(fn) == len(N)
    mod, sha = load_module()
    casos_rx = sorted(p for p in CASOS.glob("R*") if p.name[:3] not in ("R19", "R20", "R21")
                      and p.name not in CASOS_NAO)
    casos_nao = [CASOS / n for n in CASOS_NAO]
    f_rx, ok_rx = from_files(mod, casos_rx, log, "casos (radiografias)")
    f_nao, _ = from_files(mod, casos_nao, log, "casos (não radiografias)")

    tr_pos = [F["treino_kermany"], F["treino_adulto"], F["treino_vindr"]]
    neg_tr = fn[(N["conjunto"] == "treino").to_numpy()]
    xtr = np.concatenate([*tr_pos, neg_tr])
    ytr = np.r_[np.ones(sum(len(x) for x in tr_pos)), np.zeros(len(neg_tr))].astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 2, 13), cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="roc_auc", max_iter=5000, class_weight="balanced"))
    clf.fit(xtr, ytr)
    arrays = XG.gate_arrays(clf)
    s = {k: XG.score(arrays, v) for k, v in F.items()}
    sn = XG.score(arrays, fn)
    val_pos = np.r_[s["val_kermany"], s["val_adulto"], s["val_vindr"]]
    val_neg = sn[(N["conjunto"] == "validacao").to_numpy()]
    t, info = XG.midpoint_threshold(val_pos, val_neg)
    log(f"C {float(clf[-1].C_[0]):.4g}; validação: maior não radiografia "
        f"{info['maior_nao_radiografia']:.4f}, quantil 0,5% das radiografias "
        f"{info['quantil_radiografias']:.4f} → limiar {t:.4f}")
    acc = {k.replace("teste_", ""): float(np.mean(s[k] >= t))
           for k in ("teste_kermany_B", "teste_adulto", "teste_vindr")}
    teste = (N["conjunto"] == "teste").to_numpy()
    rej = float(np.mean(sn[teste] < t))
    Nt = N[teste].assign(score=sn[teste])
    por_cat = {f"{f}/{c}": float(np.mean(g["score"] < t))
               for (f, c), g in Nt.groupby(["fonte", "categoria"])}
    s_rx, s_nao = XG.score(arrays, f_rx), XG.score(arrays, f_nao)
    lidos = [p for p, o in zip(casos_rx, ok_rx, strict=True) if o]
    casos = {**{p.name: {"radiografia": True, "aceita": bool(v >= t), "escore": float(v)}
                for p, v in zip(lidos, s_rx, strict=True)},
             **{p.name: {"radiografia": False, "aceita": bool(v >= t), "escore": float(v)}
                for p, v in zip(casos_nao, s_nao, strict=True)}}
    cases_ok = all(c["aceita"] == c["radiografia"] for c in casos.values())
    ver = XG.verdict(acc, rej, por_cat, cases_ok)
    pior = sorted(por_cat.items(), key=lambda kv: kv[1])[:6]
    log(f"teste: aceita {acc}; recusa {rej:.4f}; piores categorias {pior}; casos "
        f"{'todos certos' if cases_ok else 'COM ERRO'}; veredito {ver}")
    out = {"etapa": "7.12, segunda rodada", "criterios_criados_em": crit["criado_em"],
           "inicio": start, "fim": now(), "C": float(clf[-1].C_[0]), "limiar": t,
           "limiar_info": info, "n": {k: len(v) for k, v in F.items()},
           "validacao": {"aceita_radiografias": float(np.mean(val_pos >= t)),
                         "aceita_por_fonte": {k: float(np.mean(s[k] >= t))
                                              for k in ("val_kermany", "val_adulto",
                                                        "val_vindr")},
                         "recusa_nao_radiografias": float(np.mean(val_neg < t))},
           "teste": {"aceita_por_fonte": acc, "recusa_geral": rej,
                     "recusa_intel": float(np.mean(Nt.loc[Nt["fonte"] == "intel", "score"] < t)),
                     "recusa_caltech": float(np.mean(
                         Nt.loc[Nt["fonte"] == "caltech101", "score"] < t)),
                     "recusa_por_categoria": por_cat, "piores_categorias": pior,
                     "radiografias_menor_escore": {k: float(s[k].min()) for k in
                                                   ("teste_kermany_B", "teste_adulto",
                                                    "teste_vindr")},
                     "nao_radiografias_maior_escore": float(sn[teste].max())},
           "casos_teste": casos, "veredito": ver}
    if ver["aprovado"]:
        doc = XG.save_gate(clf, {"limiar": t, "C": out["C"], "criterios": XG.CRITERIA_FILE_R2.name,
                                 "etapa": "7.12 (2.ª rodada)"}, sha)
        out["artefato"] = {"arquivo": doc["arquivo"], "sha256": doc["sha256"]}
        log(f"aprovado: portão gravado em {XG.GATE_DIR}")
    else:
        log("REPROVADO: o portão não é instalado; zona intermediária volta ao discente")
    XG.SUMMARY_R2.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def single_scores(arrays, items, dev) -> np.ndarray:
    """Escore de cada imagem sozinha (como na ferramenta), no dispositivo `dev`."""
    mod = AR.XrayModule.load("pediatrico", dev)
    out = []
    for kind, ref in items:
        x = (PR.to_tensor(read_png(D.CACHE_DIR / ref), mod.contrast) if kind == "cache"
             else PR.prepare(ref, mod.contrast)[0])
        f = np.concatenate(DM.block_features(mod.models, x.unsqueeze(0), mod.device,
                                             XG.BLOCKS_R3), axis=1)
        out.append(XG.score(arrays, f)[0])
    del mod
    torch.cuda.empty_cache()
    return np.array(out)


def measure_r3(log) -> dict:
    """3.ª rodada: traços dos blocos 3–4 (recortados), regra da 2.ª e o C4 de estabilidade."""
    crit = V.freeze_document(XG.CRITERIA_FILE_R3, XG.CRITERIA_R3)
    if XG.SUMMARY_R3.exists():
        raise SystemExit(f"{XG.SUMMARY_R3.name} já existe: o teste é lido uma vez")
    start = now()
    Z = np.load(XG.FEATURES_FILE)
    cut = XG.slice_blocks34
    TT = pd.read_csv(VA.TRAIN_TABLE)
    T = VD.table()
    K = A.ab_table()
    P = AD.parts()
    fv = cut(Z["pos_teste_vindr"])
    f_tt, f_test = fv[:len(TT)], fv[len(TT):]
    part = TT["part"].to_numpy()
    F = {"treino_kermany": cut(Z["pos_treino_kermany"]),
         "treino_adulto": cut(Z["pos_treino_adulto"]),
         "treino_vindr": f_tt[part == "treino"],
         "val_kermany": cut(Z["pos_val_kermany"]), "val_adulto": cut(Z["pos_val_adulto"]),
         "val_vindr": f_tt[part != "treino"],
         "teste_kermany_B": cut(Z["pos_teste_kermany_B"]),
         "teste_adulto": cut(Z["pos_teste_adulto"]),
         "teste_vindr": f_test}
    test_paths = {"teste_kermany_B": K[K["ab_part"] == "B"]["cache_path"].tolist(),
                  "teste_adulto": P["test"]["cache_path"].tolist(),
                  "teste_vindr": T["cache_percentil"].tolist()}
    N = XG.negatives()
    fn = cut(Z["neg"])
    assert len(fn) == len(N) and all(len(test_paths[k]) == len(F[k]) for k in test_paths)

    tr_pos = [F["treino_kermany"], F["treino_adulto"], F["treino_vindr"]]
    neg_tr = fn[(N["conjunto"] == "treino").to_numpy()]
    xtr = np.concatenate([*tr_pos, neg_tr])
    ytr = np.r_[np.ones(sum(len(x) for x in tr_pos)), np.zeros(len(neg_tr))].astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 2, 13), cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="roc_auc", max_iter=5000, class_weight="balanced"))
    clf.fit(xtr, ytr)
    arrays = XG.gate_arrays(clf)
    s = {k: XG.score(arrays, v) for k, v in F.items()}
    sn = XG.score(arrays, fn)
    val_pos = np.r_[s["val_kermany"], s["val_adulto"], s["val_vindr"]]
    val_neg = sn[(N["conjunto"] == "validacao").to_numpy()]
    t, info = XG.midpoint_threshold(val_pos, val_neg)
    log(f"C {float(clf[-1].C_[0]):.4g}; validação: maior não radiografia "
        f"{info['maior_nao_radiografia']:.4f}, quantil 0,5% das radiografias "
        f"{info['quantil_radiografias']:.4f} → limiar {t:.4f}")
    acc = {k.replace("teste_", ""): float(np.mean(s[k] >= t)) for k in test_paths}
    teste = (N["conjunto"] == "teste").to_numpy()
    rej = float(np.mean(sn[teste] < t))
    Nt = N[teste].assign(score=sn[teste])
    por_cat = {f"{f}/{c}": float(np.mean(g["score"] < t))
               for (f, c), g in Nt.groupby(["fonte", "categoria"])}

    # C4: estabilidade da decisão (amostra sorteada com a semente da regra)
    rng = np.random.default_rng(XG.SEED)
    neg_idx = rng.choice(np.flatnonzero(teste), XG.N_STAB, replace=False)
    pos_pool = [(k, i) for k in test_paths for i in range(len(test_paths[k]))]
    pos_pick = [pos_pool[j] for j in rng.choice(len(pos_pool), XG.N_STAB, replace=False)]
    items = ([("arquivo", N.loc[i, "arquivo"]) for i in neg_idx]
             + [("cache", test_paths[k][i]) for k, i in pos_pick])
    lote = np.r_[sn[neg_idx], [s[k][i] for k, i in pos_pick]]
    gpu1 = single_scores(arrays, items, "cuda")
    cpu1 = single_scores(arrays, items, "cpu")
    dec = {"lote_gpu": lote >= t, "sozinha_gpu": gpu1 >= t, "sozinha_cpu": cpu1 >= t}
    estab = {"lote_gpu×sozinha_gpu": float(np.mean(dec["lote_gpu"] == dec["sozinha_gpu"])),
             "sozinha_gpu×sozinha_cpu": float(np.mean(dec["sozinha_gpu"] == dec["sozinha_cpu"])),
             "lote_gpu×sozinha_cpu": float(np.mean(dec["lote_gpu"] == dec["sozinha_cpu"])),
             "maior_diferenca_de_escore": float(max(np.abs(lote - gpu1).max(),
                                                    np.abs(gpu1 - cpu1).max()))}
    c4 = all(v >= XG.STAB_MIN for k, v in estab.items() if "×" in k)
    log(f"C4 estabilidade: {estab} → {'ok' if c4 else 'FALHOU'}")

    casos_rx = sorted(p for p in CASOS.glob("R*") if p.name[:3] not in ("R19", "R20", "R21")
                      and p.name not in CASOS_NAO)
    casos_nao = [CASOS / n for n in CASOS_NAO]
    s_casos = single_scores(arrays, [("arquivo", str(p)) for p in casos_rx + casos_nao], "cuda")
    casos = {p.name: {"radiografia": p in casos_rx, "aceita": bool(v >= t), "escore": float(v)}
             for p, v in zip(casos_rx + casos_nao, s_casos, strict=True)}
    cases_ok = all(c["aceita"] == c["radiografia"] for c in casos.values())
    ver = XG.verdict(acc, rej, por_cat, cases_ok)
    ver["C4"] = bool(c4)
    ver["aprovado"] = bool(ver["aprovado"] and c4)
    pior = sorted(por_cat.items(), key=lambda kv: kv[1])[:6]
    log(f"teste: aceita {acc}; recusa {rej:.4f}; piores {pior}; casos "
        f"{'todos certos' if cases_ok else 'COM ERRO'}; veredito {ver}")
    out = {"etapa": "7.12, terceira rodada", "criterios_criados_em": crit["criado_em"],
           "inicio": start, "fim": now(), "C": float(clf[-1].C_[0]), "limiar": t,
           "limiar_info": info, "blocos": list(XG.BLOCKS_R3),
           "n": {k: len(v) for k, v in F.items()},
           "validacao": {"aceita_radiografias": float(np.mean(val_pos >= t)),
                         "recusa_nao_radiografias": float(np.mean(val_neg < t))},
           "teste": {"aceita_por_fonte": acc, "recusa_geral": rej,
                     "recusa_intel": float(np.mean(Nt.loc[Nt["fonte"] == "intel", "score"] < t)),
                     "recusa_caltech": float(np.mean(
                         Nt.loc[Nt["fonte"] == "caltech101", "score"] < t)),
                     "recusa_por_categoria": por_cat, "piores_categorias": pior},
           "estabilidade": estab, "casos_teste": casos, "veredito": ver}
    if ver["aprovado"]:
        doc = XG.save_gate(clf, {"limiar": t, "C": out["C"], "criterios": XG.CRITERIA_FILE_R3.name,
                                 "etapa": "7.12 (3.ª rodada)"}, sha_pediatrico(),
                           blocks=XG.BLOCKS_R3)
        out["artefato"] = {"arquivo": doc["arquivo"], "sha256": doc["sha256"]}
        log(f"aprovado: portão gravado em {XG.GATE_DIR}")
    else:
        for f in (XG.GATE_DIR / "portao.npz", XG.GATE_DIR / "portao.json"):
            f.unlink(missing_ok=True)  # o portão da 2.ª rodada não fica instalado
        log("REPROVADO: o portão não é instalado; zona intermediária volta ao discente")
    XG.SUMMARY_R3.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def sha_pediatrico() -> str:
    return AR.sha256_file(AR.module_dir("pediatrico") / AR.MANIFEST)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fase", required=True,
                    choices=["criterios", "casos", "medir", "criterios2", "medir2",
                             "criterios3", "medir3"])
    a = ap.parse_args()

    def log(msg: str) -> None:
        print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)

    if a.fase == "criterios":
        crit = V.freeze_document(XG.CRITERIA_FILE, XG.CRITERIA)
        log(f"regra do portão congelada em {crit['criado_em']}")
    elif a.fase == "casos":
        build_cases()
        log(f"casos sintéticos gravados: {', '.join(CASOS_NAO)}")
    elif a.fase == "criterios2":
        crit = V.freeze_document(XG.CRITERIA_FILE_R2, XG.CRITERIA_R2)
        log(f"regra da 2.ª rodada congelada em {crit['criado_em']}")
    elif a.fase == "medir2":
        measure_r2(log)
    elif a.fase == "criterios3":
        crit = V.freeze_document(XG.CRITERIA_FILE_R3, XG.CRITERIA_R3)
        log(f"regra da 3.ª rodada congelada em {crit['criado_em']}")
    elif a.fase == "medir3":
        measure_r3(log)
    else:
        measure(log)


if __name__ == "__main__":
    main()
