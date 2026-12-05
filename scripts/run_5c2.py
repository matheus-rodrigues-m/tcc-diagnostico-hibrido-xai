"""Fase 5C.2: escolha, deixando um hospital de fora, do modelo pediátrico (ver `hospital_shift`).

Fases:
    python scripts/run_5c2.py --fase fumaca     # 5C.2a: confere a TorchXRayVision só no treino
    python scripts/run_5c2.py --fase criterios  # 5C.2b: congela os critérios (D5C.4)
    python scripts/run_5c2.py --fase treinar    # 5C.2b: 6 ajustes finos de F, pausa entre eles
    python scripts/run_5c2.py --fase avaliar    # 5C.2b: Z, L, R e F nas validações; escolha
    python scripts/run_5c2.py --fase recorte_criterios  # 5C.2c: congela as regras do recorte
    python scripts/run_5c2.py --fase recorte_controle   # 5C.2c: segmenta e mede a plausibilidade
    python scripts/run_5c2.py --fase recorte_adendo     # 5C.2c: congela a caixa justa (Lj)
    python scripts/run_5c2.py --fase recorte_avaliar    # 5C.2c: L, Lc e Lj; escolha
    python scripts/run_5c2.py --fase aumento_figura     # 5C.2d: figura das cópias aumentadas
    python scripts/run_5c2.py --fase aumento_criterios  # 5C.2d: congela a aumentação
    python scripts/run_5c2.py --fase aumento_avaliar    # 5C.2d: Lj e La; escolha
    python scripts/run_5c2.py --fase final_criterios    # 5C.2e: congela a leitura da regra
    python scripts/run_5c2.py --fase final_treinar      # 5C.2e: Lj com Kermany + VinDr; limiar

A fase `fumaca` não lê nenhuma validação nem teste: usa 200 imagens do treino do Kermany
(estratificadas) para conferir (1) que a entrada do projeto equivale à da biblioteca, (2) que a
saída "Pneumonia" sem treino separa as classes acima do acaso e (3) que o ajuste fino da
DenseNet cabe na GPU de 4 GB com o lote do projeto (32, precisão mista).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import FIGURES_DIR, METRICS_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import data as D
from tcc_diag.vision import device_aug as DA
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import hospital_shift as HS
from tcc_diag.vision import lung_crop as LC
from tcc_diag.vision import pooled_probe as PP
from tcc_diag.vision.ablation import _boot_indices, auc_rows, is_done
from tcc_diag.vision.models import XRAY_PRETRAINED, build_model
from tcc_diag.vision.preprocess import read_png
from tcc_diag.vision.train import stratified_subset

SMOKE_FILE = METRICS_DIR / "5c2a_fumaca.json"
N_SMOKE = 200


def smoke(log=print) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = HS.loho_sets()["k_treino"]
    idx = stratified_subset(tr["y"].to_numpy(), N_SMOKE, seed=0)
    paths, y = tr["cache_path"].to_numpy()[idx], tr["y"].to_numpy()[idx]

    base = CP.load_base().to(dev).eval()
    zs = CP.XrvZeroShot(base).to(dev).eval()
    ds = D.XrayDataset(paths, y)
    ours, lib = [], []
    resize = xrv.datasets.XRayResizer(224, engine="cv2")
    with torch.inference_mode():
        for i in range(len(ds)):
            x, _ = ds[i]
            ours.append(float((zs(x[None].to(dev))[:, 1]).item()))
            img = xrv.utils.normalize(read_png(D.CACHE_DIR / paths[i]), 255)[None]
            t = torch.from_numpy(resize(img)).float()[None].to(dev)
            lib.append(float(base.classifier(base.features2(t))[0, 8].item()))
    ours, lib = np.array(ours), np.array(lib)
    r = float(np.corrcoef(ours, lib)[0, 1])
    auc_ours, auc_lib = roc_auc_score(y, ours), roc_auc_score(y, lib)
    log(f"entrada: correlação {r:.4f}; diferença máxima {np.abs(ours - lib).max():.3f}")
    log(f"AUC sem treino em {N_SMOKE} imagens do treino: {auc_ours:.3f} (caminho da biblioteca "
        f"{auc_lib:.3f})")
    del zs, base

    # Cabe na GPU? Um passo de treino com o lote do projeto, precisão mista.
    mem = None
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = build_model(XRAY_PRETRAINED).to(dev).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler()
        xb = torch.stack([ds[i][0] for i in range(32)]).to(dev)
        yb = torch.as_tensor(y[:32]).to(dev)
        t0 = time.perf_counter()
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(m(xb), yb)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        mem = torch.cuda.max_memory_allocated() / 2**20
        step = (time.perf_counter() - t0) / 3
        log(f"ajuste fino: pico de memória {mem:.0f} MiB; {step:.2f} s por lote de 32")
        del m, opt
    out = {
        "etapa": "5C.2a", "criado_em": datetime.now().isoformat(timespec="seconds"),
        "conjunto": f"{N_SMOKE} imagens do treino do Kermany (estratificadas, semente 0); "
                    "nenhuma validação nem teste lido",
        "peso": CP.WEIGHTS, "sha256": CP.WEIGHTS_SHA256,
        "entrada": {"correlacao_com_a_biblioteca": r,
                    "diferenca_maxima_de_margem": float(np.abs(ours - lib).max()),
                    "nota": "a biblioteca redimensiona com cv2 (INTER_AREA) e o projeto com o "
                            "torchvision (antialias); a diferença vem só daí"},
        "auc_sem_treino_no_treino": {"projeto": auc_ours, "biblioteca": auc_lib,
                                     "positivos": int(y.sum()), "n": int(len(y))},
        "gpu": {"dispositivo": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                "pico_mib_ajuste_fino_lote_32": mem,
                "segundos_por_lote": step if mem is not None else None},
    }
    SMOKE_FILE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def gpu_temp() -> str:
    try:
        cmd = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + " °C"
    except Exception:  # noqa: BLE001
        return "?"


def frozen() -> dict:
    if not HS.CRITERIA_FILE.exists():
        raise SystemExit("rode antes --fase criterios")
    return V.freeze_document(HS.CRITERIA_FILE, HS.CRITERIA)  # recusa se o código mudou


def train(pause_s: int, log) -> None:
    crit = frozen()
    log(f"critérios de {crit['criado_em']}")
    sets = HS.loho_sets()
    grid = HS.f_grid()
    first = True
    for i, g in enumerate(grid, 1):
        d, cfg = HS.f_run_dir(**g), HS.f_config(**g)
        tag = f"[{i}/{len(grid)}] {d.name}"
        if is_done(d, cfg):
            log(f"{tag}: já executada")
            continue
        if not first and pause_s:
            log(f"pausa de {pause_s // 60} min (GPU {gpu_temp()})")
            time.sleep(pause_s)
        first = False
        log(f"{tag}: treinando (GPU {gpu_temp()})")
        r = HS.train_f(**g, sets=sets, log=None)
        log(f"{tag}: melhor época {r['best']['epoch']}, AUC na parada "
            f"{r['best']['val_auc']:.4f}, {r['total_s'] / 60:.1f} min (GPU {gpu_temp()})")


def evaluate(log) -> dict:
    crit = frozen()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for g in HS.f_grid():
        if not is_done(HS.f_run_dir(**g), HS.f_config(**g)):
            raise SystemExit(f"treino incompleto: {HS.f_run_dir(**g).name}")
    starts = [json.loads((HS.f_run_dir(**g) / "post.json").read_text(encoding="utf-8"))["inicio"]
              for g in HS.f_grid()]
    S = HS.loho_sets()
    P = {d: HS.direction_sets(S, d) for d in HS.DIRECTIONS}
    ys = {d: P[d]["medida"]["y"].to_numpy() for d in HS.DIRECTIONS}
    log("TorchXRayVision: margens sem treino e traços")
    xo = {k: HS.xrv_outputs(S[k]["cache_path"].to_numpy(), dev) for k in S}
    M, inside, notes = {c: {} for c in HS.CANDIDATES_NET}, {}, {}
    for d in HS.DIRECTIONS:
        tr, stop, meas = P[d]["treino"], P[d]["parada"], P[d]["medida"]
        key = {id(S[k]): k for k in S}
        ktr, kst, kme = key[id(tr)], key[id(stop)], key[id(meas)]
        M["Z"][d] = xo[kme][0]
        M["L"][d], notes[f"L {d}"] = HS.linear_probe(xo[ktr][1], tr["y"].to_numpy(), xo[kme][1])
        l_in, _ = HS.linear_probe(xo[ktr][1], tr["y"].to_numpy(), xo[kst][1])
        log(f"{d}: R e F na validação do hospital de fora e na de origem")
        dirs = {"R": HS.r_dirs()[d], "F": HS.f_dirs()[d]}
        for c in ("R", "F"):
            M[c][d] = A.margins_on(meas["cache_path"].to_numpy(), dirs[c], dev)
            own = A.margins_on(stop["cache_path"].to_numpy(), dirs[c], dev)
            inside[f"{c} {d}"] = float(np.mean([roc_auc_score(stop["y"], own[:, j])
                                                for j in range(own.shape[1])]))
        inside[f"L {d}"] = float(roc_auc_score(stop["y"], l_in))
    res = HS.select(M, ys)
    chosen = res.loc[res["escolhido"], "candidato"].item()
    trains = []
    for g in HS.f_grid():
        r = json.loads((HS.f_run_dir(**g) / "run.json").read_text(encoding="utf-8"))
        trains.append({"sentido": g["direction"], "semente": g["seed"],
                       "epocas": r["epochs_run"], "melhor_epoca": r["best"]["epoch"],
                       "auc_parada": r["best"]["val_auc"], "min": r["total_s"] / 60})
    rows = []
    for c in HS.CANDIDATES_NET:
        for d in HS.DIRECTIONS:
            m = np.atleast_2d(M[c][d].T).T
            meas = P[d]["medida"]
            for j in range(m.shape[1]):
                rows.append(pd.DataFrame({"candidato": c, "sentido": d, "coluna": j,
                                          "image_id": meas["image_id"].to_numpy(),
                                          "y": meas["y"].to_numpy(), "margem": m[:, j]}))
    pd.concat(rows).to_csv(HS.MARGINS_B, index=False, float_format="%.6g")
    out = {
        "etapa": "5C.2b", "criado_em": datetime.now().isoformat(timespec="seconds"),
        "criterios_criados_em": crit["criado_em"],
        "ordem_ok": crit["criado_em"] < min(starts),
        "primeiro_treino_de_F": min(starts),
        "treinos_F": trains,
        "sonda_linear": notes,
        "auc_no_hospital_de_origem_descritivo": inside,
        "escolha": json.loads(res.to_json(orient="records", force_ascii=False)),
        "escolhido": chosen,
        "margens_por_imagem": str(HS.MARGINS_B.name) + " (data/interim, fora do git)",
    }
    HS.SUMMARY_B.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(res.to_string(index=False))
    log(f"escolhido: {chosen}")
    return out


# ------------------------------------------------------------------ 5C.2c: recorte do pulmão


def frozen_c() -> dict:
    frozen()
    if not LC.CRITERIA_FILE.exists():
        raise SystemExit("rode antes --fase recorte_criterios")
    return V.freeze_document(LC.CRITERIA_FILE, LC.CRITERIA)


def frozen_add() -> dict:
    if not LC.ADDENDUM_FILE.exists():
        raise SystemExit("rode antes --fase recorte_adendo")
    return V.freeze_document(LC.ADDENDUM_FILE, LC.ADDENDUM)


def crop_grid(S: dict, stats: pd.DataFrame, key: str, path, n: int = 12,
              justo: bool = False) -> None:
    """Grade de exemplos (metade de cada classe; inclui reprovadas, se houver) com as caixas
    dos pulmões e o quadrado de recorte."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    df = S[key].merge(stats, on="cache_path", how="left", validate="one_to_one")
    rng = np.random.default_rng(0)
    bad = df.index[~df["plausivel"]].to_numpy()
    pick = list(rng.choice(bad, min(len(bad), n // 4), replace=False)) if len(bad) else []
    for c in (0, 1):
        pool = np.setdiff1d(df.index[df["y"] == c].to_numpy(), pick)
        pick += list(rng.choice(pool, (n - len(pick)) // (2 - c), replace=False))
    fig, axs = plt.subplots(2, n // 2, figsize=(2.2 * n // 2, 4.8))
    for ax, i in zip(axs.ravel(), pick, strict=False):
        r = df.loc[i]
        img = read_png(D.CACHE_DIR / r["cache_path"])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        h, w = img.shape
        for side, col in (("dir", "#2a9d8f"), ("esq", "#e9c46a")):
            if r[f"area_{side}"] > 0:
                ax.add_patch(Rectangle((r[f"x0_{side}"] * w, r[f"y0_{side}"] * h),
                                       (r[f"x1_{side}"] - r[f"x0_{side}"]) * w,
                                       (r[f"y1_{side}"] - r[f"y0_{side}"]) * h,
                                       fill=False, ec=col, lw=1))
        if r["plausivel"]:
            x0, y0, sd = LC.crop_box(r.to_dict(), w)
            ax.add_patch(Rectangle((x0, y0), sd, sd, fill=False, ec="#e76f51", lw=1.5, ls="--"))
            if justo:
                a, b, bw, bh = LC.tight_box(r.to_dict(), w)
                ax.add_patch(Rectangle((a, b), bw, bh, fill=False, ec="#e63946", lw=1.5))
        ax.set_title(f"{'pneumonia' if r['y'] else 'normal'}"
                     f"{'' if r['plausivel'] else ' · reprovada'}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"5C.2c: pulmões segmentados e recorte ({key})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def crop_qc(log) -> dict:
    crit = frozen_c()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = HS.loho_sets()
    log(f"regras do recorte de {crit['criado_em']}; segmentando {sum(map(len, S.values()))} "
        f"imagens (GPU {gpu_temp()})")
    start = datetime.now().isoformat(timespec="seconds")
    seg = LC.load_segmenter()
    parts = []
    for k, df in S.items():
        st = LC.segment(df["cache_path"].to_numpy(), dev, model=seg)
        st.insert(1, "conjunto", k)
        parts.append(st)
        log(f"{k}: {st['plausivel'].mean():.1%} plausíveis (GPU {gpu_temp()})")
    del seg
    torch.cuda.empty_cache()
    stats = pd.concat(parts, ignore_index=True)
    stats.to_csv(LC.STATS_FILE, index=False, float_format="%.6g")
    rows = {}
    for k, st in stats.groupby("conjunto", sort=False):
        y = S[k].set_index("cache_path").loc[st["cache_path"], "y"].to_numpy()
        tot = st["area_dir"] + st["area_esq"]
        rows[k] = {
            "n": len(st), "plausiveis": float(st["plausivel"].mean()),
            "plausiveis_normais": float(st["plausivel"][y == 0].mean()),
            "plausiveis_pneumonias": float(st["plausivel"][y == 1].mean()),
            "falhas": {
                "falta_um_pulmao": int(((st["area_dir"] < LC.MIN_LUNG)
                                        | (st["area_esq"] < LC.MIN_LUNG)).sum()),
                "lados_trocados": int((st["cx_dir"] >= st["cx_esq"]).sum()),
                "area_fora_da_faixa": int(((tot < LC.AREA_RANGE[0])
                                           | (tot > LC.AREA_RANGE[1])).sum())},
            "area_dos_pulmoes_mediana": float(tot.median()),
            "lado_do_recorte_mediano_px": float(np.median(
                LC.boxes_for(st.reset_index(drop=True))[st["plausivel"].to_numpy(), 2]))
            if st["plausivel"].any() else None,
        }
    passed = all(rows[k]["plausiveis"] >= LC.MIN_PASS for k in ("k_treino", "v_treino"))
    crop_grid(S, stats, "k_treino", FIGURES_DIR / "5c2c_recorte_kermany.png")
    crop_grid(S, stats, "v_treino", FIGURES_DIR / "5c2c_recorte_vindr.png")
    out = {"etapa": "5C.2c (controle)", "criado_em": datetime.now().isoformat(timespec="seconds"),
           "criterios_criados_em": crit["criado_em"], "segmentacao_inicio": start,
           "ordem_ok": crit["criado_em"] < start, "conjuntos": rows,
           "aprovado_nos_dois_treinos": passed,
           "estatisticas_por_imagem": f"{LC.STATS_FILE.name} (data/interim, fora do git)"}
    LC.QC_FILE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"controle de qualidade: {'aprovado' if passed else 'REPROVADO'} nos dois treinos")
    return out


def crop_evaluate(log) -> dict:
    crit, add = frozen_c(), frozen_add()
    qc = json.loads(LC.QC_FILE.read_text(encoding="utf-8"))
    if not add["criado_em"] < datetime.now().isoformat(timespec="seconds"):
        raise SystemExit("adendo com data inválida")
    if not qc["aprovado_nos_dois_treinos"]:
        raise SystemExit("controle de qualidade reprovado: Lc não é avaliado (L continua)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = HS.loho_sets()
    stats = pd.read_csv(LC.STATS_FILE)
    start = datetime.now().isoformat(timespec="seconds")
    feats = {c: {} for c in LC.CANDIDATES_CROP}
    for k, df in S.items():
        st = stats[stats["conjunto"] == k].set_index("cache_path").loc[df["cache_path"]]
        paths, y = df["cache_path"].to_numpy(), df["y"].to_numpy()
        feats["L"][k] = HS.xrv_outputs(paths, dev)[1]
        for c, mode in (("Lc", "quadrado"), ("Lj", "justo")):
            boxes = LC.boxes_for(st.reset_index(), mode=mode)
            feats[c][k] = HS.xrv_outputs(paths, dev, dataset=LC.CropDataset(paths, y, boxes))[1]
        log(f"{k}: traços sem recorte, com o quadrado e com a caixa justa (GPU {gpu_temp()})")
    name = {id(v): k for k, v in S.items()}
    M, ys, inside, notes = {c: {} for c in LC.CANDIDATES_CROP}, {}, {}, {}
    for d in HS.DIRECTIONS:
        P = HS.direction_sets(S, d)
        ktr, kst, kme = (name[id(P[r])] for r in ("treino", "parada", "medida"))
        ys[d] = P["medida"]["y"].to_numpy()
        for c in LC.CANDIDATES_CROP:
            F_ = feats[c]
            M[c][d], notes[f"{c} {d}"] = HS.linear_probe(F_[ktr], P["treino"]["y"].to_numpy(),
                                                         F_[kme])
            own, _ = HS.linear_probe(F_[ktr], P["treino"]["y"].to_numpy(), F_[kst])
            inside[f"{c} {d}"] = float(roc_auc_score(P["parada"]["y"], own))
    res = HS.select(M, ys, order=LC.CANDIDATES_CROP)
    chosen = res.loc[res["escolhido"], "candidato"].item()
    # descritivo: AUC do Lc só nas imagens da medida que passaram no controle
    only_ok = {}
    for d in HS.DIRECTIONS:
        meas = HS.direction_sets(S, d)["medida"]
        k = name[id(meas)]
        ok = (stats[stats["conjunto"] == k].set_index("cache_path")
              .loc[meas["cache_path"], "plausivel"].to_numpy())
        only_ok[d] = {c: float(roc_auc_score(ys[d][ok], M[c][d][ok]))
                      for c in LC.CANDIDATES_CROP} | {"n": int(ok.sum())}
    rows = [pd.DataFrame({"candidato": c, "sentido": d,
                          "image_id": HS.direction_sets(S, d)["medida"]["image_id"].to_numpy(),
                          "y": ys[d], "margem": M[c][d]})
            for c in LC.CANDIDATES_CROP for d in HS.DIRECTIONS]
    pd.concat(rows).to_csv(LC.MARGINS_C, index=False, float_format="%.6g")
    base_b = json.loads(HS.SUMMARY_B.read_text(encoding="utf-8"))
    l_b = next(r for r in base_b["escolha"] if r["candidato"] == "L")["nota"]
    out = {
        "etapa": "5C.2c", "criado_em": datetime.now().isoformat(timespec="seconds"),
        "criterios_criados_em": crit["criado_em"], "adendo_criado_em": add["criado_em"],
        "avaliacao_inicio": start, "ordem_ok": crit["criado_em"] < add["criado_em"] < start,
        "controle": qc["conjuntos"],
        "sonda_linear": notes, "auc_no_hospital_de_origem_descritivo": inside,
        "auc_so_nas_plausiveis_descritivo": only_ok,
        "L_reproduz_5c2b": abs(res.loc[res["candidato"] == "L", "nota"].item() - l_b) < 1e-9,
        "escolha": json.loads(res.to_json(orient="records", force_ascii=False)),
        "escolhido": chosen,
        "margens_por_imagem": f"{LC.MARGINS_C.name} (data/interim, fora do git)",
    }
    LC.SUMMARY_C.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(res.to_string(index=False))
    log(f"escolhido: {chosen}")
    return out


# ------------------------------------------------------------------ 5C.2d: aumentação


def aug_grid(path, n: int = 6) -> None:
    """Cópias aumentadas (semente 42) de imagens do treino do Kermany, ao lado do recorte Lj."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = HS.loho_sets()["k_treino"]
    stats = pd.read_csv(LC.STATS_FILE)
    idx = stratified_subset(tr["y"].to_numpy(), n, seed=1)
    paths, y = tr["cache_path"].to_numpy()[idx], tr["y"].to_numpy()[idx]
    st = stats[stats["conjunto"] == "k_treino"].set_index("cache_path").loc[paths].reset_index()
    boxes = LC.boxes_for(st, mode="justo")
    base = LC.CropDataset(paths, y, boxes)
    ds = DA.AugCropDataset(paths, y, boxes, seed=DA.SEEDS[0])
    fig, axs = plt.subplots(n, 1 + DA.N_COPIES, figsize=(2.0 * (1 + DA.N_COPIES), 2.0 * n))
    for r in range(n):
        axs[r, 0].imshow(D.denormalize(base[r][0])[0], cmap="gray", vmin=0, vmax=1)
        axs[r, 0].set_title(f"Lj ({'pneumonia' if y[r] else 'normal'})", fontsize=8)
        for k in range(DA.N_COPIES):
            axs[r, k + 1].imshow(ds.raw(k * n + r)[0], cmap="gray", vmin=0, vmax=1)
            axs[r, k + 1].set_title(f"cópia {k + 1}", fontsize=8)
    for ax in axs.ravel():
        ax.axis("off")
    fig.suptitle("5C.2d: cópias que imitam outros aparelhos (treino do Kermany)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def frozen_d() -> dict:
    frozen_c()
    frozen_add()
    if not DA.CRITERIA_FILE.exists():
        raise SystemExit("rode antes --fase aumento_criterios")
    return V.freeze_document(DA.CRITERIA_FILE, DA.criteria_dict())


def aug_evaluate(log) -> dict:
    crit = frozen_d()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = HS.loho_sets()
    stats = pd.read_csv(LC.STATS_FILE)
    start = datetime.now().isoformat(timespec="seconds")
    boxes, base, aug = {}, {}, {}
    for k, df in S.items():
        st = stats[stats["conjunto"] == k].set_index("cache_path").loc[df["cache_path"]]
        boxes[k] = LC.boxes_for(st.reset_index(), mode="justo")
        paths, y = df["cache_path"].to_numpy(), df["y"].to_numpy()
        base[k] = HS.xrv_outputs(paths, dev, dataset=LC.CropDataset(paths, y, boxes[k]))[1]
        log(f"{k}: traços de Lj (GPU {gpu_temp()})")
    for k in ("k_treino", "v_treino"):
        paths, y = S[k]["cache_path"].to_numpy(), S[k]["y"].to_numpy()
        for s in DA.SEEDS:
            ds = DA.AugCropDataset(paths, y, boxes[k], seed=s)
            aug[(k, s)] = HS.xrv_outputs(paths, dev, dataset=ds)[1]
            log(f"{k}, semente {s}: {len(ds)} cópias aumentadas (GPU {gpu_temp()})")
    name = {id(v): k for k, v in S.items()}
    M, ys, inside, notes, per_seed = {c: {} for c in DA.CANDIDATES_AUG}, {}, {}, {}, {}
    for d in HS.DIRECTIONS:
        P = HS.direction_sets(S, d)
        ktr, kst, kme = (name[id(P[r])] for r in ("treino", "parada", "medida"))
        ytr, ypa = P["treino"]["y"].to_numpy(), P["parada"]["y"].to_numpy()
        ys[d] = P["medida"]["y"].to_numpy()
        clf, notes[f"Lj {d}"] = HS.fit_probe(base[ktr], ytr)
        M["Lj"][d] = clf.decision_function(base[kme])
        inside[f"Lj {d}"] = float(roc_auc_score(ypa, clf.decision_function(base[kst])))
        n, cols, own = len(ytr), [], []
        for s in DA.SEEDS:
            X = np.vstack([base[ktr], aug[(ktr, s)]])
            Y = np.r_[ytr, np.tile(ytr, DA.N_COPIES)]
            G = np.r_[np.arange(n), np.tile(np.arange(n), DA.N_COPIES)]
            clf, notes[f"La {d} s{s}"] = HS.fit_probe(X, Y, groups=G)
            cols.append(clf.decision_function(base[kme]))
            own.append(float(roc_auc_score(ypa, clf.decision_function(base[kst]))))
            per_seed[f"La {d} s{s}"] = float(roc_auc_score(ys[d], cols[-1]))
            log(f"La {d} semente {s}: C {notes[f'La {d} s{s}']['C']:.4g}, "
                f"AUC fora {per_seed[f'La {d} s{s}']:.4f}")
        M["La"][d] = np.stack(cols, 1)
        inside[f"La {d}"] = float(np.mean(own))
    res = HS.select(M, ys, order=DA.CANDIDATES_AUG)
    chosen = res.loc[res["escolhido"], "candidato"].item()
    only_ok = {}
    for d in HS.DIRECTIONS:
        meas = HS.direction_sets(S, d)["medida"]
        ok = (stats[stats["conjunto"] == name[id(meas)]].set_index("cache_path")
              .loc[meas["cache_path"], "plausivel"].to_numpy())
        Mla = M["La"][d]
        only_ok[d] = {"Lj": float(roc_auc_score(ys[d][ok], M["Lj"][d][ok])),
                      "La": float(np.mean([roc_auc_score(ys[d][ok], Mla[ok, j])
                                           for j in range(Mla.shape[1])])),
                      "n": int(ok.sum())}
    rows = []
    for d in HS.DIRECTIONS:
        ids = HS.direction_sets(S, d)["medida"]["image_id"].to_numpy()
        rows.append(pd.DataFrame({"candidato": "Lj", "sentido": d, "semente": 0,
                                  "image_id": ids, "y": ys[d], "margem": M["Lj"][d]}))
        for j, s in enumerate(DA.SEEDS):
            rows.append(pd.DataFrame({"candidato": "La", "sentido": d, "semente": s,
                                      "image_id": ids, "y": ys[d], "margem": M["La"][d][:, j]}))
    pd.concat(rows).to_csv(DA.MARGINS_D, index=False, float_format="%.6g")
    base_c = json.loads(LC.SUMMARY_C.read_text(encoding="utf-8"))
    lj_c = next(r for r in base_c["escolha"] if r["candidato"] == "Lj")["nota"]
    out = {
        "etapa": "5C.2d", "criado_em": datetime.now().isoformat(timespec="seconds"),
        "criterios_criados_em": crit["criado_em"], "avaliacao_inicio": start,
        "ordem_ok": crit["criado_em"] < start,
        "sonda_linear": notes, "auc_por_semente": per_seed,
        "auc_no_hospital_de_origem_descritivo": inside,
        "auc_so_nas_plausiveis_descritivo": only_ok,
        "Lj_reproduz_5c2c": abs(res.loc[res["candidato"] == "Lj", "nota"].item() - lj_c) < 1e-9,
        "escolha": json.loads(res.to_json(orient="records", force_ascii=False)),
        "escolhido": chosen,
        "margens_por_imagem": f"{DA.MARGINS_D.name} (data/interim, fora do git)",
    }
    DA.SUMMARY_D.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(res.to_string(index=False))
    log(f"escolhido: {chosen}")
    return out


# ------------------------------------------------------------------ 5C.2e: modelo final


def frozen_e() -> dict:
    frozen_d()
    if not PP.CRITERIA_FILE.exists():
        raise SystemExit("rode antes --fase final_criterios")
    return V.freeze_document(PP.CRITERIA_FILE, PP.CRITERIA)


def _auc_ci(y: np.ndarray, m: np.ndarray, seed: int) -> dict:
    idx = _boot_indices(y, PP.N_BOOT, seed)
    b = auc_rows(y[idx], m[idx])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"auc": float(roc_auc_score(y, m)), "ic95": [float(lo), float(hi)]}


def final_train(log) -> dict:
    crit = frozen_e()
    d5 = json.loads(DA.SUMMARY_D.read_text(encoding="utf-8"))
    if d5["escolhido"] != "Lj":
        raise SystemExit(f"vencedor da 5C.2d não é Lj: {d5['escolhido']}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = HS.loho_sets()
    stats = pd.read_csv(LC.STATS_FILE)
    start = datetime.now().isoformat(timespec="seconds")
    F_, y = {}, {}
    for k, df in S.items():
        st = stats[stats["conjunto"] == k].set_index("cache_path").loc[df["cache_path"]]
        boxes = LC.boxes_for(st.reset_index(), mode="justo")
        paths, y[k] = df["cache_path"].to_numpy(), df["y"].to_numpy()
        F_[k] = HS.xrv_outputs(paths, dev, dataset=LC.CropDataset(paths, y[k], boxes))[1]
        log(f"{k}: traços de Lj (GPU {gpu_temp()})")
    H, TR, VA_ = PP.HOSPITALS, PP.TRAIN_SET, PP.VAL_SET
    # modelos de um hospital só (conferência e comparação)
    single = {h: HS.fit_probe(F_[TR[h]], y[TR[h]]) for h in H}
    lj_d = next(r for r in d5["escolha"] if r["candidato"] == "Lj")
    auc_kv = float(roc_auc_score(y["v_validacao"],
                                 single["kermany"][0].decision_function(F_["v_validacao"])))
    auc_vk = float(roc_auc_score(y["k_validacao"],
                                 single["vindr"][0].decision_function(F_["k_validacao"])))
    repro = abs(auc_kv - lj_d["auc_K→V"]) < 1e-9 and abs(auc_vk - lj_d["auc_V→K"]) < 1e-9
    log(f"conferência: K→V {auc_kv:.6f}, V→K {auc_vk:.6f} (5C.2d: {lj_d['auc_K→V']:.6f}, "
        f"{lj_d['auc_V→K']:.6f}) → {'reproduz' if repro else 'NÃO REPRODUZ'}")
    # modelo final
    X = np.vstack([F_[TR[h]] for h in H])
    Y = np.concatenate([y[TR[h]] for h in H])
    clf, notes = HS.fit_probe(X, Y)
    log(f"final: C {notes['C']:.4g}, AUC interna {notes['auc_cv']:.4f}")
    m = {h: clf.decision_function(F_[VA_[h]]) for h in H}
    yv = {h: y[VA_[h]] for h in H}
    parts = {h: (yv[h], m[h]) for h in H}
    t, per = PP.pooled_threshold(parts)
    auc = {h: _auc_ci(yv[h], m[h], PP.BOOT_SEED + i) for i, h in enumerate(H)}
    auc_single = {h: float(roc_auc_score(yv[h], single[h][0].decision_function(F_[VA_[h]])))
                  for h in H}
    op = {h: {"limiar_final": PP.operating_point(yv[h], m[h], t),
              "margem_0": PP.operating_point(yv[h], m[h], 0.0),
              "limiar_do_proprio_hospital": PP.operating_point(yv[h], m[h], per[h])} for h in H}
    bt = PP.boot_threshold(parts)
    who = {h: float(np.mean(bt["quem_define"] == h)) for h in H}
    sens_at_boot = {h: [float(np.mean(m[h][yv[h] == 1] >= q))
                        for q in np.percentile(bt["limiar"], [2.5, 97.5])] for h in H}
    # escala do atalho de Zech et al. 2018: nota = prevalência do treino do hospital
    prev = {h: float(y[TR[h]].mean()) for h in H}
    yy = np.concatenate([yv[h] for h in H])
    trivial = float(roc_auc_score(yy, np.concatenate([np.full(len(yv[h]), prev[h]) for h in H])))
    pooled_auc = float(roc_auc_score(yy, np.concatenate([m[h] for h in H])))
    neg_margin = {h: float(np.median(m[h][yv[h] == 0])) for h in H}
    # sensibilidade: folds agrupados por paciente (Kermany) / por imagem (VinDr)
    K = A.ab_table()
    key = dict(zip(K["relpath"], K["patient_key"], strict=True))
    G = np.concatenate([[key[i] for i in S["k_treino"]["image_id"]],
                        ["vindr:" + i for i in S["v_treino"]["image_id"]]])
    G = pd.factorize(G)[0]
    clf_g, notes_g = HS.fit_probe(X, Y, groups=G)
    grouped = {"C": notes_g["C"], "auc_interna": notes_g["auc_cv"],
               "auc_validacao": {h: float(roc_auc_score(yv[h], clf_g.decision_function(
                   F_[VA_[h]]))) for h in H},
               "mesmo_C": notes_g["C"] == notes["C"], "pacientes_no_treino": int(G.max() + 1)}
    log(f"folds por paciente: C {notes_g['C']:.4g} (receita: {notes['C']:.4g})")
    brier = {h: float(np.mean((1 / (1 + np.exp(-m[h])) - yv[h]) ** 2)) for h in H}
    # artefatos
    common = {"etapa": "5C.2e", "criterios_criados_em": crit["criado_em"],
              "receita": PP.CRITERIA["receita"], "versao_sklearn": sklearn.__version__}
    doc = PP.save_probe(PP.FINAL, clf, common | {
        "treino": {h: int(len(y[TR[h]])) for h in H}, "C": notes["C"],
        "limiar": t, "limiar_por_hospital": per, "meta_sensibilidade": PP.SENS_TARGET,
        "probabilidade_no_limiar": float(1 / (1 + np.exp(-t))),
        "uso": "modelo final (Kermany + VinDr); adaptação local no teste do VinDr (D5C.5 item 2)"})
    doc_k = PP.save_probe(PP.K_ONLY, single["kermany"][0], common | {
        "treino": {"kermany": int(len(y["k_treino"]))}, "C": single["kermany"][1]["C"],
        "limiar": None, "uso": "sentido K→V: teste principal de hospital novo (D5C.5 item 1); "
                               "limiar fixado na 5C.1c, antes da leitura"})
    same = {}
    for name, c in ((PP.FINAL, clf), (PP.K_ONLY, single["kermany"][0])):
        arr, _ = PP.load_probe(name)
        same[name] = float(max(np.abs(PP.margin(arr, F_[VA_[h]]) - c.decision_function(
            F_[VA_[h]])).max() for h in H))
    rows = [pd.DataFrame({"hospital": h, "image_id": S[VA_[h]]["image_id"].to_numpy(),
                          "y": yv[h], "margem": m[h]}) for h in H]
    pd.concat(rows).to_csv(PP.MARGINS_E, index=False, float_format="%.6g")
    q = lambda a: [float(v) for v in np.percentile(a, [2.5, 50, 97.5])]  # noqa: E731
    out = {
        "etapa": "5C.2e", "criado_em": datetime.now().isoformat(timespec="seconds"),
        "criterios_criados_em": crit["criado_em"], "inicio": start,
        "ordem_ok": crit["criado_em"] < start,
        "conferencia_reproduz_5c2d": repro, "auc_um_hospital_so_fora": {"K→V": auc_kv,
                                                                        "V→K": auc_vk},
        "treino": {h: {"n": int(len(y[TR[h]])), "prevalencia": prev[h]} for h in H},
        "validacao": {h: {"n": int(len(yv[h])), "positivos": int(yv[h].sum())} for h in H},
        "sonda_final": notes,
        "limiar": t, "limiar_por_hospital": per, "probabilidade_no_limiar": float(
            1 / (1 + np.exp(-t))),
        "auc_por_hospital": auc,
        "auc_no_proprio_hospital_modelo_de_um_hospital": auc_single,
        "ponto_de_operacao": op,
        "limiar_bootstrap": {"ic95_e_mediana": q(bt["limiar"]),
                             "fracao_em_que_cada_hospital_define": who,
                             "por_hospital": {h: q(bt["por_hospital"][h]) for h in H},
                             "sensibilidade_nos_extremos_do_ic": sens_at_boot},
        "atalho_do_hospital": {"auc_modelo_trivial_prevalencia_somadas": trivial,
                               "auc_final_somadas_nao_usar": pooled_auc,
                               "margem_mediana_dos_negativos": neg_margin},
        "folds_por_paciente_descritivo": grouped,
        "brier": brier,
        "artefatos": {PP.FINAL: doc["sha256"], PP.K_ONLY: doc_k["sha256"],
                      "diferenca_maxima_releitura": same},
        "margens_por_imagem": f"{PP.MARGINS_E.name} (data/interim, fora do git)",
    }
    PP.SUMMARY_E.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps({k: out[k] for k in ("limiar", "limiar_por_hospital", "auc_por_hospital",
                                        "auc_no_proprio_hospital_modelo_de_um_hospital")},
                   ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", required=True,
                    choices=["fumaca", "criterios", "treinar", "avaliar", "recorte_criterios",
                             "recorte_controle", "recorte_adendo", "recorte_avaliar",
                             "aumento_figura", "aumento_criterios", "aumento_avaliar",
                             "final_criterios", "final_treinar"])
    ap.add_argument("--pausa", type=int, default=600, help="segundos entre treinos (GPU)")
    a = ap.parse_args()

    def log(msg: str) -> None:
        print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)

    if a.fase == "fumaca":
        smoke()
    elif a.fase == "criterios":
        crit = V.freeze_document(HS.CRITERIA_FILE, HS.CRITERIA)
        log(f"critérios congelados em {crit['criado_em']} ({HS.CRITERIA_FILE.name})")
    elif a.fase == "treinar":
        train(a.pausa, log)
    elif a.fase == "avaliar":
        evaluate(log)
    elif a.fase == "recorte_criterios":
        frozen()
        crit = V.freeze_document(LC.CRITERIA_FILE, LC.CRITERIA)
        log(f"regras do recorte congeladas em {crit['criado_em']} ({LC.CRITERIA_FILE.name})")
    elif a.fase == "recorte_controle":
        crop_qc(log)
    elif a.fase == "recorte_adendo":
        frozen_c()
        add = V.freeze_document(LC.ADDENDUM_FILE, LC.ADDENDUM)
        log(f"adendo congelado em {add['criado_em']} ({LC.ADDENDUM_FILE.name})")
        S, stats = HS.loho_sets(), pd.read_csv(LC.STATS_FILE)
        for k, name in (("k_treino", "kermany"), ("v_treino", "vindr")):
            crop_grid(S, stats[stats["conjunto"] == k].drop(columns="conjunto"), k,
                      FIGURES_DIR / f"5c2c_recorte_{name}.png", justo=True)
    elif a.fase == "recorte_avaliar":
        crop_evaluate(log)
    elif a.fase == "aumento_figura":
        aug_grid(FIGURES_DIR / "5c2d_aumentacao_kermany.png")
        log("figura 5c2d_aumentacao_kermany.png")
    elif a.fase == "aumento_criterios":
        frozen_c()
        frozen_add()
        crit = V.freeze_document(DA.CRITERIA_FILE, DA.criteria_dict())
        log(f"aumentação congelada em {crit['criado_em']} ({DA.CRITERIA_FILE.name})")
    elif a.fase == "aumento_avaliar":
        aug_evaluate(log)
    elif a.fase == "final_criterios":
        frozen_d()
        crit = V.freeze_document(PP.CRITERIA_FILE, PP.CRITERIA)
        log(f"leitura da regra da 5C.2e congelada em {crit['criado_em']} "
            f"({PP.CRITERIA_FILE.name})")
    else:
        final_train(log)


if __name__ == "__main__":
    main()
