"""Fase 5C.2: escolha, deixando um hospital de fora, do modelo pediátrico (ver `hospital_shift`).

Fases:
    python scripts/run_5c2.py --fase fumaca     # 5C.2a: confere a TorchXRayVision só no treino
    python scripts/run_5c2.py --fase criterios  # 5C.2b: congela os critérios (D5C.4)
    python scripts/run_5c2.py --fase treinar    # 5C.2b: 6 ajustes finos de F, pausa entre eles
    python scripts/run_5c2.py --fase avaliar    # 5C.2b: Z, L, R e F nas validações; escolha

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
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import hospital_shift as HS
from tcc_diag.vision.ablation import is_done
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=["fumaca", "criterios", "treinar", "avaliar"],
                    required=True)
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
    else:
        evaluate(log)


if __name__ == "__main__":
    main()
