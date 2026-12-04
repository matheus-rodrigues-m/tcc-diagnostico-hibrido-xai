"""Fase 5C.2: escolha, deixando um hospital de fora, do modelo pediátrico (ver `hospital_shift`).

Fases:
    python scripts/run_5c2.py --fase fumaca   # 5C.2a: confere a TorchXRayVision só no treino

A fase `fumaca` não lê nenhuma validação nem teste: usa 200 imagens do treino do Kermany
(estratificadas) para conferir (1) que a entrada do projeto equivale à da biblioteca, (2) que a
saída "Pneumonia" sem treino separa as classes acima do acaso e (3) que o ajuste fino da
DenseNet cabe na GPU de 4 GB com o lote do projeto (32, precisão mista).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import data as D
from tcc_diag.vision import hospital_shift as HS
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=["fumaca"], required=True)
    a = ap.parse_args()
    if a.fase == "fumaca":
        smoke()


if __name__ == "__main__":
    main()
