"""Latência da ferramenta (etapa 7.3), medida na camada de serviço e na tela.

Uso:
    python scripts/measure_latency.py

Mede, em cada dispositivo disponível (CPU e, se houver, GPU):
- carga dos serviços (o que a interface faz uma vez, com `st.cache_resource`);
- raio-X por imagem, do arquivo original até o resultado com Grad-CAM e avisos: os 48 JPEGs das
  predições de referência do pediátrico e as 48 DICOMs do adulto (3 de aquecimento descartadas);
- cardíaco por paciente: os 303 do Cleveland;
- na tela (`AppTest`, servidor sem navegador): do clique ao resultado, uma imagem e um paciente.
Metas do plano (Fase 7): < 2 s por imagem com Grad-CAM na GPU e < 5 s na CPU.
Saída: reports/metrics/73_latencia.json.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from tcc_diag.inference.heart_service import HeartRiskService
from tcc_diag.inference.xray_service import XRayService
from tcc_diag.paths import KERMANY_RAW_DIR, METRICS_DIR, PROJECT_ROOT, RSNA_RAW_DIR
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import rsna_nih as N

OUT = METRICS_DIR / "73_latencia.json"
WARMUP = 3
TARGET_S = {"cpu": 5.0, "cuda": 2.0}


def stats(t: list[float]) -> dict:
    a = np.asarray(t)
    return {"n": len(a), "mediana_s": float(np.median(a)), "p95_s": float(np.quantile(a, 0.95)),
            "max_s": float(a.max())}


def xray_files() -> dict[str, list]:
    ped = pd.read_csv(AR.module_dir("pediatrico") / AR.GOLDEN)
    adu = pd.read_csv(AR.module_dir("adulto") / AR.GOLDEN)
    adult = []
    for pid in adu["key"]:
        for p in (RSNA_RAW_DIR / "stage_2_train_images" / f"{pid}.dcm",
                  N.NEW_DICOM_DIR / f"{pid}.dcm"):
            if p.is_file():
                adult.append(p)
                break
    return {"pediatrico (JPEG)": [(KERMANY_RAW_DIR / k, 3) for k in ped["key"]],
            "adulto (DICOM)": [(p, 45) for p in adult]}


def heart_rows() -> list[dict]:
    from tcc_diag.tabular.data import load_cleveland_raw
    from tcc_diag.tabular.preprocessing import make_xy

    X, _ = make_xy(load_cleveland_raw())
    ints = {"age", "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}
    return [{k: (None if pd.isna(v) else (int(v) if k in ints else float(v)))
             for k, v in r.items()} for _, r in X.iterrows()]


def timed(f, *a) -> float:
    t0 = time.perf_counter()
    f(*a)
    return time.perf_counter() - t0


def measure_device(dev: str) -> dict:
    out = {}
    t0 = time.perf_counter()
    svc = XRayService.load(dev)
    out["carga_raio_x_s"] = time.perf_counter() - t0
    for name, files in xray_files().items():
        for src, age in files[:WARMUP]:
            svc.predict(src, age)
        if dev == "cuda":
            torch.cuda.synchronize()
        out[name] = stats([timed(svc.predict, src, age) for src, age in files])
        out[name]["meta_s"] = TARGET_S[dev]
        out[name]["atende"] = out[name]["p95_s"] < TARGET_S[dev]
    del svc
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out


def measure_screen() -> dict:
    from streamlit.testing.v1 import AppTest

    app = str(PROJECT_ROOT / "app" / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=300).run()
    at.switch_page("pages/raio_x.py").run()
    src, age = xray_files()["pediatrico (JPEG)"][0]
    at.file_uploader[0].set_value((src.name, src.read_bytes(), "image/jpeg"))
    at.number_input[0].set_value(age)
    t_first = timed(lambda: at.button[0].click().run())  # inclui a carga dos modelos
    t_next = timed(lambda: at.button[0].click().run())
    return {"raio_x_primeira_s (inclui carga)": t_first, "raio_x_seguinte_s": t_next}


def main() -> int:
    res = {"criado_em": datetime.now().isoformat(timespec="seconds"),
           "maquina": {"cpu": platform.processor(), "python": platform.python_version(),
                       "torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
                       else None},
           "dispositivos": {}}
    for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        res["dispositivos"][dev] = measure_device(dev)
        print(dev, json.dumps(res["dispositivos"][dev], ensure_ascii=False, indent=1))
    t0 = time.perf_counter()
    hs = HeartRiskService.load()
    rows = heart_rows()
    res["cardiaco"] = {"carga_s": time.perf_counter() - t0,
                       **stats([timed(hs.predict, r) for r in rows])}
    res["tela"] = measure_screen()
    print(json.dumps({k: res[k] for k in ("cardiaco", "tela")}, ensure_ascii=False, indent=1))
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
