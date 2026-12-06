"""Etapa 7.8c.1: validação local de um módulo de raio-X e perfil do hospital (D5C.13).

Uso:
    python scripts/validate_local.py --fase criterios                     # congela a regra
    python scripts/validate_local.py --demo kermany_b                      # hospital de origem
    python scripts/validate_local.py --demo vindr_dev                      # hospital novo
    python scripts/validate_local.py --fase adendo                        # 7.8c.2: congela o adendo
    python scripts/validate_local.py --hospital ID --amostra lista.csv \
        [--nome "Hospital X"] [--sensibilidade 0.90]                       # hospital real

O CSV de um hospital real tem as colunas `arquivo` (PNG, JPEG ou DICOM), `rotulo` (1 =
pneumonia/opacidade, 0 = normal) e, se houver, `paciente`. Cada arquivo passa pelo mesmo caminho
da ferramenta (`vision.prepare`) e pelo módulo instalado em float32, com o detector de domínio.
As demonstrações usam o cache de 256 px, idêntico ao preparo (paridade da 6.1). Só agregados são
gravados: relatório em `reports/metrics/78c_<hospital>_<módulo>.json` e perfil em
`models/hospitais/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import data as D
from tcc_diag.vision import domain as DM
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import local_validation as LV
from tcc_diag.vision import pooled_probe as PP
from tcc_diag.vision import prepare as PR
from tcc_diag.vision import vindr as VD
from tcc_diag.vision import vindr_adapt as VA
from tcc_diag.vision.preprocess import read_png

CHUNK = 256


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load(module: str):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = AR.XrayModule.load(module, dev)
    det = DM.DomainDetector.load(AR.module_dir(module))
    sha = AR.sha256_file(AR.module_dir(module) / AR.MANIFEST)
    return mod, det, sha


def run(mod, det, tensors) -> tuple[np.ndarray, np.ndarray]:
    """(margem média das redes, dentro do domínio) para uma lista de tensores (3, 224, 224)."""
    ms, ins = [], []
    for i in range(0, len(tensors), CHUNK):
        x = torch.stack(tensors[i:i + CHUNK])
        ms.append(mod.seed_margins(x).mean(axis=1))
        s = det.score(det.extract(mod.models, x, mod.device))
        ins.append(~np.asarray(det.outside(s), bool))
    return np.concatenate(ms), np.concatenate(ins)


def from_cache(mod, det, cache_paths) -> tuple[np.ndarray, np.ndarray]:
    ms, ins = [], []
    paths = list(cache_paths)
    for i in range(0, len(paths), 1024):  # lê em blocos para não guardar tudo na memória
        t = [PR.to_tensor(read_png(D.CACHE_DIR / p), mod.contrast) for p in paths[i:i + 1024]]
        m, s = run(mod, det, t)
        ms.append(m)
        ins.append(s)
    return np.concatenate(ms), np.concatenate(ins)


TARGET = LV.SENS_TARGET  # trocado por --sensibilidade (adendo da 7.8c.2)
NAME: str | None = None  # nome para exibir na ferramenta (--nome)


def validate(site: str, module: str, y, m, inside, groups, mod, sha, log, extra=None,
             display: str | None = None) -> dict:
    crit = json.loads(LV.CRITERIA_FILE.read_text(encoding="utf-8"))
    rep = LV.evaluate(y, m, T=mod.T, module_threshold=mod.threshold, groups=groups,
                      inside=inside, target=TARGET)
    out = {"hospital": site, "modulo": module, "criterios_criados_em": crit["criado_em"],
           "criado_em": now(), "modulo_manifesto_sha256": sha, **rep, **(extra or {})}
    if rep.get("ok"):
        prof = LV.profile(site, module, sha, rep, LV.sample_sha256(y, m, groups),
                          display=NAME or display)
        out["perfil"] = LV.save_profile(prof).relative_to(LV.SITES_DIR.parent.parent).as_posix()
    path = METRICS_DIR / f"78c_{site}_{module}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    nan = float("nan")
    cv = rep.get("limiar_local", {}).get("validacao_cruzada", {})
    log(f"{site}: n {rep['n']} ({rep['positivos']} positivos); AUC "
        f"{rep.get('auc', {}).get('auc', nan):.3f}; limiar local "
        f"{rep.get('limiar_local', {}).get('limiar', nan):.3f}; validação cruzada sens "
        f"{cv.get('sensibilidade', nan):.3f} esp {cv.get('especificidade', nan):.3f}"
        f" → {rep['veredito']} ({path.name})")
    return out


def demo_kermany_b(log) -> dict:
    mod, det, sha = load("pediatrico")
    K = A.ab_table()
    B = K[K["ab_part"] == "B"].reset_index(drop=True)
    m, ins = from_cache(mod, det, B["cache_path"])
    stored = pd.read_csv(A.B_PREDS)
    assert (stored["relpath"] == B["relpath"]).all()
    ref = stored[[f"coorte_54c_s{s}" for s in (42, 43, 44)]].mean(axis=1).to_numpy()
    log(f"metade B: margem float32 × gravada na 5.9b, maior diferença {np.abs(m - ref).max():.3f}")
    return validate("demo_kermany_b", "pediatrico", B["y"].astype(int).to_numpy(), m, ins,
                    B["patient_key"].to_numpy(), mod, sha, log,
                    display="Hospital de demonstração Kermany (Guangzhou, China)")


def demo_vindr_dev(log) -> dict:
    mod, det, sha = load("pediatrico")
    P = VA.vindr_parts()
    dev = pd.concat([P["train"], P["val"]], ignore_index=True)
    m, ins = from_cache(mod, det, dev["cache_path"])
    y = dev["y"].to_numpy()
    # descritivo: o limiar local do vindr_dev viaja para o teste do VinDr (gasto, T45)?
    T = VD.table()
    pop = VD.in_population(T)
    mt, _ = from_cache(mod, det, T.loc[pop, "cache_percentil"])
    yt = T.loc[pop, "y"].astype(int).to_numpy()
    t_local = PP.sens_threshold(y, m, TARGET)
    extra = {"transporte_no_vindr_descritivo": {
        "nota": "teste do VinDr já gasto (T45): só mostra se o limiar local viaja dentro do "
                "mesmo hospital; não decide nada",
        "n": int(len(yt)), "limiar_local_do_vindr_dev": float(t_local),
        "no_teste": PP.operating_point(yt, mt, t_local),
        "no_teste_com_o_limiar_do_modulo": PP.operating_point(yt, mt, mod.threshold)}}
    return validate("demo_vindr_dev", "pediatrico", y, m, ins, None, mod, sha, log, extra,
                    display="Hospital de demonstração VinDr (Hanói, Vietnã)")


def real_site(site: str, csv: Path, module: str, log) -> dict:
    mod, det, sha = load(module)
    S = pd.read_csv(csv)
    missing = {"arquivo", "rotulo"} - set(S.columns)
    if missing:
        raise SystemExit(f"colunas ausentes em {csv.name}: {sorted(missing)}")
    tensors = [PR.prepare(Path(f), mod.contrast)[0] for f in S["arquivo"]]
    m, ins = run(mod, det, tensors)
    groups = S["paciente"].astype(str).to_numpy() if "paciente" in S else None
    return validate(site, module, S["rotulo"].astype(int).to_numpy(), m, ins, groups, mod, sha,
                    log)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fase", choices=["criterios", "adendo"])
    ap.add_argument("--demo", choices=["kermany_b", "vindr_dev"])
    ap.add_argument("--hospital")
    ap.add_argument("--amostra", type=Path)
    ap.add_argument("--modulo", choices=AR.MODULES, default="pediatrico")
    ap.add_argument("--sensibilidade", type=float, default=LV.SENS_TARGET,
                    help="sensibilidade-alvo do hospital (0,80 a 0,99; padrão 0,90)")
    ap.add_argument("--nome", help="nome do hospital como aparece na ferramenta")
    a = ap.parse_args()
    global TARGET, NAME
    TARGET, NAME = LV.check_target(a.sensibilidade), a.nome

    def log(msg: str) -> None:
        print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)

    if a.fase == "criterios":
        crit = V.freeze_document(LV.CRITERIA_FILE, LV.CRITERIA)
        log(f"regra da validação local congelada em {crit['criado_em']}")
        return 0
    if a.fase == "adendo":
        add = V.freeze_document(LV.ADDENDUM_FILE, LV.ADDENDUM)
        log(f"adendo da 7.8c.2 congelado em {add['criado_em']}")
        return 0
    if not LV.CRITERIA_FILE.exists() or not LV.ADDENDUM_FILE.exists():
        raise SystemExit("congele antes a regra e o adendo: --fase criterios e --fase adendo")
    V.freeze_document(LV.CRITERIA_FILE, LV.CRITERIA)  # recusa se o código mudou
    V.freeze_document(LV.ADDENDUM_FILE, LV.ADDENDUM)
    if a.demo == "kermany_b":
        demo_kermany_b(log)
    elif a.demo == "vindr_dev":
        demo_vindr_dev(log)
    elif a.hospital and a.amostra:
        real_site(a.hospital, a.amostra, a.modulo, log)
    else:
        ap.error("use --fase criterios, --demo ou --hospital com --amostra")
    return 0


if __name__ == "__main__":
    sys.exit(main())
