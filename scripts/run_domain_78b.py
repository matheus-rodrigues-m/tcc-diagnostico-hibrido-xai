"""Etapa 7.8b: detector de imagem fora do domínio do treino (domínio de aplicabilidade).

Fases (a ordem é conferida pelo pré-registro):
    python scripts/run_domain_78b.py --fase criterios   # grava 78b_criterios_dominio.json
    python scripts/run_domain_78b.py --fase executar    # ajusta, mede e grava os detectores

`executar` recusa rodar se os critérios mudaram depois de gravados. Ajuste e limiar usam só o
treino e a validação de cada módulo; os conjuntos externos são lidos depois, uma vez, para os
critérios P1–P3 e A1–A2 (`tcc_diag.vision.domain.CRITERIA`). Os escores por imagem do VinDr ficam
em `data/interim/` (fora do git, termo de uso); o resumo versionado só tem números agregados.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint

from tcc_diag.paths import INTERIM_DIR, PROJECT_ROOT
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import adult as AD
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import data as D
from tcc_diag.vision import domain as DM
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import prepare as PR
from tcc_diag.vision import vindr as VD
from tcc_diag.vision import vindr_adapt as VA
from tcc_diag.vision.preprocess import read_png

CHUNK = 256
SCORES_OUT = INTERIM_DIR / "78b_escores_dominio.csv"  # fora do git (data/**)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def extract(mod: AR.XrayModule, paths, log=print) -> tuple[list[np.ndarray], np.ndarray]:
    """Características (por rede) e margens (n × redes) das imagens do cache, em blocos."""
    paths = list(paths)
    feats = [[] for _ in mod.models]
    margins = []
    for i in range(0, len(paths), CHUNK):
        x = torch.stack([PR.to_tensor(read_png(D.CACHE_DIR / p), mod.contrast)
                         for p in paths[i:i + CHUNK]])
        fs = DM.features(mod.models, x, mod.device)
        cols = []
        with torch.inference_mode():
            for k, (m, f) in enumerate(zip(mod.models, fs, strict=True)):
                feats[k].append(f)
                lg = m.classifier(torch.from_numpy(f).to(mod.device)).float().cpu().numpy()
                cols.append(lg[:, 1] - lg[:, 0])
        margins.append(np.stack(cols, axis=1))
        if (i // CHUNK) % 8 == 0:
            log(f"    {min(i + CHUNK, len(paths))}/{len(paths)}")
    return [np.concatenate(f) for f in feats], np.concatenate(margins).astype(np.float64)


def rate(flags: np.ndarray) -> dict:
    flags = np.asarray(flags, bool)
    n, k = len(flags), int(flags.sum())
    lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
    return {"n": n, "marcadas": k, "fracao": k / n if n else float("nan"),
            "ic95": [float(lo), float(hi)]}


def by_label(flags, y, names=("normal", "positiva")) -> dict:
    y = np.asarray(y)
    out = {"todas": rate(flags)}
    for c, name in enumerate(names):
        out[name] = rate(np.asarray(flags)[y == c])
    return out


def describe(det: DM.DomainDetector, scores, y, margins, threshold_margin, names) -> dict:
    out = by_label(det.outside(scores), y, names)
    out["escore_mediana"] = float(np.median(scores))
    neg = margins.mean(axis=1) < threshold_margin
    pos = np.asarray(y) == 1
    out["falsos_negativos_do_modulo"] = int((pos & neg).sum())
    out["falsos_negativos_marcados"] = rate(det.outside(scores)[pos & neg])
    out["falsos_negativos_restantes_sobre_positivas"] = (
        float((pos & neg & ~det.outside(scores)).sum() / max(pos.sum(), 1)))
    return out


def run_module(name: str, sets: dict, dev: torch.device, log) -> tuple[dict, pd.DataFrame]:
    """`sets`: nome → DataFrame com cache_path e y; 'treino' e 'validacao' obrigatórios."""
    mod = AR.XrayModule.load(name, dev)
    names = ("normal", "pneumonia" if name == "pediatrico" else "opacidade")
    F, M = {}, {}
    for k, df in sets.items():
        log(f"  {name}: {k} ({len(df)})")
        F[k], M[k] = extract(mod, df["cache_path"], log)
    det = DM.DomainDetector.fit(F["treino"], sets["treino"]["y"].to_numpy(), F["validacao"])
    S = {k: det.score(F[k]) for k in sets}
    res = {"limiar": det.threshold, "quantil": DM.VAL_QUANTILE,
           "n_treino": len(sets["treino"]), "n_validacao": len(sets["validacao"]),
           "escalas": det.scales.tolist(), "conjuntos": {}}
    rows = []
    for k, df in sets.items():
        if k == "treino":
            continue
        res["conjuntos"][k] = describe(det, S[k], df["y"].to_numpy(), M[k], mod.threshold, names)
        if k.startswith("vindr"):
            rows.append(pd.DataFrame({"modulo": name, "conjunto": k,
                                      "image_id": df["image_id"].to_numpy(), "y": df["y"],
                                      "escore": S[k], "margem": M[k].mean(axis=1)}))
    return {"det": det, "res": res, "S": S, "M": M, "mod": mod}, (
        pd.concat(rows) if rows else pd.DataFrame())


def verdicts(ped: dict, adu: dict) -> dict:
    L = DM.LIMITS
    c = ped["res"]["conjuntos"]
    auc = float(roc_auc_score(np.r_[np.zeros(len(ped["S"]["kermany_B"])),
                                    np.ones(len(ped["S"]["vindr_dev"]))],
                              np.r_[ped["S"]["kermany_B"], ped["S"]["vindr_dev"]]))
    p1 = c["kermany_B"]["todas"]["fracao"]
    p2 = c["vindr_dev"]["todas"]["fracao"]
    p3 = c["vindr_dev"]["falsos_negativos_marcados"]["fracao"]
    a = adu["res"]["conjuntos"]
    a1 = a["rsna_teste_novo"]["todas"]["fracao"]
    a2 = a["kermany_B"]["todas"]["fracao"]
    crit = {
        "P1": {"valor": p1, "limite": f"<= {L['P1_dentro_max']}", "ok": p1 <= L["P1_dentro_max"]},
        "P2": {"valor": p2, "auc": auc, "limite": f">= {L['P2_fora_min']} e AUC >= "
               f"{L['P2_auc_min']}", "ok": p2 >= L["P2_fora_min"] and auc >= L["P2_auc_min"]},
        "P3": {"valor": p3, "limite": f">= {L['P3_fn_min']}", "ok": p3 >= L["P3_fn_min"]},
        "A1": {"valor": a1, "limite": f"<= {L['A1_dentro_max']}", "ok": a1 <= L["A1_dentro_max"]},
        "A2": {"valor": a2, "limite": f">= {L['A2_criancas_min']}",
               "ok": a2 >= L["A2_criancas_min"]},
    }
    return {"criterios": crit,
            "pediatrico": "aprovado" if all(crit[k]["ok"] for k in ("P1", "P2", "P3"))
            else "reprovado",
            "adulto": "aprovado" if all(crit[k]["ok"] for k in ("A1", "A2")) else "reprovado"}


def write_artifact(name: str, det: DM.DomainDetector, res: dict, verdict: str,
                   crit_doc: dict) -> None:
    d = AR.module_dir(name)
    sha = det.save(d)
    meta = {
        "modulo": name, "etapa": "7.8b", "criado_em": now(),
        "metodo": DM.CRITERIA["metodo"], "regra_limiar": DM.CRITERIA["limiar"],
        "limiar": det.threshold, "quantil_validacao": DM.VAL_QUANTILE,
        "n_treino": res["n_treino"], "n_validacao": res["n_validacao"],
        "arquivo": {"nome": DM.NPZ, "sha256": sha, "bytes": (d / DM.NPZ).stat().st_size},
        "criterios": {"arquivo": "reports/metrics/78b_criterios_dominio.json",
                      "criado_em": crit_doc["criado_em"]},
        "veredito": verdict,
        "uso": "decide" if verdict == "aprovado" else "descritivo",
        "resultados": {k: {"n": v["todas"]["n"], "fracao_marcada": v["todas"]["fracao"]}
                       for k, v in res["conjuntos"].items()},
    }
    (d / DM.JSON).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def build_sets() -> dict[str, pd.DataFrame]:
    """Conjuntos usados pelas duas rodadas (cache_path, y, image_id)."""
    K = A.ab_table()
    kt = K[K[A.SPLIT_COL] == "train"]
    kv = K[K[A.SPLIT_COL] == "val"]
    kb = K[K[A.SPLIT_COL] == "test"]
    kset = lambda df: pd.DataFrame({"cache_path": df["cache_path"].to_numpy(),  # noqa: E731
                                    "y": df["y"].astype(int).to_numpy(),
                                    "image_id": df["relpath"].to_numpy()})
    vp = VA.vindr_parts()
    vdev = pd.concat([vp["train"], vp["val"]], ignore_index=True)
    T = VD.table()
    T = T[VD.in_population(T)]
    vtest = pd.DataFrame({"cache_path": T["cache_percentil"].to_numpy(),
                          "y": T["y"].astype(int).to_numpy(),
                          "image_id": T["image_id"].to_numpy()})
    P = AD.parts()
    aset = lambda df: pd.DataFrame({"cache_path": df["cache_path"].to_numpy(),  # noqa: E731
                                    "y": df["y"].fillna(-1).astype(int).to_numpy(),
                                    "image_id": df["patientId"].to_numpy()})
    rsna_test = P["test"].assign(y=P["test"]["primary_label"])
    return {"k_treino": kset(kt), "k_validacao": kset(kv), "kermany_B": kset(kb),
            "vindr_dev": vdev[["cache_path", "y", "image_id"]], "vindr_teste": vtest,
            "a_treino": aset(P["train"]), "a_validacao": aset(P["val"]),
            "rsna_teste_novo": aset(rsna_test)}


def execute(log) -> int:
    crit = V.freeze_document(DM.CRITERIA_FILE, DM.CRITERIA)  # recusa se o código mudou
    t0 = now()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"critérios de {crit['criado_em']}; dispositivo {dev}")
    B = build_sets()
    ped, ped_rows = run_module("pediatrico", {
        "treino": B["k_treino"], "validacao": B["k_validacao"], "kermany_B": B["kermany_B"],
        "vindr_dev": B["vindr_dev"], "vindr_teste": B["vindr_teste"]}, dev, log)
    adu, adu_rows = run_module("adulto", {
        "treino": B["a_treino"], "validacao": B["a_validacao"],
        "rsna_teste_novo": B["rsna_teste_novo"], "kermany_B": B["kermany_B"],
        "vindr_dev": B["vindr_dev"]}, dev, log)

    v = verdicts(ped, adu)
    for name, mres in (("pediatrico", ped), ("adulto", adu)):
        write_artifact(name, mres["det"], mres["res"], v[name], crit)
        DM.attach_to_module(name)  # manifesto, model card e índice dos modelos
    pd.concat([ped_rows, adu_rows]).to_csv(SCORES_OUT, index=False, float_format="%.6g")
    summary = {"criterios_criado_em": crit["criado_em"], "inicio": t0, "fim": now(),
               "dispositivo": str(dev), **v,
               "pediatrico": ped["res"], "adulto": adu["res"],
               "escores_por_imagem": str(SCORES_OUT.relative_to(PROJECT_ROOT).as_posix())
               + " (fora do git)"}
    DM.SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    for k, c in v["criterios"].items():
        log(f"{k}: {c['valor']:.3f} ({c['limite']}) -> {'ok' if c['ok'] else 'FALHOU'}"
            + (f"; AUC {c['auc']:.3f}" if "auc" in c else ""))
    log(f"pediátrico: {v['pediatrico']}; adulto: {v['adulto']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fase", choices=("criterios", "executar"), required=True)
    a = ap.parse_args()

    def log(msg: str) -> None:
        print(f"[{now()}] {msg}", flush=True)

    if a.fase == "criterios":
        doc = V.freeze_document(DM.CRITERIA_FILE, DM.CRITERIA)
        log(f"critérios gravados em {DM.CRITERIA_FILE.name} ({doc['criado_em']})")
        return 0
    return execute(log)


if __name__ == "__main__":
    sys.exit(main())
