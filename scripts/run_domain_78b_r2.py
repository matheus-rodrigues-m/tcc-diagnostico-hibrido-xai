"""Etapa 7.8b, segunda rodada (D7.31): detector de domínio nos blocos intermediários.

A primeira rodada (penúltima camada) foi reprovada; a análise exploratória apontou os blocos
features[3] e features[4]. Como a escolha olhou o treino e a validação do VinDr, a confirmação usa
o teste do VinDr e o teste_novo do RSNA, que não entraram na escolha (`DM.CRITERIA_R2`).

Fases (a ordem é conferida pelo pré-registro):
    python scripts/run_domain_78b_r2.py --fase criterios   # grava 78b_criterios_dominio_r2.json
    python scripts/run_domain_78b_r2.py --fase executar    # ajusta, mede e aplica o veredito

O detector só é instalado em `models/xray/<módulo>/` no módulo aprovado; no reprovado, o da
primeira rodada continua (só descritivo). Escores por imagem do VinDr em `data/interim/` (fora do
git, termo de uso); o resumo versionado só tem números agregados.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_domain_78b as R1  # noqa: E402

from tcc_diag.paths import INTERIM_DIR, PROJECT_ROOT  # noqa: E402
from tcc_diag.vision import artifact as AR  # noqa: E402
from tcc_diag.vision import data as D  # noqa: E402
from tcc_diag.vision import domain as DM  # noqa: E402
from tcc_diag.vision import evaluation as V  # noqa: E402
from tcc_diag.vision import prepare as PR  # noqa: E402
from tcc_diag.vision.preprocess import read_png  # noqa: E402

CHUNK = 256
BATCH = 64
SCORES_OUT = INTERIM_DIR / "78b_r2_escores_dominio.csv"  # fora do git (data/**)


def extract(mod: AR.XrayModule, paths, log) -> tuple[list[np.ndarray], np.ndarray]:
    """Características por termo (rede, bloco) e margens (n × redes), numa só passagem."""
    paths = list(paths)
    nb = len(DM.BLOCKS_R2)
    feats = [[] for _ in range(len(mod.models) * nb)]
    margins = []
    for i in range(0, len(paths), CHUNK):
        x = torch.stack([PR.to_tensor(read_png(D.CACHE_DIR / p), mod.contrast)
                         for p in paths[i:i + CHUNK]])
        cols = []
        for r, m in enumerate(mod.models):
            fs, lg = [[] for _ in range(nb)], []
            for j in range(0, len(x), BATCH):
                blocks, logits = DM.pooled_blocks(m, x[j:j + BATCH].to(mod.device),
                                                  DM.BLOCKS_R2, with_logits=True)
                for b in range(nb):
                    fs[b].append(blocks[b].float().cpu().numpy())
                lg.append(logits.float().cpu().numpy())
            for b in range(nb):
                feats[r * nb + b].append(np.concatenate(fs[b]).astype(np.float32))
            lg = np.concatenate(lg)
            cols.append(lg[:, 1] - lg[:, 0])
        margins.append(np.stack(cols, axis=1))
        if (i // CHUNK) % 8 == 0:
            log(f"    {min(i + CHUNK, len(paths))}/{len(paths)}")
    return [np.concatenate(f) for f in feats], np.concatenate(margins).astype(np.float64)


def auc(inside: np.ndarray, outside: np.ndarray) -> float:
    return float(roc_auc_score(np.r_[np.zeros(len(inside)), np.ones(len(outside))],
                               np.r_[inside, outside]))


def run_module(name: str, sets: dict, dev: torch.device, log) -> tuple[dict, pd.DataFrame]:
    mod = AR.XrayModule.load(name, dev)
    names = ("normal", "pneumonia" if name == "pediatrico" else "opacidade")
    F, M = {}, {}
    for k, df in sets.items():
        log(f"  {name}: {k} ({len(df)})")
        F[k], M[k] = extract(mod, df["cache_path"], log)
    det = DM.DomainDetector.fit(F["treino"], None, F["validacao"], blocks=DM.BLOCKS_R2)
    S = {k: det.score(F[k]) for k in sets}
    res = {"limiar": det.threshold, "quantil": DM.VAL_QUANTILE, "blocos": list(DM.BLOCKS_R2),
           "n_treino": len(sets["treino"]), "n_validacao": len(sets["validacao"]),
           "escalas": det.scales.tolist(), "conjuntos": {}}
    rows = []
    for k, df in sets.items():
        if k == "treino":
            continue
        res["conjuntos"][k] = R1.describe(det, S[k], df["y"].to_numpy(), M[k], mod.threshold,
                                          names)
        if k.startswith("vindr"):
            rows.append(pd.DataFrame({"modulo": name, "conjunto": k,
                                      "image_id": df["image_id"].to_numpy(), "y": df["y"],
                                      "escore": S[k], "margem": M[k].mean(axis=1)}))
    inside = "kermany_B" if name == "pediatrico" else "rsna_teste_novo"
    res["auc_contra_" + inside] = {k: auc(S[inside], S[k]) for k in sets
                                   if k not in ("treino", "validacao", inside)}
    return {"det": det, "res": res, "S": S}, (pd.concat(rows) if rows else pd.DataFrame())


def verdicts(ped: dict, adu: dict) -> dict:
    L = DM.LIMITS_R2
    c = ped["res"]["conjuntos"]
    a = adu["res"]["conjuntos"]
    p1 = c["kermany_B"]["todas"]["fracao"]
    p2 = c["vindr_teste"]["todas"]["fracao"]
    p2_auc = ped["res"]["auc_contra_kermany_B"]["vindr_teste"]
    p3 = c["vindr_teste"]["falsos_negativos_marcados"]["fracao"]
    p4 = c["rsna_teste_novo"]["todas"]["fracao"]
    a1 = a["rsna_teste_novo"]["todas"]["fracao"]
    a2 = a["kermany_B"]["todas"]["fracao"]
    crit = {
        "P1": {"valor": p1, "limite": f"<= {L['P1_dentro_max']}", "ok": p1 <= L["P1_dentro_max"]},
        "P2": {"valor": p2, "auc": p2_auc, "limite": f">= {L['P2_fora_min']} e AUC >= "
               f"{L['P2_auc_min']}", "ok": p2 >= L["P2_fora_min"] and p2_auc >= L["P2_auc_min"]},
        "P3": {"valor": p3, "limite": f">= {L['P3_fn_min']}", "ok": p3 >= L["P3_fn_min"]},
        "P4": {"valor": p4, "limite": f">= {L['P4_adultos_min']}",
               "ok": p4 >= L["P4_adultos_min"]},
        "A1": {"valor": a1, "limite": f"<= {L['A1_dentro_max']}", "ok": a1 <= L["A1_dentro_max"]},
        "A2": {"valor": a2, "limite": f">= {L['A2_criancas_min']}",
               "ok": a2 >= L["A2_criancas_min"]},
    }
    return {"criterios": crit,
            "pediatrico": "aprovado" if all(crit[k]["ok"] for k in ("P1", "P2", "P3", "P4"))
            else "reprovado",
            "adulto": "aprovado" if all(crit[k]["ok"] for k in ("A1", "A2")) else "reprovado"}


def install(name: str, det: DM.DomainDetector, res: dict, crit_doc: dict) -> None:
    """Só para o módulo aprovado: substitui o detector da primeira rodada."""
    d = AR.module_dir(name)
    sha = det.save(d)
    meta = {
        "modulo": name, "etapa": "7.8b", "rodada": 2, "blocos": list(det.blocks),
        "criado_em": R1.now(), "metodo": DM.CRITERIA_R2["metodo"],
        "regra_limiar": DM.CRITERIA_R2["limiar"], "limiar": det.threshold,
        "quantil_validacao": DM.VAL_QUANTILE,
        "n_treino": res["n_treino"], "n_validacao": res["n_validacao"],
        "arquivo": {"nome": DM.NPZ, "sha256": sha, "bytes": (d / DM.NPZ).stat().st_size},
        "criterios": {"arquivo": "reports/metrics/78b_criterios_dominio_r2.json",
                      "criado_em": crit_doc["criado_em"]},
        "veredito": "aprovado", "uso": "decide",
        "resultados": {k: {"n": v["todas"]["n"], "fracao_marcada": v["todas"]["fracao"]}
                       for k, v in res["conjuntos"].items()},
    }
    (d / DM.JSON).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    DM.attach_to_module(name)


def execute(log) -> int:
    crit = V.freeze_document(DM.CRITERIA_FILE_R2, DM.CRITERIA_R2)  # recusa se o código mudou
    t0 = R1.now()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"critérios de {crit['criado_em']}; dispositivo {dev}")
    B = R1.build_sets()
    ped, ped_rows = run_module("pediatrico", {
        "treino": B["k_treino"], "validacao": B["k_validacao"], "kermany_B": B["kermany_B"],
        "vindr_teste": B["vindr_teste"], "rsna_teste_novo": B["rsna_teste_novo"],
        "vindr_dev": B["vindr_dev"]}, dev, log)
    adu, adu_rows = run_module("adulto", {
        "treino": B["a_treino"], "validacao": B["a_validacao"],
        "rsna_teste_novo": B["rsna_teste_novo"], "kermany_B": B["kermany_B"],
        "vindr_dev": B["vindr_dev"], "vindr_teste": B["vindr_teste"]}, dev, log)

    v = verdicts(ped, adu)
    installed = []
    for name, mres in (("pediatrico", ped), ("adulto", adu)):
        if v[name] == "aprovado":
            install(name, mres["det"], mres["res"], crit)
            installed.append(name)
    pd.concat([ped_rows, adu_rows]).to_csv(SCORES_OUT, index=False, float_format="%.6g")
    summary = {"criterios_criado_em": crit["criado_em"], "inicio": t0, "fim": R1.now(),
               "dispositivo": str(dev), **v, "instalado_em": installed,
               "pediatrico": ped["res"], "adulto": adu["res"],
               "escores_por_imagem": str(SCORES_OUT.relative_to(PROJECT_ROOT).as_posix())
               + " (fora do git)"}
    DM.SUMMARY_R2.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    for k, c in v["criterios"].items():
        log(f"{k}: {c['valor']:.3f} ({c['limite']}) -> {'ok' if c['ok'] else 'FALHOU'}"
            + (f"; AUC {c['auc']:.3f}" if "auc" in c else ""))
    log(f"pediátrico: {v['pediatrico']}; adulto: {v['adulto']}; instalado em: {installed}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fase", choices=("criterios", "executar"), required=True)
    a = ap.parse_args()

    def log(msg: str) -> None:
        print(f"[{R1.now()}] {msg}", flush=True)

    if a.fase == "criterios":
        doc = V.freeze_document(DM.CRITERIA_FILE_R2, DM.CRITERIA_R2)
        log(f"critérios gravados em {DM.CRITERIA_FILE_R2.name} ({doc['criado_em']})")
        return 0
    return execute(log)


if __name__ == "__main__":
    sys.exit(main())
