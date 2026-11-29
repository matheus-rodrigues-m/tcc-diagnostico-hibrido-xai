"""Experimento principal da etapa 5.3: 3 arquiteturas × 3 sementes com o protocolo da 5.2.

**Protocolo:** o vencedor da ablação (`reports/metrics/09b_ablacao_resumo.json`, chave
`vencedor`): rede inteira em dois estágios, sem realce de contraste (D5.9). Todo o resto é a
configuração-base da 5.1.

**Grade:** ResNet-50 (He 2016), DenseNet-121 (Huang 2017) e EfficientNet-B0 (Tan & Le 2019),
as três arquiteturas da proposta, com sementes 42, 43 e 44. As execuções da EfficientNet-B0
com sementes 42 e 43 são **copiadas** da ablação (D5.13): a configuração é conferida campo a
campo, e o treino com a mesma semente é idêntico bit a bit (5.1).

**Escolha da arquitetura de referência (antes do teste):** a mesma regra de 1 EP da 5.2
(`ablation.one_se_rule`), com a simplicidade dada pelo número de parâmetros: EfficientNet-B0
(4,0 M) < DenseNet-121 (7,0 M) < ResNet-50 (23,5 M). A etapa 5.4 avalia as três no teste uma
única vez; a arquitetura de referência (a da interface) fica definida aqui, sem olhar o teste.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import ablation as A
from tcc_diag.vision.train import RUNS_DIR, TrainConfig, run_kermany

ARCHS: tuple[str, ...] = ("efficientnet_b0", "densenet121", "resnet50")  # do mais simples
ARCH_LABEL = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121",
              "efficientnet_b0": "EfficientNet-B0"}
SEEDS: tuple[int, ...] = (42, 43, 44)
MAIN_DIR: Path = RUNS_DIR / "53_principal"
ABLATION_SUMMARY: Path = METRICS_DIR / "09b_ablacao_resumo.json"


def winner(summary: Path = ABLATION_SUMMARY) -> dict:
    """Protocolo vencedor da 5.2 (estratégia e contraste)."""
    return json.loads(summary.read_text(encoding="utf-8"))["vencedor"]


def make_config(arch: str, seed: int, *, win: dict | None = None) -> TrainConfig:
    win = win or winner()
    return TrainConfig(arch=arch, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]))


def grid() -> list[dict]:
    """Semente por semente: resultados parciais já cobrem as três redes."""
    return [{"arch": a, "seed": s} for s in SEEDS for a in ARCHS]


def run_dir(arch: str, seed: int, root: Path = MAIN_DIR) -> Path:
    return Path(root) / f"{arch}_s{seed}"


def ablation_source(arch: str, seed: int, win: dict) -> Path | None:
    """Execução equivalente da ablação, se existir (só EfficientNet-B0, sementes 42 e 43)."""
    if arch != A.ARCH or seed not in A.SEEDS:
        return None
    return A.run_dir(win["strategy"], win["contrast"], seed)


def run_all(*, root: Path = MAIN_DIR, force: bool = False, reuse: bool = True,
            log: Callable[[str], None] | None = print) -> list[dict]:
    """Executa a grade, pulando as completas e copiando as equivalentes da ablação."""
    win = winner()
    out = []
    for i, g in enumerate(grid(), 1):
        cfg = make_config(**g, win=win)
        d = run_dir(**g, root=root)
        tag = f"[{i}/{len(grid())}] {d.name}"
        if not force and A.is_done(d, cfg):
            origin = json.loads((d / "origin.json").read_text(encoding="utf-8"))["origin"]
            if log:
                log(f"{tag}: já executada ({origin})")
            out.append({**g, "origin": origin})
            continue
        src = ablation_source(**g, win=win) if reuse else None
        if src is not None and A.is_done(src, cfg):
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(src, d)
            origin = f"copiada de {src.name} (ablação 5.2)"
            if log:
                log(f"{tag}: {origin}")
        else:
            if log:
                log(f"{tag}: treinando")
            model, summary = run_kermany(cfg, d, log=log)
            del model
            torch.cuda.empty_cache()
            A.post_evaluate(d, cfg)
            origin = "treinada na 5.3"
            if log:
                log(f"{tag}: melhor época {summary['best']['epoch']}, AUC val "
                    f"{summary['best']['val_auc']:.4f}, {summary['total_s'] / 60:.1f} min")
        (d / "origin.json").write_text(json.dumps({"origin": origin}, ensure_ascii=False),
                                       encoding="utf-8")
        out.append({**g, "origin": origin})
    return out


def collect(root: Path = MAIN_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(uma linha por execução, históricos empilhados, margens de validação por execução)."""
    rows, hists, margins = [], [], {}
    y_ref = None
    for g in grid():
        d = run_dir(**g, root=root)
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        post = json.loads((d / "post.json").read_text(encoding="utf-8"))
        origin = json.loads((d / "origin.json").read_text(encoding="utf-8"))["origin"]
        h = pd.read_csv(d / "history.csv").assign(**g)
        vp = pd.read_csv(d / "val_preds.csv")
        y = vp["y"].to_numpy()
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            raise RuntimeError("as execuções não usam a mesma validação")
        margins[(g["arch"], g["seed"])] = vp["margin"].to_numpy()
        b = run["best"]
        hb = h[h["epoch"] == b["epoch"]].iloc[0]
        rows.append({**g, "origin": origin, "epochs_run": run["epochs_run"],
                     "stopped_early": run["stopped_early"], "best_epoch": b["epoch"],
                     "val_auc": float(roc_auc_score(y, vp["margin"])), "val_loss": b["val_loss"],
                     "val_sensitivity": b["val_sensitivity"],
                     "val_specificity": b["val_specificity"], "val_brier": b["val_brier"],
                     "trainsub_auc": hb["trainsub_auc"], "trainsub_loss": hb["trainsub_loss"],
                     "skipped_steps": int(h["skipped_steps"].sum()),
                     "vram_peak_gb": float(h["vram_peak_gb"].max()),
                     "total_min": run["total_s"] / 60, **post})
        hists.append(h)
    margins["y"] = y_ref
    return pd.DataFrame(rows), pd.concat(hists, ignore_index=True), margins


def select_arch(margins: dict, *, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Regra de 1 EP entre as arquiteturas (simplicidade = número de parâmetros)."""
    runs = [k for k in margins if k != "y"]
    groups = {a: [margins[r] for r in sorted(runs) if r[0] == a] for a in ARCHS}
    res = A.one_se_rule(groups, margins["y"], order=list(ARCHS), n_boot=n_boot, seed=seed)
    return res.rename(columns={"key": "arch"})
