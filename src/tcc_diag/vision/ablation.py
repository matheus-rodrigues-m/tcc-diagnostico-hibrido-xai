"""Ablação da etapa 5.2: contraste × estratégia de ajuste na EfficientNet-B0.

**Grade** (20 execuções): 5 modos de contraste (`raw`, `he`, `clahe1`, `clahe2`, `clahe3`; D4.13)
× 2 estratégias × 2 sementes (42, 43).
- `lp` (*linear probe*): só a cabeça aprende, backbone congelado o treino todo (Kermany 2018,
  p. 13: "convolutional layers were frozen").
- `ft` (rede inteira): o protocolo de dois estágios da etapa 5.1 (Kundu 2021, p. 15: o melhor
  resultado com todas as camadas treináveis).
A EfficientNet-B0 é a mais barata das três (etapa 0.6). O vencedor é levado para as três redes
na 5.3.

**Regra de escolha (definida antes de ver os resultados; só a validação do Kermany):**
1. Pontuação de cada configuração = média, nas 2 sementes, da AUC de validação do melhor
   checkpoint (calculada sobre a margem).
2. Melhor configuração b = a de maior pontuação.
3. Erro-padrão (EP) de b por *bootstrap* estratificado da validação (2.000 reamostragens; a
   pontuação é recalculada, com as 2 sementes, em cada reamostragem).
4. Equivalentes a b = configurações com pontuação ≥ pontuação(b) − EP(b): a **regra de 1
   erro-padrão** (Kuhn & Johnson 2013, p. 75), já usada na Fase 2.
5. Entre as equivalentes, escolhe-se a **mais simples**, numa ordem fixada antes: *linear probe*
   antes de rede inteira (menos parâmetros livres, menos variância); depois `raw` < `he` <
   `clahe1` < `clahe2` < `clahe3` (sem processamento < sem parâmetro < *clip* crescente).

O IC 95% pareado da diferença Δ = pontuação(b) − pontuação(c), com as mesmas reamostragens para
todas as configurações, é relatado como descrição. Ele **não** define a equivalência porque não é
monotônico: depende da correlação de cada par com b. No teste a seco com dados sintéticos, uma
configuração saiu "diferente" de b enquanto outra, de pontuação menor, saiu "equivalente". O
limiar de 1 EP é o mesmo para todas, de modo que, se c é equivalente, qualquer configuração
melhor que c também é.

**RSNA só descritivo:** cada checkpoint é avaliado também na validação equilibrada por incidência
do RSNA (`ft_val` ∩ `ft_balanced`, 598 imagens; adultos, outro hospital). Esse número **não**
entra na escolha: serve para ver se algum modo de contraste transfere melhor para outro domínio
(hipótese da etapa 4.3). O teste oficial do Kermany e o teste do RSNA não são lidos.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from tcc_diag.vision import data as D
from tcc_diag.vision.preprocess import CONTRAST_MODES
from tcc_diag.vision.train import (
    RUNS_DIR,
    TrainConfig,
    kermany_datasets,
    load_checkpoint,
    predict,
    run_kermany,
)

ARCH = "efficientnet_b0"
STRATEGIES: tuple[str, ...] = ("lp", "ft")
STRATEGY_LABEL = {"lp": "linear probe", "ft": "rede inteira"}
SEEDS: tuple[int, ...] = (42, 43)
ABLATION_DIR: Path = RUNS_DIR / "52_ablacao"
# ordem de simplicidade (desempate da regra de escolha): estratégia, depois contraste
SIMPLICITY: list[tuple[str, str]] = [(s, c) for s in STRATEGIES for c in CONTRAST_MODES]


def grid() -> list[dict]:
    """As 20 execuções, semente por semente (os resultados parciais já cobrem toda a grade)."""
    return [{"strategy": s, "contrast": c, "seed": seed}
            for seed in SEEDS for s in STRATEGIES for c in CONTRAST_MODES]


def make_config(strategy: str, contrast: str, seed: int) -> TrainConfig:
    if strategy not in STRATEGIES:
        raise ValueError(f"estratégia desconhecida: {strategy!r}")
    return TrainConfig(arch=ARCH, contrast=contrast, seed=seed, finetune=(strategy == "ft"))


def run_dir(strategy: str, contrast: str, seed: int, root: Path = ABLATION_DIR) -> Path:
    return Path(root) / f"{strategy}_{contrast}_s{seed}"


def is_done(d: Path, cfg: TrainConfig) -> bool:
    """Execução completa com a MESMA configuração (treino + avaliação posterior).

    Campos acrescentados depois a `TrainConfig` (ex.: `aspect_aug`, etapa 5.4b) não existem nos
    `run.json` antigos; ausentes, valem o padrão, que reproduz o comportamento da época."""
    rj, pj = d / "run.json", d / "post.json"
    if not (rj.is_file() and pj.is_file()):
        return False
    stored = json.loads(rj.read_text(encoding="utf-8"))["config"]
    current, default = cfg.to_dict(), TrainConfig().to_dict()
    if set(stored) - set(current):
        return False
    return all(stored.get(k, default[k]) == v for k, v in current.items())


def rsna_eval_table() -> pd.DataFrame:
    """Validação equilibrada por incidência do RSNA (opacidade × normal)."""
    R = D.rsna_table()
    R = R[(R["split"] == "ft_val") & R["ft_balanced"].astype(bool)].copy()
    R["y"] = R["y"].astype(int)
    return R.reset_index(drop=True)


def post_evaluate(d: Path, cfg: TrainConfig, device: torch.device | str = "cuda") -> dict:
    """Recarrega `best.pt`; confere as predições de validação salvas e avalia no RSNA."""
    device = torch.device(device)
    model, ckpt = load_checkpoint(d / "best.pt", device)
    ds = kermany_datasets(cfg)
    val_loader = D.make_loader(ds["val"], batch_size=64, num_workers=cfg.num_workers)
    logits, y = predict(model, val_loader, device, cfg.amp)
    saved = pd.read_csv(d / "val_preds.csv")
    margin = logits[:, 1] - logits[:, 0]
    if not np.array_equal(saved["y"].to_numpy(), y):
        raise RuntimeError(f"{d.name}: rótulos de validação diferentes dos salvos")
    R = rsna_eval_table()
    r_loader = D.make_loader(D.XrayDataset(R["cache_path"], R["y"], contrast=cfg.contrast),
                             batch_size=64, num_workers=cfg.num_workers)
    rl, ry = predict(model, r_loader, device, cfg.amp)
    rm = rl[:, 1] - rl[:, 0]
    pd.DataFrame({"patientId": R["patientId"], "view": R["view"], "y": ry, "margin": rm}).to_csv(
        d / "rsna_ftval_preds.csv", index=False)
    post = {"best_epoch": ckpt["epoch"],
            "val_reload_maxdiff": float(np.abs(margin - saved["margin"].to_numpy()).max()),
            "rsna_n": len(R), "rsna_auc": float(roc_auc_score(ry, rm))}
    for v in ("AP", "PA"):
        m = (R["view"] == v).to_numpy()
        post[f"rsna_auc_{v.lower()}"] = float(roc_auc_score(ry[m], rm[m]))
    (d / "post.json").write_text(json.dumps(post, indent=2), encoding="utf-8")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return post


def run_all(*, root: Path = ABLATION_DIR, force: bool = False,
            log: Callable[[str], None] | None = print) -> list[Path]:
    """Executa a grade, pulando as execuções já completas (pode ser retomada)."""
    done = []
    for i, g in enumerate(grid(), 1):
        cfg = make_config(**g)
        d = run_dir(**g, root=root)
        tag = f"[{i:2d}/{len(grid())}] {d.name}"
        if not force and is_done(d, cfg):
            if log:
                log(f"{tag}: já executada")
            done.append(d)
            continue
        if log:
            log(f"{tag}: treinando")
        model, summary = run_kermany(cfg, d, log=log)
        del model
        torch.cuda.empty_cache()
        post = post_evaluate(d, cfg)
        if log:
            log(f"{tag}: melhor época {summary['best']['epoch']}, AUC val "
                f"{summary['best']['val_auc']:.4f}, RSNA {post['rsna_auc']:.3f}, "
                f"{summary['total_s'] / 60:.1f} min")
        done.append(d)
    return done


# ------------------------------------------------------------------ coleta e escolha


def collect(root: Path = ABLATION_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(uma linha por execução, históricos empilhados, margens de validação por execução)."""
    rows, hists, margins = [], [], {}
    y_ref = None
    for g in grid():
        d = run_dir(**g, root=root)
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        post = json.loads((d / "post.json").read_text(encoding="utf-8"))
        h = pd.read_csv(d / "history.csv").assign(**g)
        vp = pd.read_csv(d / "val_preds.csv")
        y = vp["y"].to_numpy()
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            raise RuntimeError("as execuções não usam a mesma validação")
        margins[(g["strategy"], g["contrast"], g["seed"])] = vp["margin"].to_numpy()
        b = run["best"]
        best_row = h[h["epoch"] == b["epoch"]].iloc[0]
        rows.append({**g, "epochs_run": run["epochs_run"], "stopped_early": run["stopped_early"],
                     "best_epoch": b["epoch"], "val_auc": float(roc_auc_score(y, vp["margin"])),
                     "val_loss": b["val_loss"], "val_sensitivity": b["val_sensitivity"],
                     "val_specificity": b["val_specificity"], "val_brier": b["val_brier"],
                     "trainsub_auc": best_row["trainsub_auc"],
                     "trainsub_loss": best_row["trainsub_loss"],
                     "skipped_steps": int(h["skipped_steps"].sum()),
                     "vram_peak_gb": float(h["vram_peak_gb"].max()),
                     "total_min": run["total_s"] / 60, **post})
        hists.append(h)
    margins["y"] = y_ref
    return pd.DataFrame(rows), pd.concat(hists, ignore_index=True), margins


def _boot_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Reamostragem estratificada: cada linha mantém o número de positivos e negativos."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.hstack([rng.choice(neg, (n_boot, len(neg))), rng.choice(pos, (n_boot, len(pos)))])


def auc_rows(y_rows: np.ndarray, s_rows: np.ndarray) -> np.ndarray:
    """AUC de cada linha (estatística de Mann-Whitney, empates com meio ponto)."""
    r = rankdata(s_rows, axis=1)
    n1 = y_rows.sum(axis=1)
    n0 = y_rows.shape[1] - n1
    return ((r * y_rows).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def one_se_rule(groups: dict, y: np.ndarray, *, order: list, n_boot: int = 2000,
                seed: int = 0) -> pd.DataFrame:
    """Regra de 1 erro-padrão com preferência pela opção mais simples (genérica).

    `groups`: chave → lista de margens de validação (uma por semente). `order`: chaves da mais
    simples para a mais complexa. Devolve uma linha por chave, na ordem de `order`, com a
    pontuação (AUC média nas sementes), o IC 95% pareado da diferença para a melhor (descritivo),
    o limiar `melhor − EP(melhor)`, `equivalent` e `chosen`.
    """
    keys = [k for k in order if k in groups]
    idx = _boot_indices(y, n_boot, seed)
    yb = y[idx]
    point, boot = {}, {}
    for k in keys:
        point[k] = float(np.mean([roc_auc_score(y, m) for m in groups[k]]))
        boot[k] = np.mean([auc_rows(yb, m[idx]) for m in groups[k]], axis=0)
    best = max(keys, key=lambda k: point[k])
    se_best = float(boot[best].std(ddof=1))
    out = []
    for k in keys:
        lo, hi = np.percentile(boot[best] - boot[k], [2.5, 97.5])
        out.append({"key": k, "score": point[k], "delta": point[best] - point[k],
                    "delta_lo": lo, "delta_hi": hi, "boot_se": float(boot[k].std(ddof=1)),
                    "threshold": point[best] - se_best, "best": k == best,
                    "equivalent": bool(point[k] >= point[best] - se_best)})
    res = pd.DataFrame(out)
    first = res.index[res["equivalent"]][0]  # `keys` já está na ordem de simplicidade
    res["chosen"] = res.index == first
    return res


def select_config(margins: dict, *, n_boot: int = 2000, seed: int = 0,
                  order: list[tuple[str, str]] = SIMPLICITY,
                  candidates: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Aplica a regra de escolha da ablação (docstring do módulo). `margins`: saída de `collect`."""
    runs = [k for k in margins if k != "y"]
    keys = {k[:2] for k in runs}
    if candidates is not None:
        keys &= set(candidates)
    groups = {k: [margins[r] for r in sorted(runs) if r[:2] == k] for k in keys}
    res = one_se_rule(groups, margins["y"], order=order, n_boot=n_boot, seed=seed)
    res.insert(0, "strategy", [k[0] for k in res["key"]])
    res.insert(1, "contrast", [k[1] for k in res["key"]])
    return res.drop(columns="key")
