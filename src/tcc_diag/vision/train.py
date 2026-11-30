"""Loop de treino das CNNs (etapa 5.1).

**Protocolo em dois estágios** (plano mestre, Fase 5):
1. **Cabeça** (`head_epochs`, padrão 3): backbone congelado, BatchNorm do backbone em modo de
   avaliação, só a cabeça nova aprende (taxa `lr_head`). É o que Kermany et al. 2018 (p. 13)
   fizeram durante todo o treino ("convolutional layers were frozen"). Ennab et al. 2025 (p. 4)
   também partem do backbone congelado.
2. **Rede inteira** (até `max_epochs` no total): backbone com `lr_backbone` e cabeça com
   `lr_head`. Aquecimento linear (`warmup_epochs`) seguido de decaimento em cosseno até zero no
   fim do teto de épocas. Kundu et al. 2021 (p. 15) obtiveram o melhor resultado com todas as
   camadas treináveis. Kermany (p. 13), ao contrário, viu o fine-tuning completo sobreajustar.
   A etapa 5.2 compara as duas estratégias (`finetune=False` = só o estágio 1, *linear probe*).

Treinar a cabeça primeiro evita que os gradientes de uma cabeça aleatória deformem as
características pré-treinadas logo nas primeiras iterações.

**Hiperparâmetros-base (com fonte):**
- AdamW com taxa de 1e-4 no backbone: Adam com 1e-4 em Kundu 2021 (Tab. 2, p. 12), Sebastian
  2025 (p. 14) e Ennab 2025 (p. 4).
- Taxa de 1e-3 na cabeça: Kermany 2018 (p. 13).
- *Weight decay* de 1e-4: He 2016 (p. 4) e Huang 2017 (p. 5). Não se aplica a vieses nem a
  parâmetros de normalização (vetores 1-D).
- Lote de 32: Sebastian 2025 (p. 14) e etapa 0.6.
- Early stopping com paciência de 7 épocas e teto de 30. Ennab 2025 (p. 4): paciência de 10 e
  teto de 50. Kundu 2021 (Tab. 2): 30 épocas.

**Early stopping** (Goodfellow, Bengio & Courville 2016, §7.8, Algoritmo 7.1). Monitora-se a
AUC de validação, a métrica primária, que não depende de limiar. O empate é desfeito pela perda
de validação: com o atalho de compressão (D4.10), a AUC de validação pode saturar perto de 1, e
a perda continua informativa. Guardam-se os pesos da melhor época. A interrupção só pode
ocorrer depois das `head_epochs` primeiras épocas: no protocolo completo, isso é o estágio 2; no
*linear probe* (etapa 5.2), as mesmas épocas mínimas, com a mesma paciência.

**Precisão mista** (AMP fp16 + `GradScaler`): reduz memória e tempo (etapa 0.6). Os passos cujo
gradiente vira inf/NaN são pulados pelo `GradScaler` e contados no histórico.

**Saídas por execução** (`out_dir`):
- `history.csv`: uma linha por época, regravado a cada época;
- `best.pt`: pesos, configuração, época e métricas de validação;
- `val_preds.csv`: logit e probabilidade da validação no melhor checkpoint. A etapa 5.4 usa
  esses logits para o limiar e para o *temperature scaling*, sem tocar no teste;
- `run.json`: resumo da execução.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from tcc_diag.metrics import binary_metrics
from tcc_diag.paths import XRAY_MODELS_DIR
from tcc_diag.seed import set_seed
from tcc_diag.vision import data as D
from tcc_diag.vision.models import (
    HEAD_NAME,
    build_model,
    set_backbone_frozen,
    set_train_mode,
    split_parameters,
)

RUNS_DIR: Path = XRAY_MODELS_DIR / "runs"
# Windows: ao esgotar a VRAM, o driver pode transbordar para a RAM sem erro e o treino fica
# dezenas de vezes mais lento (etapa 0.6). Com o teto, o PyTorch lança OutOfMemoryError antes.
VRAM_FRACTION = 0.95


@dataclass(frozen=True)
class TrainConfig:
    arch: str = "efficientnet_b0"
    contrast: str = "raw"
    seed: int = 42
    batch_size: int = 32
    head_epochs: int = 3
    max_epochs: int = 30
    finetune: bool = True
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    patience: int = 7
    min_delta: float = 1e-4
    dropout: float = 0.3
    class_weighted: bool = True
    amp: bool = True
    grad_clip: float | None = None
    num_workers: int = 4
    split_col: str = "split"
    limit_train_batches: int | None = None  # só para testes rápidos
    aspect_aug: str = "none"  # etapa 5.4b: "none", "aleatoria" ou "reamostra" (data.py)
    aspect_cap: float = 1.6
    aspect_fill: str = "preto"  # etapa 5.4c: "cobre" = sem preenchimento
    band_p: float = 0.0  # etapa 5.4c: probabilidade das faixas lisas aleatórias nas bordas
    band_max: float = 0.2
    dataset: str = "kermany"  # etapa 5.6: "rsna" = ajuste fino no subconjunto equilibrado
    init: str = "imagenet"  # etapa 5.6: "kermany" = parte do checkpoint da 5.3 (mesma arch/semente)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ peças do loop


def lr_multiplier(step: int, *, steps_per_epoch: int, head_epochs: int, warmup_epochs: int,
                  max_epochs: int, finetune: bool = True) -> float:
    """Fator da taxa de aprendizado no passo global `step` (0-based).

    Estágio 1 (e no *linear probe*): constante (1). Estágio 2: aquecimento linear de
    `warmup_epochs`, depois cosseno até 0 no fim de `max_epochs`.
    """
    s2 = step - head_epochs * steps_per_epoch
    if not finetune or s2 < 0:
        return 1.0
    warm = warmup_epochs * steps_per_epoch
    total = max(1, (max_epochs - head_epochs) * steps_per_epoch)
    if s2 < warm:
        return (s2 + 1) / warm
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s2 - warm) / max(1, total - warm))))


class EarlyStopping:
    """Melhora = AUC maior que a melhor + `min_delta`, ou AUC não pior com perda menor."""

    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best_score, self.best_loss = -math.inf, math.inf
        self.bad_epochs = 0

    def step(self, score: float, loss: float) -> bool:
        improved = (score > self.best_score + self.min_delta
                    or (score >= self.best_score and loss < self.best_loss))
        if improved:
            self.best_score, self.best_loss, self.bad_epochs = score, loss, 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def make_optimizer(model: nn.Module, head_name: str, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW com dois grupos de taxa (backbone e cabeça); sem *weight decay* em vetores 1-D."""
    backbone, head = split_parameters(model, head_name)
    groups = []
    for params, lr, tag in ((backbone, cfg.lr_backbone, "backbone"), (head, cfg.lr_head, "head")):
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        groups += [{"params": decay, "lr": lr, "base_lr": lr, "weight_decay": cfg.weight_decay,
                    "tag": tag},
                   {"params": no_decay, "lr": lr, "base_lr": lr, "weight_decay": 0.0, "tag": tag}]
    return torch.optim.AdamW([g for g in groups if g["params"]])


def _autocast(device: torch.device, amp: bool):
    return torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda")


def margin_to_proba(margin: np.ndarray) -> np.ndarray:
    """Sigmoide em float64: em float32, p vira exatamente 1,0 a partir de margem ≈ 17 e cria
    empates artificiais entre as imagens mais confiantes."""
    return 1.0 / (1.0 + np.exp(-np.asarray(margin, dtype=np.float64)))


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device,
            amp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(logits (n, 2) em float32, rótulos). Modo de avaliação: sem dropout, BN acumulada."""
    model.eval()
    out, ys = [], []
    for xb, yb in loader:
        with _autocast(device, amp):
            logits = model(xb.to(device, non_blocking=True))
        out.append(logits.float().cpu())
        ys.append(yb)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, *, amp: bool = True,
             class_weight: torch.Tensor | None = None) -> dict:
    """Perda (mesma ponderação do treino), métricas no limiar provisório 0,5 e predições.

    A AUC é calculada sobre a margem (logit₁ − logit₀), que ordena as imagens sem saturar."""
    logits, y = predict(model, loader, device, amp)
    lt, yt = torch.from_numpy(logits), torch.from_numpy(y)
    loss = nn.functional.cross_entropy(lt, yt, weight=class_weight).item()
    margin = logits[:, 1] - logits[:, 0]
    proba = margin_to_proba(margin)
    metrics = binary_metrics(y, proba)
    if len(np.unique(y)) == 2:
        metrics["auc"] = float(roc_auc_score(y, margin))
    return {"loss": loss, "metrics": metrics, "y": y, "margin": margin, "proba": proba}


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    scaler: torch.amp.GradScaler, loss_fn: nn.Module, device: torch.device, *,
                    lr_at: Callable[[int], float], step0: int, amp: bool,
                    grad_clip: float | None, limit_batches: int | None = None) -> dict:
    trainable = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]
    tot_loss = tot_correct = n_seen = skipped = 0
    norms = []
    step = step0
    t0 = time.perf_counter()
    for i, (xb, yb) in enumerate(loader):
        if limit_batches is not None and i >= limit_batches:
            break
        mult = lr_at(step)
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * mult
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            logits = model(xb)
            loss = loss_fn(logits.float(), yb)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"perda não finita no passo {step}: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(trainable, grad_clip if grad_clip else math.inf)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.is_enabled() and scaler.get_scale() < scale_before:
            skipped += 1  # gradiente inf/NaN: o GradScaler pulou o passo e reduziu a escala
        elif torch.isfinite(norm):
            norms.append(norm.item())
        b = len(yb)
        tot_loss += loss.item() * b
        tot_correct += (logits.argmax(1) == yb).sum().item()
        n_seen += b
        step += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"train_loss": tot_loss / n_seen, "train_acc": tot_correct / n_seen,
            "grad_norm": float(np.mean(norms)) if norms else float("nan"),
            "skipped_steps": skipped, "steps": step - step0, "train_s": dt,
            "train_img_s": n_seen / dt}


# ------------------------------------------------------------------ treino completo


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, cfg: TrainConfig,
        out_dir: Path, *, head_name: str | None = None, device: torch.device | str | None = None,
        train_eval_loader: DataLoader | None = None, class_weight: torch.Tensor | None = None,
        log: Callable[[str], None] | None = print) -> dict:
    """Treina em dois estágios com early stopping; devolve o resumo e deixa no `model` os pesos
    da melhor época. `train_eval_loader` (opcional): subconjunto do treino avaliado sem
    augmentation nem dropout a cada época, para medir a distância treino × validação."""
    head_name = head_name or HEAD_NAME[cfg.arch]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    model.to(device)
    cw = class_weight.to(device) if class_weight is not None else None
    loss_fn = nn.CrossEntropyLoss(weight=cw)
    optimizer = make_optimizer(model, head_name, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")
    spe = len(train_loader) if cfg.limit_train_batches is None else min(
        len(train_loader), cfg.limit_train_batches)

    def lr_at(step: int) -> float:
        return lr_multiplier(step, steps_per_epoch=spe, head_epochs=cfg.head_epochs,
                             warmup_epochs=cfg.warmup_epochs, max_epochs=cfg.max_epochs,
                             finetune=cfg.finetune)

    stopper = EarlyStopping(cfg.patience, cfg.min_delta)
    history: list[dict] = []
    best: dict = {}
    step, t_start = 0, time.perf_counter()
    stopped_early = False
    for epoch in range(1, cfg.max_epochs + 1):
        frozen = (not cfg.finetune) or epoch <= cfg.head_epochs
        set_backbone_frozen(model, head_name, frozen)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        set_train_mode(model, head_name, backbone_frozen=frozen)
        tr = train_one_epoch(model, train_loader, optimizer, scaler, loss_fn, device,
                             lr_at=lr_at, step0=step, amp=cfg.amp, grad_clip=cfg.grad_clip,
                             limit_batches=cfg.limit_train_batches)
        step += tr["steps"]
        t_val = time.perf_counter()
        va = evaluate(model, val_loader, device, amp=cfg.amp, class_weight=class_weight)
        row = {"epoch": epoch, "stage": "head" if frozen else "full",
               "lr_backbone": 0.0 if frozen else cfg.lr_backbone * lr_at(step - 1),
               "lr_head": cfg.lr_head * lr_at(step - 1), **tr,
               "val_loss": va["loss"], **{f"val_{k}": v for k, v in va["metrics"].items()}}
        if train_eval_loader is not None:
            te = evaluate(model, train_eval_loader, device, amp=cfg.amp, class_weight=class_weight)
            row |= {"trainsub_loss": te["loss"], "trainsub_auc": te["metrics"]["auc"]}
        row["eval_s"] = time.perf_counter() - t_val
        row["vram_peak_gb"] = (torch.cuda.max_memory_allocated() / 1024**3
                               if device.type == "cuda" else 0.0)
        improved = stopper.step(va["metrics"]["auc"], va["loss"])
        row["improved"] = improved
        history.append(row)
        if improved:
            best = {"epoch": epoch, "stage": row["stage"], "val_loss": va["loss"],
                    **{f"val_{k}": v for k, v in va["metrics"].items()}}
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(),
                        "head_name": head_name, "epoch": epoch, "val": best},
                       out_dir / "best.pt")
            pd.DataFrame({"y": va["y"], "margin": va["margin"], "proba": va["proba"]}).to_csv(
                out_dir / "val_preds.csv", index_label="i")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if log:
            log(f"época {epoch:2d} [{row['stage']}] perda treino {tr['train_loss']:.4f} · "
                f"val perda {va['loss']:.4f} AUC {va['metrics']['auc']:.4f} · "
                f"{tr['train_img_s']:.0f} img/s{' *' if improved else ''}")
        if epoch > cfg.head_epochs and stopper.should_stop:
            stopped_early = True
            break

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    summary = {"config": cfg.to_dict(), "head_name": head_name, "device": str(device),
               "epochs_run": len(history), "stopped_early": stopped_early, "best": best,
               "total_s": time.perf_counter() - t_start,
               "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return summary


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Reconstrói a rede a partir de `best.pt` (sem baixar pesos do ImageNet de novo)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], pretrained=False, dropout=cfg["dropout"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


# ------------------------------------------------------------------ Kermany


def kermany_datasets(cfg: TrainConfig, table: pd.DataFrame | None = None) -> dict:
    aspect = D.AspectAug(cfg.aspect_aug, cfg.aspect_cap, cfg.aspect_fill)
    bands = D.BandAug(cfg.band_p, cfg.band_max)
    K = D.kermany_table(with_size=aspect.mode != "none") if table is None else table
    out = {}
    for s in ("train", "val", "test"):
        part = K[K[cfg.split_col] == s]
        train = s == "train"
        out[s] = D.XrayDataset(part["cache_path"], part["y"], contrast=cfg.contrast,
                               train=train,
                               aspects=part["aspect"] if train and aspect.mode != "none" else None,
                               aspect_aug=aspect if train else D.NO_ASPECT,
                               band_aug=bands if train else D.NO_BANDS)
    out["train_labels"] = K.loc[K[cfg.split_col] == "train", "y"].to_numpy()
    return out


def stratified_subset(labels: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Índices de uma amostra estratificada fixa (para avaliar o treino a cada época)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(labels):
        pos = np.flatnonzero(labels == c)
        k = round(n * len(pos) / len(labels))
        idx.append(rng.choice(pos, size=min(k, len(pos)), replace=False))
    return np.sort(np.concatenate(idx))


def run_kermany(cfg: TrainConfig, out_dir: Path, *, train_eval_n: int = 1000,
                log: Callable[[str], None] | None = print) -> tuple[nn.Module, dict]:
    """Execução completa no Kermany: semente → rede → loaders → `fit`."""
    set_seed(cfg.seed)
    model = build_model(cfg.arch, dropout=cfg.dropout)
    ds = kermany_datasets(cfg)
    train_loader = D.make_loader(ds["train"], batch_size=cfg.batch_size, shuffle=True,
                                 seed=cfg.seed, num_workers=cfg.num_workers)
    val_loader = D.make_loader(ds["val"], batch_size=64, num_workers=cfg.num_workers)
    eval_ds = D.XrayDataset(ds["train"].paths, ds["train"].labels, contrast=cfg.contrast,
                            train=False)
    sub = stratified_subset(ds["train_labels"], train_eval_n, seed=cfg.seed)
    train_eval_loader = D.make_loader(Subset(eval_ds, sub.tolist()), batch_size=64,
                                      num_workers=cfg.num_workers)
    cw = D.class_weights(ds["train_labels"]) if cfg.class_weighted else None
    summary = fit(model, train_loader, val_loader, cfg, out_dir,
                  train_eval_loader=train_eval_loader, class_weight=cw, log=log)
    summary["train_eval_n"] = len(sub)
    return model, summary


# ------------------------------------------------------------------ teste de sanidade


def overfit_batch(model: nn.Module, x: torch.Tensor, y: torch.Tensor, *, head_name: str,
                  steps: int = 150, frozen: bool = False, lr_backbone: float = 1e-4,
                  lr_head: float = 1e-3, amp: bool = True,
                  device: torch.device | str | None = None) -> pd.DataFrame:
    """Treina repetidamente num único lote fixo (sem augmentation) e devolve a perda por passo.

    "Fit a tiny dataset" (Goodfellow et al. 2016, §11.5): uma rede com capacidade suficiente
    tem de decorar um lote pequeno; se a perda não vai a ~0, o defeito está no código (rótulos,
    perda, otimizador, gradientes), e não na dificuldade do problema.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    x, y = x.to(device), y.to(device)
    set_backbone_frozen(model, head_name, frozen)
    cfg = TrainConfig(lr_head=lr_head, lr_backbone=lr_backbone, weight_decay=0.0)
    opt = make_optimizer(model, head_name, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=amp and device.type == "cuda")
    rows = []
    for s in range(steps):
        set_train_mode(model, head_name, backbone_frozen=frozen)
        opt.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        rows.append({"step": s + 1, "loss": loss.item(),
                     "acc": (logits.argmax(1) == y).float().mean().item()})
    model.eval()
    with torch.inference_mode(), _autocast(device, amp):
        logits = model(x).float()
    out = pd.DataFrame(rows)
    out.attrs["eval_loss"] = nn.functional.cross_entropy(logits, y).item()
    out.attrs["eval_acc"] = (logits.argmax(1) == y).float().mean().item()
    return out
