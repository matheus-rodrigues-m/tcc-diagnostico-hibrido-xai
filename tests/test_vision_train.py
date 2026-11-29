"""Testes do loop de treino (etapa 5.1), em CPU, com uma rede minúscula e dados sintéticos."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tcc_diag.vision import models as M
from tcc_diag.vision import train as T


class Tiny(nn.Module):
    """Conv → BN → ReLU → (média global | achatamento) → cabeça. Sem a média global, cada
    imagem 16×16 vira 2.048 características: capacidade de sobra para decorar um lote."""

    def __init__(self, pool: bool = True):
        super().__init__()
        tail = [nn.AdaptiveAvgPool2d(1), nn.Flatten()] if pool else [nn.Flatten()]
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                                      *tail)
        self.fc = M.make_head(8 if pool else 8 * 16 * 16)

    def forward(self, x):
        return self.fc(self.features(x))


def synthetic(n=96, seed=0, shift=1.5):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    x = torch.randn(n, 3, 16, 16, generator=g) + shift * y.view(-1, 1, 1, 1).float()
    return TensorDataset(x, y)


def loaders(seed=0):
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(synthetic(96, 0), batch_size=16, shuffle=True, generator=g)
    va = DataLoader(synthetic(48, 1), batch_size=16)
    return tr, va


def cfg(**kw):
    base = dict(arch="tiny", head_epochs=1, max_epochs=4, patience=2, warmup_epochs=1,
                lr_head=1e-2, lr_backbone=1e-2, amp=False, num_workers=0)
    return T.TrainConfig(**(base | kw))


def test_lr_schedule():
    kw = dict(steps_per_epoch=10, head_epochs=2, warmup_epochs=1, max_epochs=6)
    assert all(T.lr_multiplier(s, **kw) == 1.0 for s in range(20))  # estágio 1 constante
    warm = [T.lr_multiplier(s, **kw) for s in range(20, 30)]
    assert warm == pytest.approx([(i + 1) / 10 for i in range(10)])  # aquecimento linear
    cos = [T.lr_multiplier(s, **kw) for s in range(30, 60)]
    assert np.all(np.diff(cos) <= 1e-12) and cos[0] == pytest.approx(1.0) and cos[-1] < 0.01
    assert T.lr_multiplier(55, **kw, finetune=False) == 1.0  # linear probe: constante


def test_early_stopping_rule():
    es = T.EarlyStopping(patience=2, min_delta=1e-3)
    assert es.step(0.90, 0.5)            # primeira época sempre melhora
    assert not es.step(0.9005, 0.6)      # ganho < min_delta e perda maior: não melhora
    assert es.step(0.90, 0.4)            # mesma AUC com perda menor: desempate pela perda
    assert not es.step(0.80, 0.3)        # AUC pior não melhora, mesmo com perda menor
    assert not es.should_stop
    assert not es.step(0.85, 0.3)
    assert es.should_stop and es.best_score == 0.90


def test_frozen_backbone_keeps_batchnorm_statistics():
    model = Tiny()
    before = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("fc")}
    M.set_backbone_frozen(model, "fc", True)
    M.set_train_mode(model, "fc", backbone_frozen=True)
    assert model.fc.training and not model.features.training
    model(torch.randn(8, 3, 16, 16) * 5 + 3)
    after = model.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in before.items())
    # sem o cuidado, model.train() alteraria a média acumulada da BatchNorm
    model.train()
    model(torch.randn(8, 3, 16, 16) * 5 + 3)
    assert not torch.equal(before["features.1.running_mean"], model.features[1].running_mean)


def test_optimizer_groups_and_weight_decay():
    model = Tiny()
    opt = T.make_optimizer(model, "fc", cfg(lr_head=1e-3, lr_backbone=1e-4, weight_decay=0.1))
    for g in opt.param_groups:
        assert g["base_lr"] == (1e-3 if g["tag"] == "head" else 1e-4)
        assert g["weight_decay"] == (0.1 if all(p.ndim > 1 for p in g["params"]) else 0.0)
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == M.count_parameters(model)


def test_head_init_gives_ln2_loss():
    model = Tiny()
    x, y = synthetic(64)[:]
    model.eval()
    with torch.no_grad():
        loss = nn.functional.cross_entropy(model(x), y).item()
    assert abs(loss - math.log(2)) < 1e-6  # cabeça zerada: logits iguais


def test_overfit_one_batch():
    torch.manual_seed(0)
    x, y = synthetic(16, 3, shift=0.0)[:]  # sem sinal: só decorando
    out = T.overfit_batch(Tiny(pool=False), x, y, head_name="fc", steps=200, lr_backbone=1e-2,
                          lr_head=1e-2, amp=False, device="cpu")
    assert out["loss"].iloc[-1] < 0.1 and out["acc"].iloc[-1] == 1.0
    assert out["loss"].iloc[-1] < out["loss"].iloc[0] / 5
    assert out.attrs["eval_acc"] == 1.0  # também em modo de avaliação (BN acumulada, sem dropout)


def test_fit_end_to_end_and_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    tr, va = loaders()
    s = T.fit(model, tr, va, cfg(), tmp_path, head_name="fc", device="cpu", log=None)
    h = pd.read_csv(tmp_path / "history.csv")
    assert list(h["stage"].iloc[:2]) == ["head", "full"]
    assert (h.loc[h["stage"] == "head", "lr_backbone"] == 0).all()
    assert s["best"]["val_auc"] > 0.9 and s["best"]["epoch"] in h["epoch"].tolist()
    assert h.loc[h["improved"], "epoch"].max() == s["best"]["epoch"]
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["config"]["arch"] == "tiny"
    # o modelo devolvido tem os pesos da melhor época e reproduz as predições salvas
    preds = pd.read_csv(tmp_path / "val_preds.csv")
    logits, _ = T.predict(model, va, torch.device("cpu"), amp=False)
    assert np.allclose(logits[:, 1] - logits[:, 0], preds["margin"], atol=1e-6)


def test_head_stage_does_not_touch_backbone(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    before = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("fc")}
    tr, va = loaders()
    T.fit(model, tr, va, cfg(head_epochs=3, max_epochs=3), tmp_path, head_name="fc",
          device="cpu", log=None)
    after = model.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in before.items())


def test_linear_probe_never_unfreezes(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    tr, va = loaders()
    T.fit(model, tr, va, cfg(finetune=False, max_epochs=3, patience=10), tmp_path,
          head_name="fc", device="cpu", log=None)
    h = pd.read_csv(tmp_path / "history.csv")
    assert (h["stage"] == "head").all() and len(h) == 3
    assert (h["lr_backbone"] == 0.0).all()


def test_linear_probe_early_stopping(tmp_path):
    # mesma regra do protocolo completo: interrupção só após `head_epochs` épocas
    torch.manual_seed(0)
    model = Tiny()
    model.features[1].momentum = 0.0
    tr, va = loaders()
    s = T.fit(model, tr, va, cfg(finetune=False, lr_head=0.0, head_epochs=3, max_epochs=20,
                                 patience=1), tmp_path, head_name="fc", device="cpu", log=None)
    assert s["stopped_early"] and s["epochs_run"] == 4 and s["best"]["epoch"] == 1


def test_early_stopping_stops(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    model.features[1].momentum = 0.0  # BN não acumula: predições idênticas em todas as épocas
    tr, va = loaders()
    # taxa zero: a validação nunca melhora depois da época 1 e o treino para após `patience`
    s = T.fit(model, tr, va, cfg(lr_head=0.0, lr_backbone=0.0, head_epochs=1, max_epochs=20,
                                 patience=2), tmp_path, head_name="fc", device="cpu", log=None)
    assert s["stopped_early"] and s["epochs_run"] == 3 and s["best"]["epoch"] == 1


def test_fit_is_reproducible(tmp_path):
    runs = []
    for k in range(2):
        torch.manual_seed(0)
        model = Tiny()
        tr, va = loaders(seed=0)
        T.fit(model, tr, va, cfg(), tmp_path / str(k), head_name="fc", device="cpu", log=None)
        runs.append(pd.read_csv(tmp_path / str(k) / "history.csv"))
    cols = ["train_loss", "val_loss", "val_auc"]
    assert np.array_equal(runs[0][cols].to_numpy(), runs[1][cols].to_numpy())


@pytest.mark.parametrize("arch", sorted(M.ARCHS))
def test_build_model_heads(arch):
    model = M.build_model(arch, pretrained=False)
    head = getattr(model, M.HEAD_NAME[arch])
    assert isinstance(head[0], nn.Dropout) and head[0].p == 0.3 and head[1].out_features == 2
    assert float(head[1].bias.detach().abs().sum() + head[1].weight.detach().abs().sum()) == 0.0
    model.eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).shape == (2, 2)
    backbone, hp = M.split_parameters(model, M.HEAD_NAME[arch])
    assert len(hp) == 2 and sum(p.numel() for p in backbone + hp) == M.count_parameters(model)


def test_stratified_subset():
    y = np.array([0] * 300 + [1] * 700)
    idx = T.stratified_subset(y, 100, seed=1)
    assert len(idx) == 100 and y[idx].sum() == 70 and len(set(idx)) == 100
    assert np.array_equal(idx, T.stratified_subset(y, 100, seed=1))


def test_auc_uses_margin_not_saturated_proba():
    # margens grandes: em float32 a sigmoide vira 1,0 e empata; a AUC deve usar a ordem real
    margin = np.array([18.0, 24.0, 30.0], dtype=np.float32)
    assert (1 / (1 + np.exp(-margin)) == 1.0).all()  # o problema em float32
    p = T.margin_to_proba(margin)
    assert p.dtype == np.float64 and np.all(np.diff(p) > 0)

    class Const(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            m = x[:, 0, 0, 0] * 100.0  # margens de 0 a 100: satura até em float64 acima de ~37
            return torch.stack([torch.zeros_like(m), m], 1) + self.w

    x = torch.linspace(0.2, 1.0, 8).view(8, 1, 1, 1).expand(8, 3, 2, 2).contiguous()
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)
    out = T.evaluate(Const(), loader, torch.device("cpu"), amp=False)
    from sklearn.metrics import roc_auc_score
    assert out["metrics"]["auc"] == roc_auc_score(y.numpy(), x[:, 0, 0, 0].numpy())
