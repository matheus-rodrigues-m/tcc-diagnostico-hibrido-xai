"""Etapa 6.3: orquestradores de treino da Fase 5 sem GPU.

O treino (`fit`) é trocado por uma versão falsa que só grava os arquivos de saída. Isso testa o que
os orquestradores garantem e que nenhum teste cobria:
- **retomada:** execuções completas são puladas (o projeto foi interrompido com Ctrl+C várias
  vezes); `force` refaz; na 5.3, as execuções equivalentes da ablação são copiadas;
- **encanamento dos dados:** quem entra no treino e na validação, e se as predições de validação
  gravadas ficam alinhadas aos identificadores certos (paciente, imagem) — base da temperatura e
  dos limiares congelados.
Os testes de encanamento usam as tabelas reais (puladas se os dados locais não existirem).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tcc_diag.vision import ablation as AB
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import adult as AD
from tcc_diag.vision import experiment as E
from tcc_diag.vision import external as X
from tcc_diag.vision import remediation as R
from tcc_diag.vision import train as TR
from tcc_diag.vision import vindr_adapt as VA


class FakeTraining:
    """Substitui `fit`/`run_kermany`: grava run.json, val_preds.csv e (opcional) post.json."""

    def __init__(self):
        self.calls: list[dict] = []

    def _write(self, cfg, out_dir, y):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"y": y, "margin": np.linspace(-1, 1, len(y)), "proba": 0.5}).to_csv(
            out_dir / "val_preds.csv", index_label="i")
        (out_dir / "run.json").write_text(json.dumps({"config": cfg.to_dict()}), encoding="utf-8")
        return {"best": {"epoch": 1, "val_auc": 0.5}, "total_s": 60.0}

    def fit(self, model, train_loader, val_loader, cfg, out_dir, *, train_eval_loader=None,
            class_weight=None, log=None, **_):
        y = np.asarray(val_loader.dataset.labels)
        self.calls.append({"dir": Path(out_dir).name, "n_train": len(train_loader.dataset),
                           "n_val": len(y), "n_eval": len(train_eval_loader.dataset),
                           "cw": class_weight, "cfg": cfg})
        return self._write(cfg, out_dir, y)

    def run_kermany(self, cfg, out_dir, *, log=None, **_):
        self.calls.append({"dir": Path(out_dir).name, "cfg": cfg})
        return torch.nn.Linear(1, 1), self._write(cfg, out_dir, np.array([0, 1]))

    @staticmethod
    def post_evaluate(d, cfg, device="cuda"):
        post = {"rsna_auc": 0.5}
        (Path(d) / "post.json").write_text(json.dumps(post), encoding="utf-8")
        return post


def tiny_model(*a, **k):
    return torch.nn.Linear(1, 1)


@pytest.fixture
def fake(monkeypatch):
    f = FakeTraining()
    for mod in (AB, E, R):
        monkeypatch.setattr(mod, "run_kermany", f.run_kermany)
    monkeypatch.setattr(AB, "post_evaluate", f.post_evaluate)
    for mod in (A, AD, X, VA, TR):
        monkeypatch.setattr(mod, "fit", f.fit)
    for mod in (A, AD, VA, TR):
        monkeypatch.setattr(mod, "build_model", tiny_model)
    return f


def _no_log(*_):
    pass


# ------------------------------------------------------------------ retomada


def test_ablation_run_all_resumes(fake, tmp_path):
    done = AB.run_all(root=tmp_path, log=_no_log)
    n = len(AB.grid())
    assert len(done) == n and len(fake.calls) == n
    assert AB.run_all(root=tmp_path, log=_no_log) == done and len(fake.calls) == n  # nada refeito
    AB.run_all(root=tmp_path, force=True, log=_no_log)
    assert len(fake.calls) == 2 * n


def test_main_run_all_copies_equivalent_ablation_runs(fake, tmp_path, monkeypatch):
    win = E.winner()
    src = tmp_path / "ablacao" / "ft_raw_s42"
    fake._write(E.make_config("efficientnet_b0", 42, win=win), src, np.array([0, 1]))
    fake.post_evaluate(src, None)
    monkeypatch.setattr(E, "ablation_source",
                        lambda arch, seed, win: src if (arch, seed) == ("efficientnet_b0", 42)
                        else None)
    root = tmp_path / "principal"
    out = E.run_all(root=root, log=_no_log)
    origins = {(o["arch"], o["seed"]): o["origin"] for o in out}
    assert origins[("efficientnet_b0", 42)].startswith("copiada de ft_raw_s42")
    assert sum(v == "treinada na 5.3" for v in origins.values()) == len(E.grid()) - 1
    assert len(fake.calls) == len(E.grid()) - 1
    again = E.run_all(root=root, log=_no_log)
    assert len(fake.calls) == len(E.grid()) - 1  # retomada: nada refeito
    assert all(o["origin"] == origins[(o["arch"], o["seed"])] for o in again)


def test_remediation_run_all_resumes(fake, tmp_path):
    st = dataclasses.replace(R.C, run_root=tmp_path)
    out = R.run_all(st, log=_no_log)
    assert out == R.grid(st) and len(fake.calls) == len(R.grid(st))
    R.run_all(st, log=_no_log)
    assert len(fake.calls) == len(R.grid(st))
    cfg = fake.calls[0]["cfg"]
    assert (cfg.aspect_aug, cfg.band_p) == (R.C.arm_config[cfg_arm(fake)]["aspect_aug"],
                                           R.C.arm_config[cfg_arm(fake)]["band_p"])


def cfg_arm(fake) -> str:
    return fake.calls[0]["dir"].rsplit("_s", 1)[0]


def test_stage_files_and_labels():
    assert R.B.criteria_file.name == "11b_criterios.json" and R.C.prefix == "11c"
    assert R.C.test_preds.name == "11c_teste_predicoes.csv"
    assert R.C.label("base") == "sem correção (5.3)"
    assert R.C.gates[-1] == "C6"
    with pytest.raises(ValueError):
        R.make_config(R.C, "inexistente", 42)
    p = R.test_protocol(R.C, "aleatoria")
    assert p["modelo_principal"] == "ens_efficientnet_b0_aleatoria"


@pytest.mark.parametrize("module,runner", [(A, "run_arm"), (AD, "run_seed"), (VA, "run_arm")])
def test_run_all_resume_with_fake_runner(fake, tmp_path, monkeypatch, module, runner):
    monkeypatch.setattr(module, "RUN_ROOT", tmp_path)
    calls = []

    def fake_runner(*args, log=None, **kw):
        cfg = module.make_config(*args, **kw)
        calls.append(cfg)
        d = module.run_dir(*args, **kw)
        s = fake._write(cfg, d, np.array([0, 1]))
        (d / "post.json").write_text("{}", encoding="utf-8")
        return s

    monkeypatch.setattr(module, runner, fake_runner)
    first = module.run_all(log=_no_log)
    assert len(calls) == len(first) > 0
    module.run_all(log=_no_log)
    assert len(calls) == len(first)  # retomada
    module.run_all(force=True, log=_no_log)
    assert len(calls) == 2 * len(first)


def test_external_run_all_ft_resumes(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(X, "ft_dir", lambda arch, init, seed: tmp_path / f"{arch}_{init}_s{seed}")
    calls = []

    def fake_ft(cfg, d, *, log=None, **_):
        calls.append(cfg)
        s = fake._write(cfg, d, np.array([0, 1]))
        (Path(d) / "post.json").write_text("{}", encoding="utf-8")
        return s

    monkeypatch.setattr(X, "run_finetune", fake_ft)
    out = X.run_all_ft(log=_no_log)
    assert len(out) == len(X.ft_grid()) == len(calls)
    X.run_all_ft(log=_no_log)
    assert len(calls) == len(X.ft_grid())


# ------------------------------------------------------------------ encanamento com dados reais


def _need(fn):
    try:
        return fn()
    except (FileNotFoundError, KeyError) as e:  # dados locais ausentes
        pytest.skip(f"dados locais ausentes: {e}")


def test_run_kermany_wires_datasets(fake, tmp_path):
    K = _need(lambda: A.ab_table())
    cfg = E.make_config("efficientnet_b0", 42)
    _, s = TR.run_kermany(cfg, tmp_path / "k", log=_no_log)
    c = fake.calls[-1]
    split = K[cfg.split_col] if cfg.split_col in K else None
    assert s["train_eval_n"] == c["n_eval"] == 1000
    assert c["cw"] is not None and c["n_val"] > 0
    if split is not None:
        assert c["n_train"] == int((split == "train").sum())


def test_adaptation_run_arm_uses_ab_split(fake, tmp_path, monkeypatch):
    K = _need(lambda: A.ab_table())
    monkeypatch.setattr(A, "RUN_ROOT", tmp_path)
    A.run_arm("coorte_54c", 42, log=_no_log)
    c = fake.calls[-1]
    assert c["n_train"] == int((K[A.SPLIT_COL] == "train").sum())
    assert c["n_val"] == int((K[A.SPLIT_COL] == "val").sum())
    assert c["cfg"].aspect_aug == "aleatoria" and c["cfg"].band_p > 0  # augmentation da 5.4c
    # B (teste da etapa) nunca entra no treino nem na validação
    assert not (K["ab_part"] == "B").to_numpy()[(K[A.SPLIT_COL] != "test").to_numpy()].any()


def test_adult_run_seed_aligns_val_predictions(fake, tmp_path, monkeypatch):
    P = _need(lambda: AD.parts())
    monkeypatch.setattr(AD, "RUN_ROOT", tmp_path)
    AD.run_seed(42, log=_no_log)
    vp = pd.read_csv(AD.run_dir(42) / "val_preds.csv")
    va = P["val"]
    assert vp["patientId"].tolist() == va["patientId"].tolist()
    assert vp["view"].tolist() == va["view"].tolist()
    assert np.array_equal(vp["y"], va["y"])
    assert json.loads((AD.run_dir(42) / "post.json").read_text())["init"] == "imagenet"
    # pacientes reais do NIH: nenhum em treino e validação ao mesmo tempo
    assert not set(P["train"]["nih_patient"]) & set(va["nih_patient"])


def test_vindr_run_arm_aligns_val_predictions(fake, tmp_path, monkeypatch):
    P = _need(lambda: VA.parts("kermany_vindr"))
    monkeypatch.setattr(VA, "RUN_ROOT", tmp_path)
    VA.run_arm("kermany_vindr", 42, log=_no_log)
    vp = pd.read_csv(VA.run_dir("kermany_vindr", 42) / "val_preds.csv")
    assert vp["image_id"].tolist() == P["val"]["image_id"].tolist()
    post = json.loads((VA.run_dir("kermany_vindr", 42) / "post.json").read_text())
    assert set(post["origens"]) == {"kermany", "vindr"} and post["n_val"] == len(P["val"])
    assert set(VA.parts("vindr")["train"]["origem"]) == {"vindr"}
    with pytest.raises(ValueError):
        VA.parts("outro")
    with pytest.raises(ValueError):
        VA.make_config("outro", 42)


def test_external_run_finetune_aligns_val_predictions(fake, tmp_path, monkeypatch):
    parts = _need(lambda: X.rsna_parts())
    monkeypatch.setattr(X, "initial_model", lambda cfg: torch.nn.Linear(1, 1))
    cfg = X.ft_config("efficientnet_b0", "imagenet", 42)
    X.run_finetune(cfg, tmp_path / "ft", log=_no_log)
    vp = pd.read_csv(tmp_path / "ft" / "val_preds.csv")
    assert vp["patientId"].tolist() == parts["val"]["patientId"].tolist()
    assert json.loads((tmp_path / "ft" / "post.json").read_text())["init"] == "imagenet"


def test_external_initial_model_checks_checkpoint():
    d = E.run_dir("efficientnet_b0", 42)
    if not (d / "best.pt").is_file():
        pytest.skip("checkpoint da 5.3 ausente")
    m = X.initial_model(X.ft_config("efficientnet_b0", "kermany", 42))
    ref, _ = TR.load_checkpoint(d / "best.pt", "cpu")
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(),
                                                 ref.state_dict().values(), strict=True))
    assert isinstance(X.initial_model(X.ft_config("efficientnet_b0", "imagenet", 42)),
                      torch.nn.Module)
