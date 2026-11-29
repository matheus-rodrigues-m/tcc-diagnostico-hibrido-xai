"""Testes da grade e da escolha de arquitetura do experimento principal (etapa 5.3)."""

import json

import numpy as np

from tcc_diag.vision import ablation as A
from tcc_diag.vision import experiment as E

WIN = {"strategy": "ft", "contrast": "raw", "finetune": True}


def test_grid_and_dirs():
    g = E.grid()
    assert len(g) == len(E.ARCHS) * len(E.SEEDS) == 9
    assert len({E.run_dir(**r).name for r in g}) == 9
    assert [r["arch"] for r in g[:3]] == list(E.ARCHS)  # semente por semente


def test_make_config_follows_winner():
    c = E.make_config("densenet121", 44, win=WIN)
    assert c.arch == "densenet121" and c.seed == 44 and c.contrast == "raw" and c.finetune
    lp = E.make_config("resnet50", 42, win={"contrast": "clahe1", "finetune": False})
    assert lp.contrast == "clahe1" and not lp.finetune


def test_winner_reads_summary(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"vencedor": WIN}), encoding="utf-8")
    assert E.winner(p) == WIN


def test_ablation_source_only_for_shared_runs():
    assert E.ablation_source("efficientnet_b0", 42, WIN) == A.run_dir("ft", "raw", 42)
    assert E.ablation_source("efficientnet_b0", 44, WIN) is None  # semente nova
    assert E.ablation_source("resnet50", 42, WIN) is None
    # a configuração copiada é a mesma que a 5.3 pediria
    assert E.make_config("efficientnet_b0", 43, win=WIN) == A.make_config("ft", "raw", 43)


def test_select_arch_prefers_fewest_parameters_when_equivalent():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    m = {"y": y}
    for s in E.SEEDS:
        base = 3.0 * y + rng.normal(size=len(y))
        m[("densenet121", s)] = base
        m[("efficientnet_b0", s)] = base + 1e-6 * rng.normal(size=len(y))  # praticamente igual
        m[("resnet50", s)] = 1.0 * y + rng.normal(size=len(y))  # claramente pior
    res = E.select_arch(m, n_boot=300).set_index("arch")
    assert list(res.index) == list(E.ARCHS)
    assert res.loc["efficientnet_b0", "chosen"] and not res.loc["resnet50", "equivalent"]
