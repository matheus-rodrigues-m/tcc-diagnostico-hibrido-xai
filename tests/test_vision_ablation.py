"""Testes da grade, da AUC vetorizada e da regra de escolha da ablação (etapa 5.2)."""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tcc_diag.vision import ablation as A
from tcc_diag.vision.preprocess import CONTRAST_MODES


def test_grid_covers_every_combination_once():
    g = A.grid()
    keys = {(r["strategy"], r["contrast"], r["seed"]) for r in g}
    assert len(g) == len(keys) == len(A.STRATEGIES) * len(CONTRAST_MODES) * len(A.SEEDS) == 20
    assert len({A.run_dir(**r).name for r in g}) == 20


def test_make_config():
    lp, ft = A.make_config("lp", "clahe2", 43), A.make_config("ft", "raw", 42)
    assert not lp.finetune and lp.contrast == "clahe2" and lp.seed == 43 and lp.arch == A.ARCH
    assert ft.finetune and ft.head_epochs == 3
    with pytest.raises(ValueError):
        A.make_config("xx", "raw", 42)


def test_is_done_requires_same_config(tmp_path):
    cfg = A.make_config("ft", "he", 42)
    assert not A.is_done(tmp_path, cfg)
    (tmp_path / "run.json").write_text(json.dumps({"config": cfg.to_dict()}), encoding="utf-8")
    assert not A.is_done(tmp_path, cfg)  # falta a avaliação posterior
    (tmp_path / "post.json").write_text("{}", encoding="utf-8")
    assert A.is_done(tmp_path, cfg)
    assert not A.is_done(tmp_path, A.make_config("ft", "he", 43))


def test_auc_rows_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (5, 60))
    s = np.round(rng.normal(size=(5, 60)) + y, 1)  # arredondado: muitos empates
    ref = [roc_auc_score(y[i], s[i]) for i in range(5)]
    assert np.allclose(A.auc_rows(y, s), ref)


def test_bootstrap_is_stratified():
    y = np.array([0] * 30 + [1] * 70)
    idx = A._boot_indices(y, 50, seed=1)
    assert idx.shape == (50, 100) and (y[idx].sum(axis=1) == 70).all()


def _margins(n=300, seed=0, gaps=None):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    out = {"y": y}
    for (st, c), sep in gaps.items():
        for s in A.SEEDS:
            out[(st, c, s)] = sep * y + rng.normal(size=n)
    return out


def test_select_prefers_simplest_equivalent():
    # rede inteira/raw e rede inteira/clahe3 praticamente iguais; linear probe claramente pior
    m = _margins(gaps={("lp", "raw"): 0.5, ("ft", "raw"): 3.0, ("ft", "clahe3"): 3.05})
    res = A.select_config(m, n_boot=500)
    by = res.set_index(["strategy", "contrast"])
    assert not by.loc[("lp", "raw"), "equivalent"]
    assert by.loc[("ft", "raw"), "equivalent"] and by.loc[("ft", "clahe3"), "equivalent"]
    assert by.loc[("ft", "raw"), "chosen"] and res["chosen"].sum() == 1
    assert (res["delta"] >= 0).all() and res["best"].sum() == 1


def test_select_keeps_clear_winner_and_candidates_filter():
    m = _margins(gaps={("lp", "raw"): 0.5, ("ft", "he"): 3.0})
    res = A.select_config(m, n_boot=500)
    assert res.loc[res["chosen"], "contrast"].item() == "he"
    only_lp = A.select_config(m, n_boot=200, candidates=[("lp", "raw")])
    assert len(only_lp) == 1 and only_lp["chosen"].item()


def test_equivalence_is_monotonic():
    # se c é equivalente à melhor, toda configuração com pontuação maior que c também é
    rng = np.random.default_rng(3)
    seps = rng.uniform(2.6, 3.0, len(A.SIMPLICITY))
    gaps = dict(zip(A.SIMPLICITY, seps, strict=True))
    res = A.select_config(_margins(seed=3, gaps=gaps), n_boot=300).sort_values("score")
    eq = res["equivalent"].to_numpy()
    assert eq.any() and not eq[np.argmax(eq):].tolist().count(False)
