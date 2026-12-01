"""Etapa 5.9e: divisão do treino do VinDr, regra de escolha, substituição e duplicatas pHash."""

import numpy as np
import pandas as pd
import pytest

from tcc_diag.vision import vindr_adapt as VA


def _labels(n_pos=60, n_neg=340, n_other=50):
    y = [1.0] * n_pos + [0.0] * n_neg + [np.nan] * n_other
    return pd.DataFrame({"image_id": [f"i{k}" for k in range(len(y))], "y": y,
                         "group": ["pneumonia"] * n_pos + ["sem_achados"] * n_neg
                                  + ["bronquite"] * n_other})


def test_split_train_only_task_stratified_deterministic():
    L = VA.split_train(_labels())
    assert (L.loc[L["y"].isna(), "part"] == "fora").all()
    task = L[L["y"].notna()]
    assert set(task["part"]) == {"treino", "validacao"}
    val = task[task["part"] == "validacao"]
    assert abs(len(val) / len(task) - VA.VAL_FRAC) < 0.02
    assert abs(val["y"].mean() - task["y"].mean()) < 0.02  # estratificado
    assert VA.split_train(_labels())["part"].equals(L["part"])  # determinístico


def test_choose_rule():
    assert VA.choose({"vindr": 0.90, "kermany_vindr": 0.80}) == "vindr"
    assert VA.choose({"vindr": 0.904, "kermany_vindr": 0.900}) == "kermany_vindr"  # empate
    assert VA.choose({"vindr": 0.80, "kermany_vindr": 0.90}) == "kermany_vindr"


def test_replaces_tool_needs_both():
    assert VA.replaces_tool("aprovado", 0.96)
    assert not VA.replaces_tool("aprovado", 0.94)
    assert not VA.replaces_tool("parcial", 0.99)


def test_cross_pairs_hamming():
    a = [0b0, 0b1111, 0xFFFF]
    b = [0b0, 0b0111_1111_1111]
    p = VA.cross_pairs(a, b, max_dist=4)
    assert set(map(tuple, p[["i", "j", "dist"]].to_numpy())) == {(0, 0, 0), (1, 0, 4)}


def test_dup_rule():
    assert not VA.dup_analysis_is_primary(53, 1073)  # 4,9%
    assert VA.dup_analysis_is_primary(54, 1073)  # 5,03%
    assert "5%" in VA.CRITERIA["duplicatas"]


def test_config_and_arms():
    cfg = VA.make_config("kermany_vindr", 42, win={"contrast": "raw", "finetune": True})
    assert cfg.aspect_aug == "aleatoria" and cfg.aspect_fill == "cobre" and cfg.band_p > 0
    assert cfg.dataset == "59e_kermany_vindr" and cfg.init == "imagenet"
    with pytest.raises(ValueError):
        VA.make_config("outro", 42, win={"contrast": "raw", "finetune": True})
    with pytest.raises(ValueError):
        VA.parts("outro")
    assert len(VA.grid()) == 6
    assert "0,90" in VA.CRITERIA["ponto_operacao"] and VA.SENS_TARGET == 0.90
