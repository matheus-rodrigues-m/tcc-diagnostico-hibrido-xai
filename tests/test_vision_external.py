"""Testes da validação externa no RSNA (etapa 5.6). Dados sintéticos; nenhum lê o teste do RSNA."""

import numpy as np
import pandas as pd
import pytest

from tcc_diag.vision import external as X
from tcc_diag.vision import gradcam as G
from tcc_diag.vision.ablation import is_done
from tcc_diag.vision.train import TrainConfig


def test_box_mask_scales_1024_to_224():
    bx = pd.DataFrame({"x": [0.0], "y": [512.0], "width": [512.0], "height": [256.0]})
    m = X.box_mask(bx)
    assert m.shape == (224, 224)
    assert m[112:168, :112].all() and m.sum() == 56 * 112
    two = pd.concat([bx, pd.DataFrame({"x": [800.0], "y": [0.0], "width": [100.0],
                                       "height": [100.0]})])
    assert X.box_mask(two).sum() > m.sum()  # união
    assert X.box_mask(bx.iloc[:0]).sum() == 0


def test_localization_metrics():
    masks = np.zeros((3, 224, 224), bool)
    masks[:, :50, :50] = True
    inside = np.zeros((224, 224))
    inside[10:20, 10:20] = 1.0
    outside = np.zeros((224, 224))
    outside[150:160, 150:160] = 1.0
    uniform = np.ones((224, 224))
    mass = np.stack([inside, outside, uniform])
    assert X.pointing_game(mass, masks).tolist()[:2] == [1.0, 0.0]
    e = X.box_energy(mass, masks)
    assert e[0] == pytest.approx(1.0) and e[1] == pytest.approx(0.0)
    assert e[2] == pytest.approx(2500 / 224**2)  # mapa uniforme = fração da área
    iou = X.box_iou(mass, masks)
    assert iou[0] == pytest.approx(100 / 2500) and iou[1] == 0.0
    assert iou[2] == pytest.approx(2500 / 224**2)  # uniforme: tudo acima do limiar


def test_ft_grid_and_configs():
    g = X.ft_grid()
    assert len(g) == 12 and sum(x["init"] == "imagenet" for x in g) == 3
    assert {x["arch"] for x in g if x["init"] == "imagenet"} == {X.REF}
    win = {"contrast": "raw", "finetune": True}
    cfg = X.ft_config("densenet121", "kermany", 43, win=win)
    assert (cfg.dataset, cfg.init, cfg.max_epochs, cfg.patience) == ("rsna", "kermany", 30, 7)
    with pytest.raises(ValueError):
        X.ft_config("resnet50", "rsna", 42, win=win)
    assert X.ft_dir("resnet50", "kermany", 42).name == "kermany_resnet50_s42"


def test_is_done_distinguishes_rsna_runs(tmp_path):
    import json
    cfg = TrainConfig(dataset="rsna", init="kermany")
    (tmp_path / "run.json").write_text(json.dumps({"config": cfg.to_dict()}), encoding="utf-8")
    (tmp_path / "post.json").write_text("{}", encoding="utf-8")
    assert is_done(tmp_path, cfg)
    assert not is_done(tmp_path, TrainConfig())
    assert not is_done(tmp_path, TrainConfig(dataset="rsna", init="imagenet"))


def test_ensemble_names_cover_all_models():
    ens = X.ensemble_names()
    cols = [c for v in ens.values() for c in v]
    assert len(cols) == len(set(cols)) == 9 + 12 + 12
    assert set(cols) == set(X.zero_shot_models()) | set(X.ft_models())
    assert "ens_efficientnet_b0" in ens and "ens_rsna_imagenet_efficientnet_b0" in ens


def test_gradcam_mass_metrics_compose():
    # um mapa 7 × 7 com pico numa célula, ampliado: o pico deve cair na caixa correspondente
    cam = np.zeros((1, 7, 7))
    cam[0, 1, 1] = 1.0
    up = G.upsample(G.to_mass(cam))
    masks = np.zeros((1, 224, 224), bool)
    masks[0, 32:64, 32:64] = True
    assert X.pointing_game(up, masks)[0] == 1.0
    assert X.box_energy(up, masks)[0] > 0.3
