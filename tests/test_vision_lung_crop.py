"""Recorte do campo pulmonar (Fase 5C.2c)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torchxrayvision as xrv

from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import lung_crop as LC
from tcc_diag.vision.data import XrayDataset
from tcc_diag.vision.preprocess import write_png


def _logits(h=100, w=100):
    """Pulmão direito do paciente à esquerda da imagem, esquerdo à direita, mais um borrão."""
    lg = -np.ones((2, h, w), np.float32)
    lg[0, 20:80, 10:40] = 1   # direito: 60×30 = 18%
    lg[0, 2:4, 90:92] = 1     # borrão pequeno no canal do direito (deve ser ignorado)
    lg[1, 25:75, 60:90] = 1   # esquerdo: 50×30 = 15%
    return lg


def test_lung_stats_uses_the_largest_component_of_each_lung():
    s = LC.lung_stats(_logits())
    assert s["area_dir"] == pytest.approx(0.18) and s["area_esq"] == pytest.approx(0.15)
    assert (s["x0_dir"], s["y0_dir"], s["x1_dir"], s["y1_dir"]) == (0.10, 0.20, 0.40, 0.80)
    assert s["cx_dir"] < s["cx_esq"]
    assert LC.plausible(s)


def test_plausibility_rules():
    base = LC.lung_stats(_logits())
    assert LC.plausible(base)
    assert not LC.plausible(base | {"area_esq": 0.01})                    # falta um pulmão
    assert not LC.plausible(base | {"cx_dir": 0.8, "cx_esq": 0.2})        # lados trocados
    assert not LC.plausible(base | {"area_dir": 0.04, "area_esq": 0.04})  # área < 10%
    assert not LC.plausible(base | {"area_dir": 0.40, "area_esq": 0.35})  # área > 70%
    empty = LC.lung_stats(-np.ones((2, 50, 50), np.float32))
    assert empty["area_dir"] == 0 and not LC.plausible(empty)
    df = pd.DataFrame([base, empty])
    assert LC.plausible(df).tolist() == [True, False]


def test_crop_box_is_a_square_inside_the_image_that_contains_both_lungs():
    s = LC.lung_stats(_logits())
    x0, y0, side = LC.crop_box(s, 256)
    assert 0 <= x0 and 0 <= y0 and x0 + side <= 256 and y0 + side <= 256
    # caixa dos dois pulmões: x 0,10–0,90, y 0,20–0,80 → largura 0,8 × 1,2 = 0,96
    assert side == round(0.96 * 256)
    assert x0 <= 0.10 * 256 and x0 + side >= 0.90 * 256
    assert y0 <= 0.20 * 256 and y0 + side >= 0.80 * 256
    # pulmões encostados na borda: o quadrado é deslocado para dentro, sem sair da imagem
    edge = s | {"x0_dir": 0.0, "x1_esq": 0.5, "y0_dir": 0.0, "y0_esq": 0.0, "y1_dir": 0.4,
                "y1_esq": 0.4}
    x0, y0, side = LC.crop_box(edge, 256)
    assert (x0, y0) == (0, 0) and side == round(0.6 * 256)
    big = s | {"x0_dir": 0.0, "x1_esq": 1.0}
    assert LC.crop_box(big, 256) == (0, 0, 256)


def test_failed_images_are_kept_whole():
    s = LC.lung_stats(_logits())
    df = pd.DataFrame([s, s | {"area_esq": 0.0}])
    b = LC.boxes_for(df)
    x0, y0, sd = LC.crop_box(s, 256)
    assert b[1].tolist() == [0, 0, 256, 256] and b[0].tolist() == [x0, y0, sd, sd]
    j = LC.boxes_for(df, mode="justo")
    assert j[1].tolist() == [0, 0, 256, 256] and j[0].tolist() == list(LC.tight_box(s, 256))
    with pytest.raises(ValueError):
        LC.boxes_for(df, mode="outro")


def test_tight_box_keeps_both_lungs_with_margin_inside_the_image():
    s = LC.lung_stats(_logits())
    # caixa: x 0,10–0,90 (margem 0,08), y 0,20–0,80 (margem 0,06)
    assert LC.tight_box(s, 100) == (2, 14, 96, 72)
    edge = s | {"x0_dir": 0.0, "y0_dir": 0.0, "x1_esq": 1.0, "y1_dir": 1.0}
    assert LC.tight_box(edge, 256) == (0, 0, 256, 256)
    assert LC.CANDIDATES_CROP == ("L", "Lc", "Lj")
    assert LC.ADDENDUM["ordem"].startswith(" < ".join(LC.CANDIDATES_CROP))


def test_crop_dataset_with_the_whole_image_matches_the_project_loader(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (256, 256)).astype(np.uint8)
    write_png(tmp_path / "a.png", img)
    ref, _ = XrayDataset(["a.png"], [1], cache_dir=tmp_path)[0]
    out, y = LC.CropDataset(["a.png"], [1], [[0, 0, 256, 256]], cache_dir=tmp_path)[0]
    assert y == 1 and out.shape == (3, 224, 224)
    torch.testing.assert_close(out, ref)
    crop, _ = LC.CropDataset(["a.png"], [0], [[32, 16, 128, 64]], cache_dir=tmp_path)[0]
    assert crop.shape == (3, 224, 224) and not torch.allclose(crop, ref)
    with pytest.raises(ValueError):
        LC.CropDataset(["a.png"], [0, 1], [[0, 0, 256, 256]])


def test_segmenter_channels_and_criteria_are_consistent():
    targets = xrv.baseline_models.chestx_det.PSPNet.targets
    ch = LC.lung_channels(targets)
    assert [targets[i] for i in ch] == ["Right Lung", "Left Lung"]
    assert LC.CRITERIA["ordem"] == " < ".join(LC.CANDIDATES_CROP[:2])  # pré-registro original
    assert LC.SEG_SHA256 in LC.CRITERIA["segmentacao"]
    assert LC.CANDIDATES_CROP[0] == "L"  # sem recorte é o mais simples


@pytest.mark.skipif(not (CP.CACHE_DIR / LC.SEG_FILE).exists(), reason="PSPNet não baixado")
def test_segmenter_hash_is_checked(monkeypatch):
    assert CP.sha256(CP.CACHE_DIR / LC.SEG_FILE) == LC.SEG_SHA256
    monkeypatch.setattr(LC, "SEG_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256"):
        LC.load_segmenter()
