"""Testes da etapa 5.9: integração RSNA ↔ NIH, adaptação à coorte e módulo adulto."""

import numpy as np
import pandas as pd
import pytest

from tcc_diag.vision import adaptation as A
from tcc_diag.vision import adult as AD
from tcc_diag.vision import data as D
from tcc_diag.vision import rsna_nih as N

HAS_V2 = N.SPLITS_V2.is_file()
HAS_K = (D.SPLITS_DIR / "kermany_splits.csv").is_file()


def test_nih_patient_and_labels():
    assert N.nih_patient(pd.Series(["00012773_000.png", "00000001_010.png"])).tolist() == [
        "00012773", "00000001"]
    calc = pd.DataFrame({"SOPInstanceUID": ["a", "a", "b", "c", "d", "d"],
                         "label": ["Lung Opacity", "Lung Opacity", "Normal",
                                   "No Lung Opacity / Not Normal", "Normal",
                                   "No Lung Opacity / Not Normal"]})
    lab = N.image_labels(calc).set_index("SOPInstanceUID")
    assert lab.loc["a", "class"] == "Lung Opacity" and lab.loc["a", "n_boxes"] == 2
    assert lab.loc["b", "class"] == "Normal" and lab.loc["b", "n_boxes"] == 0
    assert pd.isna(lab.loc["d", "class"])  # rótulos globais conflitantes


@pytest.mark.skipif(not HAS_V2, reason="divisão v2 do RSNA ausente")
def test_split_v2_patient_independent():
    S = pd.read_csv(N.SPLITS_V2)
    for a, b in (("treino", "teste_novo"), ("validacao", "teste_novo"), ("treino", "validacao")):
        assert N.patient_overlap(S, a, b) == 0.0
    t = S[S["split_v2"] == "teste_novo"]
    assert (t["origem"] == "novo").all() and len(t) == 3000
    # equilibrado: mesmo número de opacidades e normais em cada incidência, só adultos
    b = S[S["balanced_v2"]]
    assert b["adulto"].all()
    ct = b.groupby(["split_v2", "view"])["primary_label"].agg(["sum", "size"])
    assert (ct["sum"] * 2 == ct["size"]).all()


@pytest.mark.skipif(not HAS_K, reason="divisões do Kermany ausentes")
def test_ab_partition():
    K = A.ab_table()
    t = K[K["split"] == "test"]
    assert set(t["ab_part"]) == {"A", "A_val", "B"} and (K.loc[K["split"] != "test", "ab_part"]
                                                         == "dev").all()
    gb, ga = set(t.loc[t["ab_part"] == "B", "group"]), set(t.loc[t["ab_part"] != "B", "group"])
    assert not gb & ga  # nenhum paciente dos dois lados
    assert 0.4 < (t["ab_part"] == "B").mean() < 0.6
    assert (K.loc[K["ab_part"] == "B", A.SPLIT_COL] == "test").all()
    assert (K.loc[K["ab_part"] == "A_val", A.SPLIT_COL] == "val").all()


def test_sens_threshold():
    y = np.array([1] * 20 + [0] * 5)
    m = np.concatenate([np.arange(20.0), [-5, -4, -3, -2, 30]])
    t = A.sens_threshold(m, y, 0.95)
    assert np.mean(m[y == 1] >= t) >= 0.95 and t == 1.0  # 1 positivo (de 20) pode ficar abaixo


def test_configs():
    win = {"contrast": "raw", "finetune": True}
    c, c54 = A.make_config("coorte", 42, win=win), A.make_config("coorte_54c", 42, win=win)
    assert c.split_col == c54.split_col == A.SPLIT_COL
    assert c.aspect_aug == "none" and c54.aspect_aug == "aleatoria" and c54.band_p == 0.5
    assert len(A.grid()) == 6
    with pytest.raises(ValueError):
        A.make_config("referencia", 42, win=win)
    ca = AD.make_config(42, win=win)
    assert ca.init == "imagenet" and ca.dataset == "rsna_v2_adulto"


def test_auc_ap_pa_normals():
    y = np.array([0, 0, 0, 0, 1])
    v = np.array(["AP", "AP", "PA", "PA", "AP"])
    assert AD.auc_ap_pa_normals(np.array([3.0, 2, 1, 0, 9]), v, y) == 1.0
