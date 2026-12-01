"""Etapa 5.9d: leitura, rótulos, faixas de idade, caixas e regra de decisão do VinDr-PCXR."""

import numpy as np
import pandas as pd
import pytest

from tcc_diag.vision import vindr as VD


def test_parse_age_units():
    assert VD.parse_age("001Y") == 1
    assert VD.parse_age("006M") == pytest.approx(0.5)
    assert VD.parse_age("010D") == pytest.approx(10 / 365.25)
    for bad in ("", None, "Y", "12X", "abcY"):
        assert np.isnan(VD.parse_age(bad))


def test_to_uint8_window_and_monochrome1():
    a = np.array([[0, 25, 100, 200]], float)
    m2 = VD.to_uint8(a, lo=0, hi=100, monochrome1=False)
    m1 = VD.to_uint8(a, lo=0, hi=100, monochrome1=True)
    assert m2.dtype == np.uint8 and m2.tolist() == [[0, 64, 255, 255]]
    assert (m1.astype(int) + m2.astype(int) == 255).all()  # MONOCHROME1 = negativo


def test_label_table_groups(tmp_path):
    cols = ["No finding", "Bronchitis", "Brocho-pneumonia", "Other disease", "Bronchiolitis",
            "Pneumonia", "Pleuro-pneumonia"]
    rows = {"a": {"Pneumonia": 1}, "b": {"Brocho-pneumonia": 1, "Bronchitis": 1},
            "c": {"No finding": 1}, "d": {"Bronchiolitis": 1}, "e": {"Bronchitis": 1},
            "f": {"Other disease": 1}, "g": {}}
    df = pd.DataFrame([{"image_id": k, "rad_ID": "R1", **{c: float(v.get(c, 0)) for c in cols}}
                       for k, v in rows.items()])
    p = tmp_path / "lab.csv"
    df.to_csv(p, index=False)
    L = VD.label_table(p).set_index("image_id")
    assert L["group"].to_dict() == {"a": "pneumonia", "b": "pneumonia", "c": "sem_achados",
                                    "d": "bronquiolite", "e": "bronquite", "f": "outra",
                                    "g": "sem_rotulo"}
    assert L.loc[["a", "b"], "y"].eq(1).all() and L.loc["c", "y"] == 0
    assert L.loc[["d", "e", "f", "g"], "y"].isna().all()


def test_age_band_and_population():
    T = pd.DataFrame({"age": [0.5, 1, 5.5, 6, 17, 18, np.nan, 3],
                      "y": [1, 0, 1, 0, 1, 0, 1, np.nan]})
    assert VD.age_band(T["age"]).tolist() == ["<1", "1-5", "1-5", "6-17", "6-17", ">=18",
                                              "sem idade", "1-5"]
    assert VD.in_population(T).tolist() == [True] * 5 + [False, True, False]


def test_box_masks_scale_with_stretch():
    T = pd.DataFrame({"image_id": ["a", "b"], "rows": [200, 100], "cols": [100, 100]})
    ann = pd.DataFrame({"image_id": ["a", "a", "b"],
                        "class_name": ["Consolidation", "Cardiomegaly", "Consolidation"],
                        "x_min": [0, 0, np.nan], "y_min": [0, 0, np.nan],
                        "x_max": [50, 100, np.nan], "y_max": [100, 200, np.nan]})
    m = VD.box_masks(T, ann, size=10)
    assert m[0].sum() == 25 and m[0][:5, :5].all()  # metade de cada eixo; cardiomegalia ignorada
    assert not m[1].any()
    prior = VD.loo_prior(np.stack([m[0], m[0], ~m[0]]))
    assert prior[2][:5, :5].mean() == 1 and prior[0][:5, :5].mean() == 0.5


def test_verdict_rule():
    assert VD.verdict(0.92, 0.86, 0.71) == "aprovado"
    assert VD.verdict(0.92, 0.80, 0.90) == "parcial"
    assert VD.verdict(0.85, 0.99, 0.99) == "parcial"
    assert VD.verdict(0.79, 0.99, 0.99) == "reprovado"


def test_criteria_match_limits():
    c = VD.CRITERIA["criterios"]["aprovado"]
    assert "0,90" in c and "0,85" in c and "0,70" in c
    assert VD.PRINCIPAL == "coorte_54c" and VD.PRIMARY_WINDOW == "percentil"
