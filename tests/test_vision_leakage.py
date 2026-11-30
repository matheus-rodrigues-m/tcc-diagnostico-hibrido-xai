"""Testes da replicação do vazamento nas imagens (etapa 5.7)."""

import numpy as np
import pandas as pd
import pytest
import torch

from tcc_diag.vision import data as D
from tcc_diag.vision import leakage as L

HAS_SPLITS = (D.SPLITS_DIR / "kermany_splits.csv").is_file()


@pytest.mark.skipif(not HAS_SPLITS, reason="divisões do Kermany ausentes")
def test_variant_tables():
    T = L.variant_table("por_imagem")
    assert T["leaky_split"].value_counts().to_dict() == {"train": 4485, "val": 747, "test": 624}
    S = L.variant_table("selecao_teste")
    assert (S.loc[S["split"] == "test", "sel_split"] == "val").all()
    assert (S.loc[S["split"] == "train", "sel_split"] == "train").all()
    A = L.variant_table("aug_antes")
    n_norm = int((A["copia"] == 0).sum() - A.loc[A["copia"] == 0, "y"].sum())
    assert len(A) == 5856 + L.N_COPIES * n_norm
    assert set(A.loc[A["copia"] > 0, "y"]) == {0}  # só normais são copiadas
    # cópias da mesma radiografia caem em partes diferentes (é o vazamento)
    te, tr = A[A["aug_split"] == "test"], A[A["aug_split"] == "train"]
    assert te["relpath"].isin(set(tr["relpath"])).mean() > 0.3
    with pytest.raises(ValueError):
        L.variant_table("outra")


def test_clean_mask_excludes_patient_and_copies():
    T = pd.DataFrame({"patient_key": ["a", "a", "b", "c", "d"],
                      "relpath": ["1", "2", "3", "4", "4"],
                      "s": ["train", "test", "test", "train", "test"]})
    # teste: "2" (paciente a no treino), "3" (limpo), "4" (cópia do arquivo do treino)
    assert L.clean_mask(T, "s").tolist() == [False, True, False]


def test_copy_dataset_fixed_augmentation(tmp_path):
    from tcc_diag.vision.preprocess import write_png
    rng = np.random.default_rng(0)
    write_png(tmp_path / "a.png", rng.integers(0, 255, (256, 256)).astype(np.uint8))
    ds = L.CopyDataset(["a.png"] * 3, [0, 0, 0], [0, 1, 2], cache_dir=tmp_path)
    x0, x1, x2 = ds[0][0], ds[1][0], ds[2][0]
    torch.manual_seed(123)
    assert torch.equal(ds[1][0], x1)  # cópia fixa: não depende do gerador global
    assert not torch.equal(x0, x1) and not torch.equal(x1, x2)
    assert x0.shape == (3, 224, 224)


def test_configs_are_distinct_and_grid():
    win = {"contrast": "raw", "finetune": True}
    cfgs = {v: L.make_config(v, 42, win=win) for v in L.VARIANTS}
    assert {c.split_col for c in cfgs.values()} == {"leaky_split", "sel_split", "aug_split"}
    assert len(L.grid()) == 9
    with pytest.raises(ValueError):
        L.make_config("correto", 42, win=win)


@pytest.mark.skipif(not HAS_SPLITS, reason="divisões do Kermany ausentes")
def test_mixed_patient_control():
    from tcc_diag.vision.splits import patient_overlap
    T = L.variant_table("misturado_paciente")
    sizes = T["mix_split"].value_counts()
    assert sizes.sum() == 5856 and 600 < sizes["test"] < 700 and 700 < sizes["val"] < 800
    # sem vazamento: nenhum paciente nem duplicata atravessa as partes
    assert patient_overlap(T, "mix_split") == 0.0
    tr = set(T.loc[T["mix_split"] == "train", "group"])
    assert not T.loc[T["mix_split"] == "test", "group"].isin(tr).any()
    # mistura das coortes: o teste oficial está nas três partes
    assert set(T.loc[T["split"] == "test", "mix_split"]) == {"train", "val", "test"}
    assert L.make_config("misturado_paciente", 42, win={"contrast": "raw", "finetune": True}
                         ).split_col == "mix_split"
    assert len(L.grid(L.CONTROLS)) == 3
