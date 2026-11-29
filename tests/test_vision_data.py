"""Fase 4 — leitura, pré-processamento e divisões das radiografias."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tcc_diag.vision import io as V
from tcc_diag.vision import preprocess as P
from tcc_diag.vision import splits as SP

# ------------------------------------------------------------------ leitura


def test_read_kermany_converts_rgb_to_gray(tmp_path):
    g = (np.arange(64 * 48) % 256).astype(np.uint8).reshape(48, 64)
    Image.fromarray(np.stack([g, g, g], axis=-1)).save(tmp_path / "rgb.png")
    out = V.read_kermany(tmp_path / "rgb.png")
    assert out.dtype == np.uint8 and out.shape == (48, 64)
    np.testing.assert_array_equal(out, g)  # RGB com canais iguais vira cinza sem perda
    assert V.kermany_raw_info(tmp_path / "rgb.png")["rgb_equal_channels"] is True


def test_image_stats():
    img = np.zeros((100, 100), np.uint8)
    img[20:80, 20:80] = 200
    s = V.image_stats(img)
    assert s["dark_borders"] == 4 and s["p_black"] == pytest.approx(1 - 0.36)
    assert s["mean"] == pytest.approx(200 * 0.36)


# ------------------------------------------------------------------ pré-processamento


@pytest.fixture(scope="module")
def xray_like():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:600, 0:900]
    img = 120 + 60 * np.sin(x / 70) * np.cos(y / 90) + rng.normal(0, 8, (600, 900))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_resize_is_deterministic_uint8_square(xray_like):
    a, b = P.resize_square(xray_like), P.resize_square(xray_like)
    assert a.shape == (256, 256) and a.dtype == np.uint8
    np.testing.assert_array_equal(a, b)
    assert abs(float(a.mean()) - float(xray_like.mean())) < 1.0  # média por área preserva o brilho


def test_area_resize_removes_high_frequency_noise(xray_like):
    small = P.resize_square(xray_like)
    nearest = np.asarray(Image.fromarray(xray_like).resize((256, 256), Image.NEAREST))
    assert P.texture_features(small)["hf_mad"] < P.texture_features(nearest)["hf_mad"]


@pytest.mark.parametrize("mode", P.CONTRAST_MODES)
def test_contrast_modes(xray_like, mode):
    img = P.resize_square(xray_like)
    out = P.apply_contrast(img, mode)
    assert out.shape == img.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(out, P.apply_contrast(img, mode))  # determinístico
    if mode == "raw":
        np.testing.assert_array_equal(out, img)
    else:
        assert out.std() >= img.std() * 0.99  # realce não reduz o contraste global


def test_he_flattens_histogram_and_clahe_clip_orders_contrast(xray_like):
    img = P.resize_square(xray_like)
    he = P.apply_contrast(img, "he")
    assert he.min() <= 5 and he.max() >= 250
    stds = [P.apply_contrast(img, f"clahe{c}").std() for c in (1, 2, 3)]
    assert stds[0] <= stds[1] <= stds[2]  # clip maior = mais contraste local
    with pytest.raises(ValueError):
        P.apply_contrast(img, "gamma")


# ------------------------------------------------------------------ divisões


def test_group_ids_union_is_transitive():
    a = pd.Series(["p1", "p1", "p2", "p3", "p4"])
    b = pd.Series(["h1", "h2", "h2", "h3", "h5"])
    g = SP.group_ids(5, [a, b], pairs=[(3, 4)])
    assert g[0] == g[1] == g[2]  # 0~1 pelo paciente, 1~2 pelo hash
    assert g[3] == g[4] and g[3] != g[0]


def _toy_kermany(n_pat=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        lab = "PNEUMONIA" if p % 3 else "NORMAL"
        sub = "normal" if lab == "NORMAL" else ("bacteria" if p % 2 else "virus")
        split = "test" if p >= 100 else ("val" if p == 99 else "train")
        for k in range(rng.integers(1, 4)):
            rows.append(
                {
                    "relpath": f"{split}/{lab}/{p}_{k}.jpeg",
                    "split": split,
                    "label": lab,
                    "patient_id": f"P{p}",
                    "subtype": sub,
                    "sha256": f"h{p}_{k}",
                }
            )
    df = pd.DataFrame(rows)
    df.loc[1, "sha256"] = df.loc[0, "sha256"]  # duplicata exata dentro do mesmo paciente
    return df


def test_kermany_splits_are_patient_disjoint_and_keep_official_test():
    inv = _toy_kermany()
    d = SP.kermany_splits(inv)
    assert len(d) == len(inv) and set(d["split"]) == {"train", "val", "test"}
    assert (d.loc[d["orig_split"] == "test", "split"] == "test").all()
    assert (d.loc[d["orig_split"] != "test", "split"] != "test").all()
    assert SP.patient_overlap(d, "split", "train", "val") == 0.0
    assert d.groupby("group")["split"].nunique().max() == 1
    assert d["leaky_split"].value_counts().to_dict() == d["split"].value_counts().to_dict()


def test_kermany_splits_reject_group_crossing_test():
    inv = _toy_kermany()
    t = inv.index[inv["split"] == "test"][0]
    inv.loc[t, "sha256"] = inv.loc[0, "sha256"]  # cópia de uma imagem de treino no teste
    with pytest.raises(ValueError):
        SP.kermany_splits(inv)


def test_rsna_splits_balance_view_in_finetuning_subset():
    rng = np.random.default_rng(1)
    n = 3000
    view = rng.choice(["AP", "PA"], n)
    names = ["Lung Opacity", "Normal", "No Lung Opacity / Not Normal"]
    cls = np.where(
        view == "AP",
        rng.choice(names, n, p=[0.5, 0.2, 0.3]),
        rng.choice(names, n, p=[0.1, 0.5, 0.4]),
    )
    inv = pd.DataFrame(
        {
            "patientId": [f"id{i}" for i in range(n)],
            "class": cls,
            "view": view,
            "phash": [f"h{i}" for i in range(n)],
        }
    )
    inv.loc[1, "phash"] = inv.loc[0, "phash"]
    d = SP.rsna_splits(inv)
    assert d.groupby("group")["split"].nunique().max() == 1
    frac = d["split"].value_counts(normalize=True)
    assert abs(frac["test"] - 0.3) < 0.02 and abs(frac["ft_val"] - 0.1) < 0.02
    b = d[d["ft_balanced"]]
    assert set(b["split"]) <= {"ft_train", "ft_val"} and b["primary_label"].notna().all()
    prev = b.groupby(["split", "view"])["primary_label"].mean()
    assert np.allclose(prev, 0.5)  # a incidência não informa o rótulo no subconjunto


# ------------------------------------------------------------------ artefatos da Fase 4


def test_split_files_are_reproducible_from_inventories():
    from tcc_diag.paths import INTERIM_DIR, SPLITS_DIR

    inv, near = INTERIM_DIR / "kermany_inventory.csv", INTERIM_DIR / "kermany_near_duplicates.csv"
    saved = SPLITS_DIR / "kermany_splits.csv"
    if not (inv.is_file() and near.is_file() and saved.is_file()):
        pytest.skip("inventários ou divisões ausentes")
    nd = pd.read_csv(near)
    k = SP.kermany_splits(pd.read_csv(inv), nd.loc[nd["dist"] == 0, ["i", "j"]])
    s = pd.read_csv(saved)
    assert (k["split"].to_numpy() == s["split"].to_numpy()).all()
    assert (k["leaky_split"].to_numpy() == s["leaky_split"].to_numpy()).all()
    r_saved = SPLITS_DIR / "rsna_splits.csv"
    if (INTERIM_DIR / "rsna_inventory.csv").is_file() and r_saved.is_file():
        r = SP.rsna_splits(pd.read_csv(INTERIM_DIR / "rsna_inventory.csv"))
        rs = pd.read_csv(r_saved)
        assert (r["split"].to_numpy() == rs["split"].to_numpy()).all()
        assert (r["ft_balanced"].to_numpy() == rs["ft_balanced"].to_numpy()).all()


@pytest.mark.parametrize(
    "name,n_dec",
    [
        ("07_inspecao_resumo.json", 4),
        ("07b_divisoes_resumo.json", 6),
        ("08_preprocessamento_resumo.json", 4),
        ("08b_dataloader_resumo.json", 4),
    ],
)
def test_phase4_notebook_summaries(name, n_dec):
    import json

    from tcc_diag.paths import METRICS_DIR

    path = METRICS_DIR / name
    if not path.is_file():
        pytest.skip(f"execute o notebook para gerar {name}")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert all(c["ok"] for c in s["checks"]) and len(s["decisions"]) == n_dec
