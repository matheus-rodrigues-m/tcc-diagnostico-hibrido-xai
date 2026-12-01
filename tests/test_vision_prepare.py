"""Etapa 6.1: caminho único da radiografia até o modelo (`vision/prepare.py`).

Testes sintéticos (sempre rodam) e de **paridade com o treino** (rodam se os dados locais
existirem): a imagem de 256 px gerada pelo caminho de uso tem de ser idêntica, bit a bit, à do
cache usado no treino, e o tensor tem de ser idêntico ao do `XrayDataset` de avaliação.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from tcc_diag.paths import KERMANY_RAW_DIR, PROCESSED_DIR, RSNA_RAW_DIR
from tcc_diag.vision import data as D
from tcc_diag.vision import prepare as PR
from tcc_diag.vision.preprocess import read_png, write_png

CACHE = PROCESSED_DIR / "xray_256"
N_SAMPLE = 60


def _img(h=300, w=400, seed=0):
    rng = np.random.default_rng(seed)
    base = np.linspace(0, 255, w)[None, :] * np.ones((h, 1))
    return np.clip(base + rng.normal(0, 20, (h, w)), 0, 255).astype(np.uint8)


def _png_bytes(a, mode="L"):
    buf = io.BytesIO()
    im = Image.fromarray(a)
    (im.convert(mode) if mode != "L" else im).save(buf, format="PNG")
    return buf.getvalue()


def _dicom_bytes(a, *, bits: int, mono1: bool = False, age: str = "005Y"):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.PatientAge, ds.PatientSex, ds.ViewPosition = "DX", age, "F", "PA"
    ds.Rows, ds.Columns = a.shape
    ds.SamplesPerPixel, ds.PixelRepresentation = 1, 0
    ds.PhotometricInterpretation = "MONOCHROME1" if mono1 else "MONOCHROME2"
    ds.BitsStored = bits
    ds.BitsAllocated = 8 if bits <= 8 else 16
    ds.HighBit = bits - 1
    ds.PixelData = a.astype(np.uint8 if bits <= 8 else np.uint16).tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


# ------------------------------------------------------------------ sintéticos


def test_png_and_rgb_jpeg_become_gray():
    a = _img()
    g, info = PR.read_image(_png_bytes(a))
    assert np.array_equal(g, a) and info.reader == "pil" and info.aspect == pytest.approx(400 / 300)
    buf = io.BytesIO()
    Image.fromarray(a).convert("RGB").save(buf, format="JPEG", quality=95)
    g2, _ = PR.read_image(buf.getvalue())
    assert g2.shape == a.shape and g2.dtype == np.uint8


def test_exif_orientation_applied():
    a = _img(300, 400)
    im = Image.fromarray(a)
    exif = im.getexif()
    exif[0x0112] = 6  # girar 90°
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes())
    g, info = PR.read_image(buf.getvalue())
    assert g.shape == (400, 300) and (info.height, info.width) == (400, 300)


def test_dicom_8bits_inverts_monochrome1():
    a = _img()
    g2, i2 = PR.read_image(_dicom_bytes(a, bits=8))
    g1, i1 = PR.read_image(_dicom_bytes(a, bits=8, mono1=True))
    assert np.array_equal(g2, a) and np.array_equal(g1, 255 - a)
    assert i2.reader == "dicom_8bits" and i2.fmt == "dicom"
    assert i2.dicom["age"] == 5 and i2.dicom["sex"] == "F" and i2.dicom["view"] == "PA"


def test_dicom_12bits_uses_percentile_window():
    a = (_img().astype(np.uint16) * 16)  # 12 bits
    g, info = PR.read_image(_dicom_bytes(a, bits=12))
    assert info.reader == "dicom_percentil" and g.dtype == np.uint8
    lo, hi = np.percentile(a.astype(float), (0.5, 99.5))
    exp = np.round(np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    assert np.array_equal(g, exp)
    g1, _ = PR.read_image(_dicom_bytes(a, bits=12, mono1=True))
    assert np.array_equal(g1, 255 - g)


def test_bytes_and_path_give_same(tmp_path):
    a = _img()
    p = tmp_path / "x.png"
    p.write_bytes(_png_bytes(a))
    assert np.array_equal(PR.read_image(p)[0], PR.read_image(p.read_bytes())[0])
    assert np.array_equal(PR.read_image(str(p))[0], a)


@pytest.mark.parametrize("data", [b"", b"isto nao e imagem" * 20, b"\0" * 132 + b"DICM" + b"lixo"])
def test_invalid_inputs(data):
    with pytest.raises(PR.InvalidImageError):
        PR.read_image(data)


def test_too_small_and_constant():
    with pytest.raises(PR.InvalidImageError, match="pequena"):
        PR.read_image(_png_bytes(_img(32, 400)))
    with pytest.raises(PR.InvalidImageError, match="um único tom"):
        PR.read_image(_png_bytes(np.full((300, 300), 128, np.uint8)))


@pytest.mark.parametrize("contrast", ["raw", "clahe2"])
def test_tensor_equals_eval_dataset(tmp_path, contrast):
    small = PR.to_cache(_img())
    write_png(tmp_path / "a.png", small)
    ds = D.XrayDataset(["a.png"], [0], contrast=contrast, cache_dir=tmp_path)
    x = PR.to_tensor(small, contrast)
    assert x.shape == (3, D.INPUT_SIZE, D.INPUT_SIZE)
    assert torch.equal(x, ds[0][0])
    with pytest.raises(ValueError):
        PR.to_tensor(small, "outro")


def test_prepare_returns_all():
    x, small, info = PR.prepare(_png_bytes(_img()))
    assert x.shape == (3, D.INPUT_SIZE, D.INPUT_SIZE) and small.shape == (256, 256)
    assert info.fmt == "imagem"


# ------------------------------------------------------------------ paridade com o cache do treino


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _sample(df, n=N_SAMPLE):
    return df.sample(min(n, len(df)), random_state=0)


@pytest.mark.skipif(not (CACHE / "manifest_kermany.csv").is_file(), reason="sem cache do Kermany")
def test_parity_kermany_jpeg():
    M = _sample(pd.read_csv(CACHE / "manifest_kermany.csv"))
    for key, sha in zip(M["key"], M["cache_pixels_sha256"], strict=True):
        g, info = PR.read_image(KERMANY_RAW_DIR / key)
        assert info.reader == "pil"
        assert _sha(PR.to_cache(g)) == sha, key


@pytest.mark.skipif(not (CACHE / "manifest_rsna.csv").is_file(), reason="cache do RSNA ausente")
def test_parity_rsna_dicom_8bits():
    M = _sample(pd.read_csv(CACHE / "manifest_rsna.csv"))
    src = RSNA_RAW_DIR / "stage_2_train_images"
    for key, sha in zip(M["key"], M["cache_pixels_sha256"], strict=True):
        g, info = PR.read_image(src / f"{key}.dcm")
        assert info.reader == "dicom_8bits"
        assert _sha(PR.to_cache(g)) == sha, key


def _nih_files():
    from tcc_diag.vision import rsna_nih as N

    return sorted(N.NEW_DICOM_DIR.glob("*.dcm"))[:N_SAMPLE] if N.NEW_DICOM_DIR.is_dir() else []


@pytest.mark.skipif(not _nih_files(), reason="DICOMs novas do RSNA/NIH ausentes")
def test_parity_rsna_nih_dicom():
    from tcc_diag.vision import rsna_nih as N

    for p in _nih_files():
        g, _ = PR.read_image(p)
        assert np.array_equal(PR.to_cache(g), read_png(N.CACHE_DIR / f"{p.stem}.png")), p.name


def _vindr_files():
    from tcc_diag.vision import vindr as VD

    if not VD.TEST_DIR.is_dir():
        return []
    files = sorted(VD.TEST_DIR.glob("*.dicom"))
    return [files[i] for i in np.linspace(0, len(files) - 1, min(N_SAMPLE, len(files))).astype(int)]


@pytest.mark.skipif(not _vindr_files(), reason="DICOMs do VinDr-PCXR ausentes")
def test_parity_vindr_dicom_percentile():
    from tcc_diag.vision import vindr as VD

    for p in _vindr_files():
        g, info = PR.read_image(p)
        assert info.reader == "dicom_percentil" and info.dicom["bits"] > 8
        cached = read_png(D.CACHE_DIR / VD.cache_path(p.stem, "percentil"))
        assert np.array_equal(PR.to_cache(g), cached), p.name
