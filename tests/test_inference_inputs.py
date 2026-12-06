"""Etapa 7.3: matriz de entradas difíceis do raio-X. Cada caso termina em resultado válido ou em
`InvalidImageError` com a mensagem certa em português; nunca em outra exceção."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image
from pydicom import dcmread
from test_vision_prepare import _dicom_bytes

from tcc_diag.inference.errors import InvalidImageError
from tcc_diag.vision import prepare as PR

RNG = np.random.default_rng(0)
_YY, _XX = np.mgrid[0:400, 0:400]
BASE = np.clip(120 + 60 * np.sin(_XX / 25) * np.cos(_YY / 30) + RNG.normal(0, 12, (400, 400)),
               0, 255)
B8 = BASE.astype(np.uint8)


def enc(im: Image.Image, fmt: str) -> bytes:
    b = io.BytesIO()
    im.save(b, format=fmt)
    return b.getvalue()


def dicom_mod(f, data=None) -> bytes:
    ds = dcmread(io.BytesIO(data or _dicom_bytes(B8[:300, :300], bits=8)))
    f(ds)
    b = io.BytesIO()
    ds.save_as(b, enforce_file_format=True)
    return b.getvalue()


def _rgb(ds):
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    ds.PixelData = np.repeat(B8[:300, :300, None], 3, axis=2).tobytes()


def _frames(ds):
    ds.NumberOfFrames = 2
    ds.PixelData = np.stack([B8[:300, :300]] * 2).tobytes()


VALID = {  # caso → leitor esperado
    "PNG 8 bits": (lambda: enc(Image.fromarray(B8), "PNG"), "pil"),
    "PNG RGBA": (lambda: enc(Image.fromarray(B8).convert("RGBA"), "PNG"), "pil"),
    "PNG paleta": (lambda: enc(Image.fromarray(B8).convert("P"), "PNG"), "pil"),
    "JPEG CMYK": (lambda: enc(Image.fromarray(B8).convert("CMYK"), "JPEG"), "pil"),
    "BMP": (lambda: enc(Image.fromarray(B8), "BMP"), "pil"),
    "PNG 16 bits": (lambda: enc(Image.fromarray((BASE * 256).astype(np.uint16)), "PNG"),
                    "pil_percentil"),
    "DICOM RGB": (lambda: dicom_mod(_rgb), "dicom_cor"),
    "DICOM sem idade": (lambda: dicom_mod(lambda ds: delattr(ds, "PatientAge")), "dicom_8bits"),
    "DICOM 12 bits": (lambda: _dicom_bytes((BASE[:300, :300] * 16).astype(np.uint16), bits=12),
                      "dicom_percentil"),
}

INVALID = {  # caso → chave da mensagem
    "vazio": (lambda: b"", "vazio"),
    "PDF": (lambda: b"%PDF-1.4 " + b"x" * 500, "formato"),
    "texto": (lambda: b"radiografia" * 50, "formato"),
    "JPEG truncado": (lambda: enc(Image.fromarray(B8), "JPEG")[:3000], "corrompida"),
    "pequena": (lambda: enc(Image.fromarray(B8[:40, :400]), "PNG"), "pequena"),
    "um tom": (lambda: enc(Image.fromarray(np.full((300, 300), 90, np.uint8)), "PNG"),
               "um_tom"),
    "DICOM sem pixels": (lambda: dicom_mod(lambda ds: delattr(ds, "PixelData")),
                         "dicom_sem_imagem"),
    "DICOM 2 quadros": (lambda: dicom_mod(_frames), "dicom_quadros"),
    "DICOM truncado": (lambda: _dicom_bytes(B8[:300, :300], bits=8)[:2000], "dicom_ilegivel"),
}


@pytest.mark.parametrize("case", list(VALID))
def test_valid_edge_inputs_are_read(case):
    make, reader = VALID[case]
    gray, info = PR.read_image(make())
    assert info.reader == reader and gray.dtype == np.uint8 and gray.ndim == 2
    assert gray.std() > 5  # conteúdo preservado (o PNG de 16 bits antes virava branco)


@pytest.mark.parametrize("case", list(INVALID))
def test_invalid_inputs_have_portuguese_messages(case):
    make, key = INVALID[case]
    with pytest.raises(PR.InvalidImageError) as e:
        PR.read_image(make())
    assert e.value.key == key
    msg = str(e.value)
    assert msg[0].isupper() and msg.endswith(".")
    assert "object at 0x" not in msg and "Traceback" not in msg  # nada de jargão técnico


def test_16bit_png_uses_percentile_window():
    from tcc_diag.vision.vindr import PERCENTILES, to_uint8

    a = (BASE * 256).astype(np.uint16)
    gray, _ = PR.read_image(enc(Image.fromarray(a), "PNG"))
    lo, hi = np.percentile(a.astype(float), PERCENTILES)
    assert np.array_equal(gray, to_uint8(a.astype(float), lo=lo, hi=hi, monochrome1=False))


def test_rgb_dicom_matches_rgb_png_conversion():
    g_dcm, _ = PR.read_image(dicom_mod(_rgb))
    g_png, _ = PR.read_image(enc(Image.fromarray(np.repeat(B8[:300, :300, None], 3, 2)), "PNG"))
    assert np.array_equal(g_dcm, g_png)


# ------------------------------------------------------------------ no serviço


@pytest.fixture(scope="module")
def svc():
    from test_inference_xray import _weights_present

    if not _weights_present():
        pytest.skip("pesos fora do git")
    from tcc_diag.inference.xray_service import XRayService

    return XRayService.load("cpu")


@pytest.fixture(autouse=True)
def _sem_portao(request, monkeypatch):
    """Os testes das outras regras usam texturas sintéticas, que o portão "é radiografia?"
    (7.12) recusa com razão; neles só o escore do portão é desligado (a regra do cabeçalho
    DICOM continua). Os testes do portão têm "portao" no nome e usam o portão real."""
    if "portao" in request.node.name:
        return
    for nome in ("svc", "sites"):
        if nome in request.fixturenames:
            monkeypatch.setattr(request.getfixturevalue(nome), "gate", None)


@pytest.mark.parametrize("case", list(INVALID))
def test_service_raises_only_invalid_image(svc, case):
    with pytest.raises(InvalidImageError):
        svc.predict(INVALID[case][0](), 5)


@pytest.mark.parametrize("field,value,text", [
    ("Modality", "CT", "modalidade CT"), ("BodyPartExamined", "KNEE", "região KNEE"),
])
def test_dicom_out_of_scope_is_refused(svc, field, value, text):
    """7.12 (D7.38): antes era só um alerta; agora a análise é recusada, com o motivo."""
    from tcc_diag.inference.errors import NotChestRadiographError

    with pytest.raises(NotChestRadiographError) as e:
        svc.predict(dicom_mod(lambda ds: setattr(ds, field, value)), 5)
    assert text in str(e.value) and "radiografias de tórax" in str(e.value)


def test_chest_dicom_is_analysed(svc):
    r = svc.predict(dicom_mod(lambda ds: (setattr(ds, "Modality", "CR"),
                                          setattr(ds, "BodyPartExamined", "CHEST"))), 5)
    assert r.status in ("positivo", "negativo", "inconclusivo")


@pytest.mark.parametrize("raw,years", [("041Y", 41), ("41", 41), ("006M", 0.5), (" 7 ", 7),
                                       ("", None), ("abc", None), ("999", None)])
def test_dicom_age_formats(raw, years):
    """O RSNA grava a idade como número puro ('41'), fora do formato DICOM ('041Y'): antes ela
    virava 'ausente' e o aviso de idade divergente nunca disparava nesses arquivos (D7.14)."""
    got = PR.dicom_age(raw)
    assert (got != got) if years is None else got == pytest.approx(years)


def test_rsna_style_age_triggers_mismatch_alert(svc):
    data = dicom_mod(lambda ds: setattr(ds, "PatientAge", "41"))
    assert any("cabeçalho DICOM (41 anos)" in w for w in svc.predict(data, 60).warnings)
