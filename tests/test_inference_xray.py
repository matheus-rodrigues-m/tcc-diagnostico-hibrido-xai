"""Etapa 7.1: serviço do raio-X (roteamento, preparo, conjunto, Grad-CAM, avisos, erros)."""

from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tcc_diag.inference import texts as TX
from tcc_diag.inference import xray_service as XS
from tcc_diag.inference.errors import InvalidImageError, InvalidInputError, ModelUnavailableError
from tcc_diag.paths import KERMANY_RAW_DIR
from tcc_diag.vision import artifact as AR


def _weights_present():
    try:
        return all((AR.module_dir(n) / w["arquivo"]).is_file() for n in AR.MODULES
                   for w in AR.read_manifest(AR.module_dir(n))["pesos"])
    except AR.ArtifactError:
        return False


needs_weights = pytest.mark.skipif(not _weights_present(), reason="pesos fora do git")


@pytest.fixture(scope="module")
def svc():
    return XS.XRayService.load("cpu")


def png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def chest_like(h=400, w=400, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    a = 120 + 60 * np.sin(xx / 25) * np.cos(yy / 30) + rng.normal(0, 12, (h, w))
    return np.clip(a, 0, 255)


# ------------------------------------------------------------------ funções puras


def test_route_by_age():
    assert XS.route(0) == XS.route(17.99) == "pediatrico"
    assert XS.route(18) == XS.route(90) == "adulto"


def test_fmt_age():
    assert XS.fmt_age(0.5) == "6 meses" and XS.fmt_age(1) == "1 ano"
    assert XS.fmt_age(3) == "3 anos" and XS.fmt_age(2.5) == "2,5 anos"


def test_combine_cams_ignores_null_maps():
    a = np.zeros((3, 7, 7))
    a[0, 1, 1], a[1, 5, 5] = 2.0, 1.0
    mass, n_null = XS.combine_cams(a)
    assert n_null == 1 and mass.sum() == pytest.approx(1.0)
    assert mass[1, 1] == pytest.approx(0.5) and mass[5, 5] == pytest.approx(0.5)
    mass, n_null = XS.combine_cams(np.zeros((3, 7, 7)))
    assert mass is None and n_null == 3


def test_out_of_range_rule():
    ranges = {"proporcao": [0.9, 1.6], "bordas_max": {"top": 0.0, "bottom": 0.0,
                                                      "left": 0.1, "right": 0.1}}
    img = chest_like(256, 256)
    assert AR.out_of_range(1.2, img, ranges) == {"proporcao": False, "bordas": []}
    top = img.copy()
    top[:20] = 0  # faixa lisa em cima: o padrão perigoso do pediátrico (T30)
    r = AR.out_of_range(2.0, top, ranges)
    assert r["proporcao"] and r["bordas"] == ["top"]
    side = img.copy()
    side[:, -40:] = 90  # faixa lateral de 16% (> 10%); 20 px (8%) passaria
    assert AR.out_of_range(1.2, side, ranges)["bordas"] == ["right"]
    side[:, :-20] = img[:, :-20]
    assert AR.out_of_range(1.2, side, ranges)["bordas"] == []


# ------------------------------------------------------------------ erros


def test_invalid_age_and_image(svc):
    for age in (-1, 130, "x", None):
        with pytest.raises(InvalidInputError):
            svc.predict(png(chest_like()), age)
    with pytest.raises(InvalidImageError) as e:
        svc.predict(b"isto nao e imagem" * 10, 3)
    assert isinstance(e.value, ValueError)
    with pytest.raises(InvalidImageError, match="um único tom"):
        svc.predict(png(np.full((300, 300), 128)), 3)


def test_missing_weights_raise_model_unavailable(tmp_path):
    import shutil

    for n in AR.MODULES:
        (tmp_path / n).mkdir()
        shutil.copy(AR.module_dir(n) / AR.MANIFEST, tmp_path / n)
    with pytest.raises(ModelUnavailableError, match="indisponível"):
        XS.XRayService.load("cpu", root=tmp_path)


# ------------------------------------------------------------------ ponta a ponta


@needs_weights
def test_pediatric_file_matches_artifact_golden(svc):
    g = pd.read_csv(AR.module_dir("pediatrico") / AR.GOLDEN).iloc[[0, 30]]
    if not all((KERMANY_RAW_DIR / k).is_file() for k in g["key"]):
        pytest.skip("Kermany bruto ausente")
    for _, row in g.iterrows():
        t0 = time.perf_counter()
        r = svc.predict(KERMANY_RAW_DIR / row["key"], 3)
        assert time.perf_counter() - t0 < 5.0  # meta de latência na CPU (plano, Fase 7)
        assert r.module == "pediatrico"
        assert r.margin == pytest.approx(row["margem"], abs=1e-4)
        assert r.probability == pytest.approx(row["proba"], abs=1e-4)
        assert r.positive == bool(row["alerta"])
        assert r.output_text == TX.XRAY_OUTPUT["pediatrico"][0 if r.positive else 1]
        assert r.warnings[0] == TX.XRAY_WARNINGS["populacao_pediatrico"]
        assert r.gradcam.legend == TX.GRADCAM_LEGEND
        if r.gradcam.mass is not None:
            assert np.asarray(r.gradcam.mass).shape == (7, 7)
            assert np.sum(r.gradcam.mass) == pytest.approx(1.0)
        assert r.image_256.shape == (256, 256)
        assert "image_256" not in r.model_dump()


@needs_weights
def test_routing_and_age_warnings(svc):
    img = png(chest_like())
    adult = svc.predict(img, 45)
    assert adult.module == "adulto" and adult.warnings[0] == TX.XRAY_WARNINGS["saida_adulto"]
    baby = svc.predict(img, 0.5)
    assert any("6 meses" in w and "1 a 5 anos" in w for w in baby.warnings)
    teen = svc.predict(img, 12)
    assert any("12 anos" in w for w in teen.warnings)
    ok = svc.predict(img, 3)
    assert not any("faixa validada" in w for w in ok.warnings)
    assert ok.notes == [TX.XRAY_WARNINGS["calibracao"]]


@needs_weights
def test_aspect_and_border_warnings(svc):
    wide = svc.predict(png(chest_like(300, 600)), 3)  # proporção 2,0 > 1,65
    assert any("Proporção da imagem (largura/altura 2,00)" in w for w in wide.warnings)
    banded = chest_like(400, 400)
    banded[:40] = 0
    r = svc.predict(png(banded), 3)
    assert any("Faixas lisas" in w and "em cima" in w for w in r.warnings)
    square = svc.predict(png(chest_like(400, 400)), 45)  # adulto: só viu imagens quadradas
    assert not any("Proporção" in w for w in square.warnings)


@needs_weights
def test_dicom_age_mismatch_warning(svc):
    from test_vision_prepare import _dicom_bytes

    data = _dicom_bytes(chest_like(300, 300).astype(np.uint8), bits=8, age="005Y")
    r = svc.predict(data, 2)
    assert r.image_info["formato"] == "dicom" and r.image_info["dicom"]["age"] == 5
    assert any("cabeçalho DICOM (5 anos)" in w for w in r.warnings)
    assert not any("cabeçalho DICOM" in w for w in svc.predict(data, 5).warnings)


@needs_weights
def test_disagreement_warning(svc, monkeypatch):
    mod = svc.modules["pediatrico"]
    fake = iter([np.array([2.0]), np.array([-1.0]), np.array([0.5])])

    def fake_gradcam(model, arch, x):
        return np.zeros((1, 7, 7)), next(fake)

    monkeypatch.setattr(XS.G, "gradcam", fake_gradcam)
    monkeypatch.setattr(mod, "seed_margins", lambda x: np.array([[2.0, -1.0, 0.5]]))
    r = svc.predict(png(chest_like()), 3)
    assert not r.agreement and TX.XRAY_WARNINGS["desacordo"] in r.warnings
    assert r.margin == pytest.approx(0.5) and r.positive
    assert r.gradcam.mass is None and r.gradcam.null_seeds == 3


@needs_weights
def test_gradcam_and_artifact_margins_must_agree(svc, monkeypatch):
    mod = svc.modules["pediatrico"]
    monkeypatch.setattr(mod, "seed_margins", lambda x: np.array([[9.0, 9.0, 9.0]]))
    with pytest.raises(RuntimeError, match="discordam"):
        svc.predict(png(chest_like()), 3)
