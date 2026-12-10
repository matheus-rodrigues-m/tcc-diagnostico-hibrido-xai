"""Etapa 7.1: serviço do raio-X (roteamento, preparo, conjunto, Grad-CAM, avisos, erros)."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tcc_diag.inference import texts as TX
from tcc_diag.inference import xray_service as XS
from tcc_diag.inference.errors import (
    InvalidImageError,
    InvalidInputError,
    ModelUnavailableError,
    NotChestRadiographError,
)
from tcc_diag.inference.schemas import DomainResult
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
    assert AR.out_of_range(1.2, img, ranges) == {"proporcao": None, "bordas": []}
    assert AR.out_of_range(0.5, img, ranges)["proporcao"] == "baixa"
    top = img.copy()
    top[:20] = 0  # faixa lisa em cima: o padrão perigoso do pediátrico (T30)
    r = AR.out_of_range(2.0, top, ranges)
    assert r["proporcao"] == "alta" and r["bordas"] == ["top"]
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
        assert r.network_text == TX.XRAY_OUTPUT["pediatrico"][0 if r.positive else 1]
        # D7.32: detector aprovado na segunda rodada; dentro do domínio vale a leitura da rede
        assert r.domain.decides
        assert r.output_text == (r.network_text if r.domain.inside else TX.XRAY_INCONCLUSIVE)
        assert r.status == (("positivo" if r.positive else "negativo") if r.domain.inside
                            else "inconclusivo")
        assert TX.XRAY_WARNINGS["populacao_pediatrico"] in r.warnings
        assert r.gradcam.legend == TX.GRADCAM_LEGEND
        if r.gradcam.mass is not None:
            assert np.asarray(r.gradcam.mass).shape == (7, 7)
            assert np.sum(r.gradcam.mass) == pytest.approx(1.0)
        assert r.image_256.shape == (256, 256)
        assert "image_256" not in r.model_dump()


def set_domain(svc, monkeypatch, inside: bool, decides: bool = True, percentile=0.5):
    """Fixa o resultado do detector de domínio (7.8b) para testar as outras regras."""
    monkeypatch.setattr(svc, "domain", lambda name, x: DomainResult(
        inside=inside, score=1.0 if inside else 5.0, threshold=2.0, percentile=percentile,
        decides=decides))


@needs_weights
def test_routing_and_age_warnings(svc, monkeypatch):
    set_domain(svc, monkeypatch, inside=True)
    img = png(chest_like())
    adult = svc.predict(img, 45)
    assert adult.module == "adulto" and adult.warnings[0] == TX.XRAY_WARNINGS["saida_adulto"]
    baby = svc.predict(img, 0.5)
    assert any("6 meses" in w and "1 a 5 anos" in w for w in baby.warnings)
    teen = svc.predict(img, 12)
    assert any("12 anos" in w for w in teen.warnings)
    ok = svc.predict(img, 3)
    assert not any("faixa validada" in w for w in ok.warnings)
    assert ok.notes[-1] == TX.XRAY_WARNINGS["calibracao"]


def force(svc, monkeypatch, module: str, margin: float):
    """Fixa as margens das 3 redes (sem mapa) para testar a regra dos avisos."""
    mod = svc.modules[module]
    set_domain(svc, monkeypatch, inside=True)
    monkeypatch.setattr(XS.G, "gradcam", lambda m, arch, x: (np.zeros((1, 7, 7)),
                                                            np.array([margin])))
    monkeypatch.setattr(mod, "seed_margins", lambda x: np.array([[margin] * 3]))


def _has(texts, s):
    return any(s in t for t in texts)


A_FAVOR, CONTRA = TX.XRAY_WARNINGS["direcao_a_favor"], TX.XRAY_WARNINGS["direcao_contra"]


@needs_weights
@pytest.mark.parametrize("margin,direction", [(3.0, A_FAVOR), (-3.0, CONTRA)])
def test_wide_image_note_states_shortcut_direction(svc, monkeypatch, margin, direction):
    """Pediátrico: geometria fora da faixa é nota de qualidade, nunca alerta; imagem larga
    empurra para pneumonia (T29), e o texto diz se isso favorece o resultado obtido (D7.8)."""
    force(svc, monkeypatch, "pediatrico", margin)
    r = svc.predict(png(chest_like(300, 600)), 3)  # proporção 2,0 > 1,65
    assert _has(r.notes, "Proporção da imagem (largura/altura 2,00)")
    assert _has(r.notes, direction) and not _has(r.warnings, "Proporção")


@needs_weights
@pytest.mark.parametrize("margin,direction", [(3.0, CONTRA), (-3.0, A_FAVOR)])
def test_narrow_and_lateral_bands_push_to_normal(svc, monkeypatch, margin, direction):
    force(svc, monkeypatch, "pediatrico", margin)
    narrow = svc.predict(png(chest_like(600, 300)), 3)  # proporção 0,5 < 0,93
    assert _has(narrow.notes, "largura/altura 0,50") and _has(narrow.notes, direction)
    side = chest_like(400, 400)
    side[:, -60:] = 90  # faixa lateral de 15% (> 7%)
    r = svc.predict(png(side), 3)
    assert _has(r.notes, "à direita") and _has(r.notes, direction)


@needs_weights
@pytest.mark.parametrize("margin", [3.0, -3.0])
def test_top_band_note_and_adult_alert(svc, monkeypatch, margin):
    banded = chest_like(400, 400)
    banded[:40] = 0  # faixa em cima empurra para pneumonia (T30)
    force(svc, monkeypatch, "pediatrico", margin)
    r = svc.predict(png(banded), 3)
    assert _has(r.notes, "em cima") and _has(r.notes, A_FAVOR if margin > 0 else CONTRA)
    assert r.notes[-1] == TX.XRAY_WARNINGS["calibracao"]
    force(svc, monkeypatch, "adulto", margin)  # adulto: nunca viu imagem não quadrada → alerta
    a = svc.predict(png(chest_like(300, 600)), 45)
    assert _has(a.warnings, "Proporção da imagem") and not _has(a.notes, "Proporção")
    assert not _has(svc.predict(png(chest_like(400, 400)), 45).warnings, "Proporção")


@needs_weights
def test_dicom_age_mismatch_warning(svc, monkeypatch):
    set_domain(svc, monkeypatch, inside=True)
    from test_vision_prepare import _dicom_bytes

    data = _dicom_bytes(chest_like(300, 300).astype(np.uint8), bits=8, age="005Y")
    r = svc.predict(data, 2)
    assert r.image_info["formato"] == "dicom" and r.image_info["dicom"]["age"] == 5
    assert any("cabeçalho DICOM (5 anos)" in w for w in r.warnings)
    assert not any("cabeçalho DICOM" in w for w in svc.predict(data, 5).warnings)


@needs_weights
def test_disagreement_warning(svc, monkeypatch):
    set_domain(svc, monkeypatch, inside=True)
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


# ------------------------------------------------- domínio de aplicabilidade (7.8b)


def test_fmt_comparison():
    assert XS.fmt_comparison(1.0) == "todas as radiografias"
    assert XS.fmt_comparison(0.973) == "97,3% das radiografias"


@needs_weights
@pytest.mark.parametrize("margin", [3.0, -3.0])
def test_out_of_domain_makes_the_result_inconclusive_both_ways(svc, monkeypatch, margin):
    """D7.29: fora do domínio, nem o positivo nem o negativo valem; a leitura da rede continua
    no resultado (secundária) e o alerta de domínio vem em primeiro lugar."""
    force(svc, monkeypatch, "pediatrico", margin)
    set_domain(svc, monkeypatch, inside=False, percentile=1.0)
    r = svc.predict(png(chest_like()), 3)
    assert r.status == "inconclusivo" and r.output_text == TX.XRAY_INCONCLUSIVE
    assert r.positive == (margin > 0)
    assert r.network_text == TX.XRAY_OUTPUT["pediatrico"][0 if margin > 0 else 1]
    assert r.warnings[0] == TX.XRAY_WARNINGS["fora_do_dominio"].format(
        comparacao="todas as radiografias")
    assert TX.XRAY_WARNINGS["populacao_pediatrico"] in r.warnings


@needs_weights
def test_inside_the_domain_keeps_the_network_result(svc, monkeypatch):
    force(svc, monkeypatch, "adulto", -3.0)
    r = svc.predict(png(chest_like()), 45)
    assert r.status == "negativo" and r.output_text == r.network_text
    assert not _has(r.warnings, "diferente das usadas no treino")


@needs_weights
@pytest.mark.parametrize("inside", [True, False])
def test_descriptive_detector_never_alerts_nor_changes_the_adult(svc, monkeypatch, inside):
    """Detector reprovado (uso "descritivo", D7.30): fica só nos detalhes; sem alerta."""
    for margin, status in ((3.0, "positivo"), (-3.0, "negativo")):
        force(svc, monkeypatch, "adulto", margin)
        set_domain(svc, monkeypatch, inside=inside, decides=False, percentile=0.991)
        r = svc.predict(png(chest_like()), 45)
        assert r.status == status and r.output_text == r.network_text
        assert not _has(r.warnings, "diferente das usadas no treino")
        assert r.domain.inside == inside and not r.domain.decides


@needs_weights
def test_pediatric_negative_is_inconclusive_when_the_detector_failed(svc, monkeypatch):
    """D7.30 (consequência pré-registrada da reprovação de P2/P3): o negativo do pediátrico não
    descarta pneumonia, dentro ou fora do domínio; o positivo continua positivo."""
    for inside in (True, False):
        force(svc, monkeypatch, "pediatrico", -3.0)
        set_domain(svc, monkeypatch, inside=inside, decides=False)
        r = svc.predict(png(chest_like()), 3)
        assert r.status == "inconclusivo" and r.output_text == TX.XRAY_INCONCLUSIVE_NEGATIVE
        assert r.network_text == TX.XRAY_OUTPUT["pediatrico"][1] and not r.positive
        assert not _has(r.warnings, "diferente das usadas no treino")
    force(svc, monkeypatch, "pediatrico", 3.0)
    set_domain(svc, monkeypatch, inside=True, decides=False)
    r = svc.predict(png(chest_like()), 3)
    assert r.status == "positivo" and r.output_text == TX.XRAY_OUTPUT["pediatrico"][0]


@needs_weights
def test_installed_detectors_follow_the_preregistered_verdict(svc):
    """Primeira rodada reprovada (D7.30); segunda rodada, nos blocos 3 e 4, aprovada nos dois
    módulos e instalada: o detector decide (D7.32)."""
    from tcc_diag.vision import domain as DM

    for name in AR.MODULES:
        meta = DM.read_meta(AR.module_dir(name))
        assert meta["veredito"] == "aprovado" and meta["uso"] == "decide"
        assert meta["rodada"] == 2 and meta["blocos"] == list(DM.BLOCKS_R2)
        assert meta["criterios"]["arquivo"].endswith("78b_criterios_dominio_r2.json")
        dom = AR.read_manifest(AR.module_dir(name))["dominio"]
        assert dom["uso"] == "decide" and dom["rodada"] == 2
        assert svc.domains[name][0].blocks == DM.BLOCKS_R2


@needs_weights
def test_real_detector_flags_a_synthetic_image_in_both_modules(svc):
    """Uma textura sintética não é uma radiografia de tórax: o detector real a marca."""
    for age in (3, 45):
        r = svc.predict(png(chest_like()), age)
        assert not r.domain.inside and r.domain.score > r.domain.threshold
        assert 0.0 <= r.domain.percentile <= 1.0


# ------------------------------------------------------------------ hospital (7.8c.2)


def _profile(site, usar, limiar=5.0, a=-2.0, b=0.4, rate=0.5):
    return {"hospital": site, "nome": f"Hospital {site}", "modulo": "pediatrico",
            "criado_em": "2026-12-05T20:00:00", "veredito": "serve" if usar else "não serve",
            "usar_no_hospital": usar, "sensibilidade_alvo": 0.9, "limiar_local": limiar,
            "recalibracao": {"a": a, "b": b},
            "monitoramento": {"taxa_esperada_de_alertas": rate, "janela": 100,
                              "intervalo_de_positivos": [37, 63]},
            "resumo": {"n": 400, "positivos": 150, "auc": 0.95, "sens_validacao_cruzada": 0.9,
                       "esp_validacao_cruzada": 0.8}}


@pytest.fixture
def sites(svc, monkeypatch):
    monkeypatch.setattr(svc, "sites", {("serve", "pediatrico"): _profile("serve", True),
                                       ("nao", "pediatrico"): _profile("nao", False)})
    monkeypatch.setattr(svc, "monitor", XS.LV.AlertMonitor())
    return svc


@needs_weights
def test_without_hospital_nothing_changes(sites, monkeypatch):
    force(sites, monkeypatch, "pediatrico", 3.0)
    r = sites.predict(png(chest_like()), 3)
    assert r.site is None and r.threshold == 0.0 and r.probability_threshold == pytest.approx(0.5)
    assert r.status == "positivo" and TX.XRAY_WARNINGS["calibracao"] in r.notes


@needs_weights
def test_serving_profile_uses_local_threshold_and_probability(sites, monkeypatch):
    """Margem 3: positivo no limiar do treino (0), negativo no limiar local (5)."""
    force(sites, monkeypatch, "pediatrico", 3.0)
    r = sites.predict(png(chest_like()), 3, site="serve")
    assert r.threshold == 5.0 and r.status == "negativo" and r.positive is False
    assert r.probability == pytest.approx(1 / (1 + np.exp(-(-2.0 + 0.4 * 3.0))))
    assert r.probability_threshold == pytest.approx(1 / (1 + np.exp(-(-2.0 + 0.4 * 5.0))))
    assert r.site["perfil_usado"] and r.site["monitoramento"]["exames"] == 1
    assert _has(r.notes, "Limiar e probabilidade ajustados para Hospital serve")
    assert TX.XRAY_WARNINGS["calibracao"] not in r.notes
    force(sites, monkeypatch, "pediatrico", 6.0)
    assert sites.predict(png(chest_like()), 3, site="serve").status == "positivo"


@needs_weights
def test_disagreement_is_judged_at_the_module_threshold(sites, monkeypatch):
    """D7.39 (R06): margens −0,5, −4 e +2 discordam no limiar do módulo (0), onde o erro de
    47% × 9% foi medido; no limiar local (5) as 3 ficariam do mesmo lado."""
    margins = [-0.5, -4.0, 2.0]
    force(sites, monkeypatch, "pediatrico", 0.0)
    it = iter(margins)
    monkeypatch.setattr(XS.G, "gradcam", lambda m, arch, x: (np.zeros((1, 7, 7)),
                                                            np.array([next(it)])))
    monkeypatch.setattr(sites.modules["pediatrico"], "seed_margins",
                        lambda x: np.array([margins]))
    r = sites.predict(png(chest_like()), 3, site="serve")
    assert r.status == "negativo" and r.threshold == 5.0 and r.module_threshold == 0.0
    assert r.agreement is False
    alert = next(w for w in r.warnings if w.startswith(TX.XRAY_WARNINGS["desacordo"]))
    assert alert.endswith(TX.XRAY_DISAGREEMENT_AT_SITE)
    it = iter(margins)
    r = sites.predict(png(chest_like()), 3)  # sem hospital: o texto de sempre
    assert TX.XRAY_WARNINGS["desacordo"] in r.warnings and r.agreement is False


@needs_weights
def test_rejected_profile_never_runs_the_model(sites, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("o modelo não deveria rodar")

    monkeypatch.setattr(XS.G, "gradcam", boom)
    monkeypatch.setattr(sites.modules["pediatrico"], "seed_margins", boom)
    r = sites.predict(png(chest_like()), 3, site="nao")
    assert r.status == "nao_usar" and r.output_text == TX.XRAY_SITE_BLOCKED
    assert r.probability is None and r.margin is None and r.positive is None
    assert r.seed_margins == [] and r.gradcam.mass is None and r.domain is None
    assert len(r.warnings) == 1 and "reprovou este módulo" in r.warnings[0]


@needs_weights
def test_hospital_without_profile_for_the_module_warns(sites, monkeypatch):
    force(sites, monkeypatch, "adulto", 3.0)
    r = sites.predict(png(chest_like()), 45, site="serve")
    assert r.threshold == 0.0 and r.site == {"id": "serve", "nome": "Hospital serve",
                                             "perfil_usado": False}
    assert _has(r.warnings, "não tem validação local do módulo adulto")
    with pytest.raises(InvalidInputError):
        sites.predict(png(chest_like()), 3, site="desconhecido")


@needs_weights
def test_monitor_warns_when_the_positive_rate_drifts(sites, monkeypatch):
    force(sites, monkeypatch, "pediatrico", 9.0)  # sempre positivo; esperado 50%
    for _ in range(99):
        r = sites.predict(png(chest_like(300, 300)), 3, site="serve")
        assert not _has(r.warnings, "refaça a validação local")
    r = sites.predict(png(chest_like(300, 300)), 3, site="serve")
    assert _has(r.warnings, "100 saíram positivos") and r.site["monitoramento"]["alerta"]


@needs_weights
def test_installed_demo_profiles_load(svc):
    names = {h["id"]: h for h in svc.hospitals()}
    assert names["demo_kermany_b"]["modulos"][0]["veredito"] == "serve"
    assert names["demo_vindr_dev"]["modulos"][0]["veredito"] == "não serve"
    assert svc.site_problems == []


# ------------------------------------------------------------------ portão (7.12)

CASOS_RX = Path(__file__).resolve().parents[1] / "casos_teste" / "raio_x"


@needs_weights
@pytest.mark.parametrize("nome", ["R22_paisagem_sintetica.png", "R23_veiculo_sintetico.png",
                                  "R24_planta_sintetica.png", "R25_paisagem_cinza.png"])
def test_portao_refuses_what_is_not_a_radiograph(svc, nome):
    with pytest.raises(NotChestRadiographError, match="não parece uma radiografia de tórax"):
        svc.predict((CASOS_RX / nome).read_bytes(), 4)


@needs_weights
@pytest.mark.parametrize("nome,idade", [("R01_crianca_normal.jpeg", 3),
                                        ("R02_pneumonia_bacteriana.jpeg", 4),
                                        ("R18_png_16bits.png", 4)])
def test_portao_accepts_real_radiographs(svc, nome, idade):
    r = svc.predict((CASOS_RX / nome).read_bytes(), idade)
    assert r.image_info["semelhanca_radiografia"] >= svc.gate[1]


@needs_weights
def test_portao_is_required_and_tamper_checked(tmp_path):
    with pytest.raises(ModelUnavailableError, match="portão"):
        XS.XRayService.load("cpu", gate_root=tmp_path)
    import shutil

    from tcc_diag.vision import xray_gate as XG
    for f in ("portao.json", "portao.npz"):
        shutil.copy(XG.GATE_DIR / f, tmp_path / f)
    (tmp_path / "portao.npz").write_bytes((tmp_path / "portao.npz").read_bytes() + b"x")
    with pytest.raises(ModelUnavailableError, match="SHA-256"):
        XS.XRayService.load("cpu", gate_root=tmp_path)
