"""Etapa 6.2: artefatos dos módulos de raio-X, *model cards* e índice `models/manifest.json`.

Sintéticos (sempre rodam): gravação determinística, recusa de pesos adulterados ou com objetos
Python, regra de decisão. Com os artefatos locais (pesos fora do git): predições de referência,
pesos idênticos aos checkpoints avaliados e caminho arquivo → predição.
"""

from __future__ import annotations

import json
import re
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from tcc_diag import model_index as MI
from tcc_diag.paths import KERMANY_RAW_DIR, METRICS_DIR, PROJECT_ROOT
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import data as D
from tcc_diag.vision import model_card as MC
from tcc_diag.vision import prepare as PR
from tcc_diag.vision.models import build_model
from tcc_diag.vision.preprocess import read_png

ARCH = "efficientnet_b0"


def _manifest(name):
    return AR.read_manifest(AR.module_dir(name))


def _weights_present(name):
    m = _manifest(name)
    return all((AR.module_dir(name) / w["arquivo"]).is_file() for w in m["pesos"])


# ------------------------------------------------------------------ sintéticos


@pytest.fixture(scope="module")
def tiny_module(tmp_path_factory):
    """Módulo com 2 redes aleatórias (sem pesos do ImageNet), gravado como o export grava."""
    d = tmp_path_factory.mktemp("modulo")
    pesos = []
    for s in (1, 2):
        torch.manual_seed(s)
        sd = {k: v.detach().clone() for k, v in build_model(ARCH, pretrained=False,
                                                            dropout=0.3).state_dict().items()}
        sha = AR.save_weights(sd, d / AR.weights_name(ARCH, s))
        pesos.append({"semente": s, "arquivo": AR.weights_name(ARCH, s), "sha256": sha})
    man = {"modulo": "teste", "arquitetura": {"arch": ARCH, "dropout": 0.3},
           "entrada": {"contraste": "raw"},
           "ponto_operacao": {"T": 2.0, "limiar_margem": 0.0}, "pesos": pesos}
    (d / AR.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    return d


def test_save_is_deterministic_and_lossless(tmp_path):
    """Mesmos pesos + mesmo nome de arquivo → mesmos bytes. O `torch.save` usa o nome do arquivo
    como pasta interna do zip, por isso o nome entra no hash (o export usa nomes fixos)."""
    sd = build_model(ARCH, pretrained=False, dropout=0.3).state_dict()
    a = AR.save_weights(sd, tmp_path / "1" / "w.pt")
    b = AR.save_weights(sd, tmp_path / "2" / "w.pt")
    c = AR.save_weights(sd, tmp_path / "1" / "outro_nome.pt")
    assert a == b and a != c
    assert AR.same_weights(sd, torch.load(tmp_path / "1" / "w.pt", weights_only=True))


def test_strip_checkpoint_keeps_only_weights(tmp_path):
    m = build_model(ARCH, pretrained=False, dropout=0.3)
    torch.save({"model": m.state_dict(), "config": {"arch": ARCH}, "epoch": 3}, tmp_path / "b.pt")
    sd = AR.strip_checkpoint(tmp_path / "b.pt")
    assert AR.same_weights(sd, m.state_dict())
    other = {k: v.clone() for k, v in sd.items()}
    k = next(k for k, v in other.items() if v.is_floating_point())
    other[k] += 1e-3
    assert not AR.same_weights(sd, other)


def test_load_and_decision_rule(tiny_module):
    mod = AR.XrayModule.load(tiny_module)
    x = torch.randn(3, 3, D.INPUT_SIZE, D.INPUT_SIZE)
    sm = mod.seed_margins(x)
    assert sm.shape == (3, 2)
    preds = mod.predict_tensor(x)
    for p, row in zip(preds, sm, strict=True):
        assert p.margin == pytest.approx(row.mean())
        assert p.proba == pytest.approx(1 / (1 + np.exp(-row.mean() / 2.0)))
        assert p.positive == (p.margin >= 0.0)
        assert p.seed_spread == pytest.approx(row.max() - row.min())
    # decisão no limiar exato e saturação numérica
    edge = mod.decide(np.array([[0.0, 0.0], [-1e4, -1e4], [1e4, 1e4]]))
    assert edge[0].positive and edge[0].proba == 0.5
    assert edge[1].proba == 0.0 and edge[2].proba == 1.0


def test_float32_is_batch_independent(tiny_module):
    mod = AR.XrayModule.load(tiny_module)
    x = torch.randn(5, 3, D.INPUT_SIZE, D.INPUT_SIZE)
    np.testing.assert_allclose(mod.seed_margins(x, batch=5), mod.seed_margins(x, batch=1),
                               rtol=0, atol=1e-4)


def test_predict_file_uses_prepare(tiny_module, tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    img = (np.linspace(0, 255, 300)[None, :] + rng.normal(0, 10, (280, 300))).clip(0, 255)
    Image.fromarray(img.astype(np.uint8)).save(tmp_path / "x.png")
    mod = AR.XrayModule.load(tiny_module)
    pred, small, info = mod.predict_file(tmp_path / "x.png")
    ref = mod.predict_tensor(PR.prepare(tmp_path / "x.png")[0])[0]
    assert small.shape == (256, 256) and info.fmt == "imagem"
    assert pred.margin == pytest.approx(ref.margin, abs=1e-6)


def test_tampered_or_missing_weights_rejected(tiny_module, tmp_path):
    d = tmp_path / "m"
    shutil.copytree(tiny_module, d)
    p = d / AR.weights_name(ARCH, 1)
    raw = bytearray(p.read_bytes())
    raw[-100] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises(AR.ArtifactError, match="SHA-256"):
        AR.XrayModule.load(d)
    p.unlink()
    with pytest.raises(AR.ArtifactError, match="ausentes"):
        AR.XrayModule.load(d)
    (d / AR.MANIFEST).unlink()
    with pytest.raises(AR.ArtifactError, match="manifesto"):
        AR.XrayModule.load(d)


class _Payload:
    def __reduce__(self):
        return (print, ("código arbitrário",))


def test_pickled_objects_rejected(tmp_path):
    """Pesos com objetos Python (pickle arbitrário) são recusados mesmo com o hash correto."""
    p = tmp_path / AR.weights_name(ARCH, 1)
    torch.save({"x": _Payload()}, p)
    man = {"modulo": "teste", "arquitetura": {"arch": ARCH, "dropout": 0.3},
           "entrada": {"contraste": "raw"}, "ponto_operacao": {"T": 1.0, "limiar_margem": 0.0},
           "pesos": [{"semente": 1, "arquivo": p.name, "sha256": AR.sha256_file(p)}]}
    (tmp_path / AR.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(Exception, match="(?i)weights_only|unpickl|global"):
        AR.XrayModule.load(tmp_path)


def test_unknown_module_name():
    with pytest.raises(ValueError):
        AR.module_dir("cardiaco")


# ------------------------------------------------------------------ manifestos e cards


@pytest.mark.parametrize("name", AR.MODULES)
def test_card_is_generated_from_manifest(name):
    d = AR.module_dir(name)
    card = (d / AR.CARD).read_text(encoding="utf-8")
    assert card == MC.render(_manifest(name))
    assert len(re.findall(r"^## (\d+)\. ", card, flags=re.M)) == 10  # Abgrall 2024, Tab. 1


def test_cards_carry_required_warnings():
    ped = (AR.module_dir("pediatrico") / AR.CARD).read_text(encoding="utf-8")
    adu = (AR.module_dir("adulto") / AR.CARD).read_text(encoding="utf-8")
    assert "VinDr" in ped and "Reprovado no teste externo" in ped and "91%" in ped  # D5.73
    assert "com adaptação local" in ped  # D5.62 / T34
    assert "outra anormalidade" in adu and "61%" in adu  # D5.68
    from tcc_diag.inference import texts as TX

    for c in (ped, adu):  # D5.43, D5.69: a mesma legenda da interface (fonte única, 7.1)
        assert "não diagnóstico" in c and TX.GRADCAM_LEGEND in c


@pytest.mark.parametrize("name,op_file,key", [
    ("pediatrico", "13d_pontos_operacao.json", "coorte_54c"),
    ("adulto", "13e_ponto_operacao.json", None),
])
def test_manifest_matches_frozen_operating_point(name, op_file, key):
    m = _manifest(name)
    op = json.loads((METRICS_DIR / op_file).read_text(encoding="utf-8"))
    frozen = op[key] if key else op
    assert m["ponto_operacao"]["T"] == frozen["T"]
    assert m["ponto_operacao"]["limiar_margem"] == frozen["thr_principal"] == 0.0
    assert m["ponto_operacao"]["fonte"]["sha256"] == AR.sha256_file(METRICS_DIR / op_file)
    assert [w["semente"] for w in m["pesos"]] == [42, 43, 44]
    assert m["entrada"]["contraste"] == "raw" and m["precisao"]["canonica"] == "float32"
    par = m["paridade_experimento"]
    assert par["amp_dentro_de_2_ulp_fp16"] and par["amp_fracao_identica_1e-5"] == 1.0
    assert abs(par["fp32_delta_auc"]) < 1e-3 and par["fp32_decisoes_trocadas"] <= 2


def _all_sha(obj) -> set[str]:
    if isinstance(obj, dict):
        return set().union(*(_all_sha(v) for v in obj.values())) if obj else set()
    if isinstance(obj, list):
        return set().union(*(_all_sha(v) for v in obj)) if obj else set()
    return {obj} if isinstance(obj, str) and re.fullmatch(r"[0-9a-f]{64}", obj) else set()


@pytest.mark.parametrize("key", sorted(MI.MODULES))
def test_card_hashes_match_manifest(key):
    """Todo prefixo de SHA-256 citado num card pertence a um hash do manifesto (D6.5)."""
    d, man, card, _, _ = MI.MODULES[key]
    shas = _all_sha(json.loads((d / man).read_text(encoding="utf-8")))
    text = (d / card).read_text(encoding="utf-8")
    cited = re.findall(r"`([0-9a-f]{16})…`", text)
    assert cited
    # o card cardíaco registra o hash antigo na nota de correção (formato `xxxxxxxx…`, 8 dígitos)
    for c in cited:
        assert any(s.startswith(c) for s in shas), f"{card}: {c} não está no manifesto"


def test_index_is_consistent_with_disk():
    assert MI.check_index() == []
    idx = json.loads(MI.INDEX.read_text(encoding="utf-8"))
    assert idx == MI.build_index()


def test_index_detects_tampering():
    idx = MI.build_index()
    idx["modulos"]["raiox_adulto"]["model_card"]["sha256"] = "0" * 64
    idx["modulos"]["cardiaco_completo"]["pesos"][0]["sha256"] = "1" * 64
    problems = MI.check_index(idx)
    assert any("model_card.md" in p for p in problems)
    assert any("pesos do índice" in p for p in problems)


# ------------------------------------------------------------------ com os artefatos locais


@pytest.mark.parametrize("name", AR.MODULES)
def test_golden_predictions(name):
    if not _weights_present(name):
        pytest.skip("pesos fora do git: execute scripts/export_xray_modules.py")
    g = pd.read_csv(AR.module_dir(name) / AR.GOLDEN)
    if not all((D.CACHE_DIR / p).is_file() for p in g["cache_path"]):
        pytest.skip("cache de 256 px ausente")
    m = _manifest(name)
    assert AR.sha256_file(AR.module_dir(name) / AR.GOLDEN) == m["golden"]["sha256"]
    mod = AR.XrayModule.load(name, "cpu")
    x = torch.stack([PR.to_tensor(read_png(D.CACHE_DIR / p), mod.contrast)
                     for p in g["cache_path"]])
    sm = mod.seed_margins(x)
    tol = m["golden"]["tolerancia_teste"]
    np.testing.assert_allclose(sm, g[[f"margem_s{s}" for s in (42, 43, 44)]], rtol=0, atol=tol)
    preds = mod.decide(sm)
    np.testing.assert_allclose([p.proba for p in preds], g["proba"], rtol=0, atol=tol)
    assert [int(p.positive) for p in preds] == g["alerta"].tolist()
    assert set(g["y"]) == {0, 1} and (g["y"] == 1).sum() == (g["y"] == 0).sum()


def test_pediatric_raw_file_to_prediction():
    """Caminho completo da interface: arquivo JPEG original → `predict_file` (6.1 + 6.2)."""
    if not _weights_present("pediatrico"):
        pytest.skip("pesos fora do git")
    g = pd.read_csv(AR.module_dir("pediatrico") / AR.GOLDEN).iloc[::6]
    if not all((KERMANY_RAW_DIR / k).is_file() for k in g["key"]):
        pytest.skip("Kermany bruto ausente")
    mod = AR.XrayModule.load("pediatrico", "cpu")
    got = [mod.predict_file(KERMANY_RAW_DIR / k)[0].margin for k in g["key"]]
    np.testing.assert_allclose(got, g["margem"], rtol=0, atol=1e-4)


@pytest.mark.parametrize("name", AR.MODULES)
def test_weights_equal_evaluated_checkpoints(name):
    m = _manifest(name)
    src = [PROJECT_ROOT / w["origem"] for w in m["pesos"]]
    if not _weights_present(name) or not all(p.is_file() for p in src):
        pytest.skip("pesos ou checkpoints de treino ausentes")
    d = AR.module_dir(name)
    for w, p in zip(m["pesos"], src, strict=True):
        assert AR.sha256_file(p) == w["origem_sha256"]
        assert AR.same_weights(AR.strip_checkpoint(p),
                               torch.load(d / w["arquivo"], weights_only=True))
