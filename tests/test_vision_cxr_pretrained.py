"""Rede pré-treinada em radiografias (TorchXRayVision) e protocolo da Fase 5C.2."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torchxrayvision as xrv

from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import hospital_shift as HS
from tcc_diag.vision.data import to_model_input
from tcc_diag.vision.models import HEAD_NAME, XRAY_PRETRAINED, build_model, split_parameters

HAS_WEIGHTS = (CP.CACHE_DIR / CP.WEIGHTS_FILE).exists()


def test_input_matches_the_library_normalization():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (2, 224, 224)).astype(np.uint8)
    ours = CP.to_xrv_range(torch.stack([to_model_input(torch.from_numpy(i).float()[None] / 255)
                                        for i in img]))
    lib = torch.from_numpy(np.stack([xrv.utils.normalize(i, 255) for i in img]))[:, None]
    assert ours.shape == (2, 1, 224, 224)
    torch.testing.assert_close(ours, lib, atol=2e-3, rtol=0)
    assert ours.min() >= -1024 and ours.max() <= 1024


def test_zero_shot_margin_is_the_library_pneumonia_logit():
    torch.manual_seed(0)
    base = CP.load_base(pretrained=False).eval()
    zs = CP.XrvZeroShot(base).eval()
    x = torch.randn(3, 3, 224, 224)
    with torch.inference_mode():
        out = zs(x)
        lib = base.classifier(base.features2(CP.to_xrv_range(x)))
    i = xrv.datasets.default_pathologies.index("Pneumonia")
    assert out.shape == (3, 2) and torch.all(out[:, 0] == 0)
    torch.testing.assert_close(out[:, 1] - out[:, 0], lib[:, i])


def test_pretrained_arch_plugs_into_the_project_training_code():
    m = build_model(XRAY_PRETRAINED, pretrained=False, dropout=0.3).eval()
    assert isinstance(m, CP.XrvNet) and HEAD_NAME[XRAY_PRETRAINED] == "classifier"
    backbone, head = split_parameters(m, "classifier")
    assert len(head) == 2 and len(backbone) > 100
    with torch.inference_mode():
        out = m(torch.randn(2, 3, 224, 224))
        emb = m.embed(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 2) and emb.shape == (2, CP.N_FEATURES)
    assert torch.all(out == 0)  # cabeça começa zerada, como nas outras redes do projeto


def test_excluded_weights_and_pretraining_sets_are_documented():
    assert "resnet50-res512-all" in CP.EXCLUDED_WEIGHTS
    assert CP.WEIGHTS not in CP.EXCLUDED_WEIGHTS
    assert all(s not in " ".join(CP.PRETRAIN_SETS) for s in ("Kermany", "VinDr"))
    assert xrv.models.model_urls[CP.WEIGHTS]["weights_url"].endswith(CP.WEIGHTS_FILE)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="peso da TorchXRayVision não baixado")
def test_weights_hash_is_checked(monkeypatch):
    assert CP.sha256(CP.CACHE_DIR / CP.WEIGHTS_FILE) == CP.WEIGHTS_SHA256
    base = CP.load_base()
    assert base.op_threshs is None and list(base.pathologies)[8] == "Pneumonia"
    monkeypatch.setattr(CP, "WEIGHTS_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256"):
        CP.load_base()


def test_protocol_reads_no_test_set_and_orders_candidates():
    assert HS.CANDIDATES_NET == ("Z", "L", "R", "F")
    assert HS.CRITERIA["etapas"]["5C.2b"]["ordem"] == " < ".join(HS.CANDIDATES_NET)
    assert set(HS.CRITERIA["avaliacao"]) >= set(HS.DIRECTIONS)
    with pytest.raises(ValueError):
        HS.direction_sets({}, "K→K")


def test_loho_sets_are_the_expected_disjoint_validation_sets():
    try:
        S = HS.loho_sets()
    except FileNotFoundError:
        pytest.skip("tabelas locais de dados ausentes")
    assert {k: len(v) for k, v in S.items()} == HS.EXPECTED_SIZES
    paths = {k: set(v["cache_path"]) for k, v in S.items()}
    keys = list(paths)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            assert not paths[keys[a]] & paths[keys[b]], (keys[a], keys[b])
    for d in HS.DIRECTIONS:
        P = HS.direction_sets(S, d)
        assert P["treino"]["origem"].iloc[0] == P["parada"]["origem"].iloc[0]
        assert P["medida"]["origem"].iloc[0] != P["treino"]["origem"].iloc[0]
    # nenhum conjunto de teste: nem a metade B do Kermany nem o teste do VinDr
    assert not any("test" in str(p) for p in paths["v_validacao"] | paths["v_treino"])


def test_f_recipe_differs_from_r_only_in_the_network():
    from tcc_diag.vision import vindr_adapt as VA

    for d in HS.DIRECTIONS:
        f = HS.f_config(d, 42).to_dict()
        r = VA.make_config("vindr", 42).to_dict()
        diff = {k for k in f if f[k] != r[k]}
        assert diff == {"arch", "dataset", "init"}, diff
        assert f["arch"] == XRAY_PRETRAINED and HS.f_run_dir(d, 42).name.startswith("F_")


def test_selection_rule_two_validations_prefers_the_simplest_equivalent():
    rng = np.random.default_rng(0)
    ys = {d: np.r_[np.zeros(300, int), np.ones(100, int)] for d in HS.DIRECTIONS}

    def marg(sep, k=1):
        return {d: np.stack([ys[d] * sep + rng.normal(size=400) for _ in range(k)], 1)
                for d in HS.DIRECTIONS}

    M = {"Z": {d: v[:, 0] for d, v in marg(0.2).items()}, "L": marg(1.50), "R": marg(1.52, 3),
         "F": marg(1.55, 3)}
    res = HS.select(M, ys, n_boot=300)
    assert list(res["candidato"]) == ["Z", "L", "R", "F"]
    assert res["escolhido"].sum() == 1
    assert not res.loc[res["candidato"] == "Z", "equivalente"].item()
    best = res.loc[res["melhor"]].iloc[0]
    chosen = res.loc[res["escolhido"]].iloc[0]
    assert chosen["nota"] >= best["nota"] - (best["nota"] - best["limiar_1ep"]) - 1e-12
    assert res["candidato"].tolist().index(chosen["candidato"]) <= \
        res["candidato"].tolist().index(best["candidato"])
    for _, r in res.iterrows():
        assert abs(r["nota"] - (r["auc_K→V"] + r["auc_V→K"]) / 2) < 1e-12
