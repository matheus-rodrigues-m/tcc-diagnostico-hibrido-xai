"""Etapa 7.6: API local da interface web (FastAPI) sobre a camada de serviço."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tcc_diag.inference import texts as TX
from tcc_diag.paths import PROJECT_ROOT
from tcc_diag.web.api import create_app

CASES = PROJECT_ROOT / "casos_teste"
C01 = dict(age=63, sex=1, cp=1, trestbps=145, chol=233, fbs=1, restecg=2, thalach=150,
           exang=0, oldpeak=2.3, slope=3, ca=0, thal=6)


@pytest.fixture(scope="module")
def client():
    app = create_app(device="cpu", preload=False, serve_web=False)
    app.state.models.load()  # síncrono nos testes
    with TestClient(app) as c:
        yield c


def _decode(data_url: str) -> np.ndarray:
    assert data_url.startswith("data:image/png;base64,")
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))))


def test_status_reports_ready_models_and_integrity(client):
    s = client.get("/api/status").json()
    assert s["modelos"] == {"raio_x": "pronto", "cardiaco": "pronto"}
    assert s["dispositivo"] == "CPU" and s["integridade_ok"] is True


def test_status_while_loading_and_503():
    app = create_app(preload=False, serve_web=False)
    with TestClient(app) as c:
        assert c.get("/api/status").json()["modelos"]["raio_x"] == "carregando"
        r = c.post("/api/cardiaco", json=C01)
        assert r.status_code == 503 and "carregando" in r.json()["mensagem"]


def test_content_is_the_single_source_of_texts(client):
    c = client.get("/api/conteudo").json()
    assert c["aviso"] == TX.DISCLAIMER and c["gradcam_legenda"] == TX.GRADCAM_LEGEND
    assert c["saidas_raio_x"]["adulto"]["positivo"] == TX.XRAY_OUTPUT["adulto"][0]


def test_heart_fields_metadata(client):
    d = client.get("/api/cardiaco/campos").json()
    assert len(d["campos"]) == 13 and d["grupos"][0] == "Paciente"
    f = {x["campo"]: x for x in d["campos"]}
    assert f["trestbps"]["tipo"] == "numero" and (f["trestbps"]["min"], f["trestbps"]["max"]) \
        == (60, 260) and f["trestbps"]["unidade"] == "mmHg"
    assert [o["rotulo"] for o in f["cp"]["opcoes"]][0] == "angina típica"
    assert f["ca"]["opcional"] and f["ca"]["opcoes"][1]["rotulo"] == "1 vaso"
    assert all(x["ajuda"] for x in d["campos"])


def test_heart_prediction_and_errors(client):
    r = client.post("/api/cardiaco", json=C01).json()
    assert r["model"] == "completo" and round(r["probability"], 2) == 0.38
    assert r["zone"] == "indeterminado" and len(r["top3"]) == 3
    bad = client.post("/api/cardiaco", json={**C01, "trestbps": 20})
    assert bad.status_code == 422 and bad.json()["campos"] == ["trestbps"]
    assert "intervalo aceito" in bad.json()["mensagem"]


def test_xray_file_preview_reads_dicom_age(client):
    # radiografia real (RSNA, R13): uma imagem sintética seria recusada pelo portão (7.12)
    from pydicom import dcmread

    ds = dcmread(CASES / "raio_x" / "R13_adulto_normal_PA_rsna.dcm")
    ds.PatientAge = "41"
    buf = io.BytesIO()
    ds.save_as(buf)
    data = buf.getvalue()
    r = client.post("/api/raio-x/arquivo", files={"arquivo": ("x.dcm", data)}).json()
    assert r["formato"] == "dicom" and r["idade_dicom"] == 41
    assert _decode(r["imagem"]).shape == (256, 256)


def test_xray_analysis_returns_images_and_result(client):
    p = CASES / "raio_x" / "R02_pneumonia_bacteriana.jpeg"
    if not p.is_file():
        pytest.skip("casos de teste ausentes")
    r = client.post("/api/raio-x", files={"arquivo": (p.name, p.read_bytes())},
                    data={"idade_anos": 4, "idade_meses": 0})
    assert r.status_code == 200
    d = r.json()
    exp = next(c for c in json.loads((CASES / "resultados_esperados.json").read_text(
        encoding="utf-8"))["raio_x"] if c["id"] == "R02")["esperado"]
    assert d["output_text"] == exp["resultado"]
    assert d["probability"] == pytest.approx(exp["probabilidade"], abs=1e-3)
    assert _decode(d["imagem"]).shape == (256, 256)
    layer = _decode(d["mapa"])
    assert layer.shape == (256, 256, 4) and layer[..., 3].max() > 0
    assert "image_256" not in d


@pytest.mark.parametrize("files,data,expect", [
    ({"arquivo": ("x.png", b"nao e imagem")}, {"idade_anos": 3}, "Arquivo não reconhecido"),
    ({"arquivo": ("x.png", b"")}, {"idade_anos": 3}, "O arquivo está vazio"),
    (None, {"idade_anos": 3}, "Arquivo: valor ausente"),
    ({"arquivo": ("x.png", b"x")}, {"idade_anos": "abc"}, "Idade (anos): valor ausente"),
])
def test_xray_errors_in_portuguese(client, files, data, expect):
    r = client.post("/api/raio-x", files=files, data=data)
    assert r.status_code == 422 and r.json()["mensagem"].startswith(expect)


@pytest.mark.parametrize("content,expect", [(b"nao e imagem", "Arquivo não reconhecido"),
                                            (b"", "O arquivo está vazio")])
def test_xray_preview_errors_in_portuguese(client, content, expect):
    """A pré-visualização chama a leitura direto (sem o serviço): o erro da leitura também
    precisa virar 422 em português, não 500 (achado ao ligar a interface na 7.8)."""
    r = client.post("/api/raio-x/arquivo", files={"arquivo": ("x.png", content)})
    assert r.status_code == 422 and r.json()["mensagem"].startswith(expect)


def test_xray_negative_age_rejected(client):
    p = CASES / "raio_x" / "R01_crianca_normal.jpeg"
    r = client.post("/api/raio-x", files={"arquivo": (p.name, p.read_bytes())},
                    data={"idade_anos": -2})
    assert r.status_code == 422 and r.json()["campos"] == ["age"]


def test_upload_size_limit(client, monkeypatch):
    import tcc_diag.web.api as A

    monkeypatch.setattr(A, "MAX_UPLOAD_MB", 0)
    r = client.post("/api/raio-x/arquivo", files={"arquivo": ("x.png", b"12345")})
    assert r.status_code == 413


def test_models_overview_and_cards(client):
    d = client.get("/api/modelos").json()
    assert [m["id"] for m in d["modulos"]] == ["raiox_pediatrico", "raiox_adulto",
                                              "cardiaco_completo", "cardiaco_reduzido"]
    assert all(0.5 < m["desempenho"]["auc"] <= 1 for m in d["modulos"])
    assert 0.9 < d["lime"]["spearman_global"] < 1
    card = client.get("/api/modelos/raiox_pediatrico/ficha").json()["markdown"]
    assert card.startswith("# Model card")
    # 7.11: o resumo para o clínico não mostra códigos internos nem jargão (a ficha mostra)
    resumo = json.dumps(d["modulos"], ensure_ascii=False)
    for codigo in ("D5.73", "D5C.12", "5.9b", "5.9e", "metade B", "teste_novo", "(D4.3)"):
        assert codigo not in resumo, codigo
    assert "D5.73" in card
    assert client.get("/api/modelos/xyz/ficha").status_code == 404


@pytest.mark.parametrize("bruto,limpo", [
    ("reprovado no VinDr-PCXR (D5.73). Nenhuma", "Reprovado no VinDr-PCXR. Nenhuma"),
    ("ao VinDr (5.9e, D5.83) e a receita", "Ao VinDr e a receita"),
    ("(rede: AUC 0,768 e 0,823; D5C.12).", "(rede: AUC 0,768 e 0,823)."),
    ("Kermany, metade B (com adaptação local; 5.9b)",
     "Kermany, metade do teste oficial (com adaptação local)"),
    ("RSNA teste_novo, adultos (5.9c)", "RSNA teste novo, adultos"),
    ("normal (D4.3); outras", "Normal; outras"),
])
def test_plain_removes_internal_codes(bruto, limpo):
    from tcc_diag.web.api import plain
    assert plain(bruto) == limpo


def test_examples_only_public_files(client):
    d = client.get("/api/exemplos").json()
    assert d["raio_x"] and all("rsna" not in e["arquivo"] for e in d["raio_x"])
    assert {e["id"] for e in d["cardiaco"]} == {"C01", "C02", "C03", "C05"}
    ok = client.get(f"/api/exemplos/raio-x/{d['raio_x'][0]['arquivo']}")
    assert ok.status_code == 200 and ok.content[:2] == b"\xff\xd8"  # JPEG
    assert client.get("/api/exemplos/raio-x/..%2F..%2Fpyproject.toml").status_code == 404
    assert client.get("/api/exemplos/raio-x/R12_adulto_opacidade_AP_rsna.dcm").status_code == 404


def test_no_telemetry_exporter_configured():
    """O FastAPI traz o `opentelemetry-api`, que sozinho não exporta nada (D7.18)."""
    from opentelemetry import trace

    assert type(trace.get_tracer_provider()).__name__ in ("ProxyTracerProvider",
                                                          "NoOpTracerProvider")
    import importlib.util

    assert importlib.util.find_spec("opentelemetry.sdk") is None


def test_light_imports_keep_the_same_definitions():
    """Os módulos leves da 7.6 (rótulos, erro de imagem, ordem das variáveis) são os mesmos
    objetos usados no treino e na avaliação."""
    from tcc_diag.inference import schemas
    from tcc_diag.tabular import explain, labels, preprocessing
    from tcc_diag.vision import input_errors, prepare

    assert schemas.FEATURES == preprocessing.FEATURES
    assert explain.FEATURE_LABELS is labels.FEATURE_LABELS and explain.CODES is labels.CODES
    assert prepare.InvalidImageError is input_errors.InvalidImageError


def test_api_module_imports_fast():
    """A API precisa responder logo ao iniciar para mostrar "carregando" (heurística 1 da beta):
    importar `tcc_diag.web.api` não pode carregar torch, CatBoost nem SHAP."""
    import subprocess
    import sys

    code = ("import sys, tcc_diag.web.api; "
            "print(sorted(m for m in ('torch', 'catboost', 'shap', 'sklearn') "
            "if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ------------------------------------------------------------------ nível dos alertas (7.8)


def test_every_warning_template_has_a_level_and_title():
    from tcc_diag.inference import texts as TX

    only_notes = {"direcao_a_favor", "direcao_contra", "calibracao", "contribuicoes",
                  "limiar_local"}
    keys = (set(TX.XRAY_WARNINGS) | set(TX.HEART_WARNINGS)) - only_notes
    assert keys == set(TX.WARNING_META)
    assert {lvl for lvl, _ in TX.WARNING_META.values()} == {"alerta", "atencao"}


@pytest.mark.parametrize(("key", "fields"), [
    ("populacao_pediatrico", {}), ("saida_adulto", {}),
    ("idade_fora_pediatrico", {"idade": "9 anos"}),
    ("idade_dicom", {"idade": "4 anos", "dicom": "41 anos"}),
    ("desacordo", {}),
    ("proporcao", {"valor": "2,11", "lo": "0,93", "hi": "1,65"}), ("bordas", {"lados": "em cima"}),
    ("reduzido", {}), ("baixo_risco", {}),
    ("fora_do_treino", {"nome": "colesterol", "valor": "600 mg/dL", "lo": "126", "hi": "564"}),
])
def test_formatted_warnings_are_recognized(key, fields):
    from tcc_diag.inference import texts as TX
    from tcc_diag.web.api import alerts

    text = {**TX.XRAY_WARNINGS, **TX.HEART_WARNINGS}[key].format(**fields)
    suffix = TX.XRAY_WARNINGS["direcao_contra"] if key in ("proporcao", "bordas") else ""
    (a,) = alerts([text + suffix])
    assert a["chave"] == key and (a["nivel"], a["titulo"]) == TX.WARNING_META[key]
    assert a["texto"] == text + suffix


def test_responses_carry_classified_alerts(client):
    r = client.post("/api/cardiaco", json={"age": 53, "sex": 0, "cp": 3, "trestbps": 128,
                                           "chol": 216, "fbs": 0, "restecg": 2, "thalach": 115,
                                           "exang": 0, "oldpeak": 0, "slope": 1, "ca": 0})
    d = r.json()
    assert [a["texto"] for a in d["alertas"]] == d["warnings"]
    assert {a["chave"] for a in d["alertas"]} == {"reduzido", "baixo_risco"}


@pytest.mark.parametrize(("p", "shown"), [
    (0.0, "< 1%"), (0.0099, "< 1%"), (0.01, "1%"), (0.382, "38%"), (0.385, "39%"),
    (0.5, "50%"), (0.99, "99%"), (0.9901, "> 99%"), (1.0, "> 99%"),
])
def test_probability_is_never_shown_as_certain(p, shown):
    """D7.21: nunca "0%" nem "100%"; os mesmos casos estão em web/src/lib/format.test.ts."""
    from tcc_diag.inference.texts import format_probability

    assert format_probability(p) == shown


def test_evidence_figures_are_allowlisted(client):
    figs = client.get("/api/modelos").json()["figuras"]
    from tcc_diag.web.api import EVIDENCE_FIGURES

    assert {f["nome"] for f in figs} <= set(EVIDENCE_FIGURES)
    for f in figs:
        r = client.get(f"/api/figuras/{f['nome']}")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    for bad in ("..%2F..%2Fpyproject.toml", "outra.png", "08_r02.png"):
        assert client.get(f"/api/figuras/{bad}").status_code == 404


# ------------------------------------------------------------------ interface servida (7.8)


def test_spa_is_served_with_deep_links():
    import tcc_diag.web.api as A

    if not (A.WEB_DIST / "index.html").is_file():
        pytest.skip("interface não compilada (web/dist)")
    c = TestClient(A.create_app(preload=False))
    for path in ("/", "/raio-x", "/risco-cardiaco", "/modelos", "/nao-existe"):
        r = c.get(path)
        assert r.status_code == 200 and '<div id="root">' in r.text, path
    asset = next((A.WEB_DIST / "assets").glob("*.js")).name
    assert c.get(f"/assets/{asset}").status_code == 200
    assert c.get("/api/status").json()["modelos"]  # a API continua respondendo
    assert c.get("/..%2Fpyproject.toml").status_code in (200, 404)
    assert "uv" not in c.get("/..%2Fpyproject.toml").text  # nada fora de web/dist


def test_missing_build_shows_instructions(monkeypatch, tmp_path):
    import tcc_diag.web.api as A

    monkeypatch.setattr(A, "WEB_DIST", tmp_path / "dist")
    r = TestClient(A.create_app(preload=False)).get("/")
    assert r.status_code == 503 and "npm run build" in r.text


def test_hospitals_and_rejected_profile_over_the_api(client):
    h = client.get("/api/hospitais").json()
    ids = {x["id"] for x in h["hospitais"]}
    assert {"demo_kermany_b", "demo_vindr_dev"} <= ids and h["problemas"] == []
    img = (CASES / "raio_x").glob("*.jp*g")
    f = next(img)
    r = client.post("/api/raio-x", files={"arquivo": (f.name, f.read_bytes())},
                    data={"idade_anos": "3", "hospital": "demo_vindr_dev"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "nao_usar"
    assert body["probability"] is None and body["mapa"] is None
    assert body["alertas"][0]["chave"] == "hospital_nao_usar"
    r = client.post("/api/raio-x", files={"arquivo": (f.name, f.read_bytes())},
                    data={"idade_anos": "3", "hospital": "inexistente"})
    assert r.status_code == 422 and r.json()["campos"] == ["hospital"]
    r = client.post("/api/raio-x", files={"arquivo": (f.name, f.read_bytes())},
                    data={"idade_anos": "3", "hospital": "demo_kermany_b"})
    body = r.json()
    prof = json.loads((PROJECT_ROOT / "models" / "hospitais" / "demo_kermany_b_pediatrico.json")
                      .read_text(encoding="utf-8"))
    assert body["site"]["perfil_usado"] and body["threshold"] == prof["limiar_local"]
    assert body["module_threshold"] == 0.0
    assert 0 < body["limiar_probabilidade"] < 1


def test_not_a_radiograph_is_refused_on_preview_and_analysis(client):
    """7.12: imagem que não é radiografia é recusada já na leitura do arquivo e na análise."""
    for nome, motivo in (("R23_veiculo_sintetico.png", "não parece uma radiografia de tórax"),
                         ("R17_tomografia_sintetica.dcm", "modalidade CT")):
        f = CASES / "raio_x" / nome
        r = client.post("/api/raio-x/arquivo", files={"arquivo": (f.name, f.read_bytes())})
        assert r.status_code == 422 and motivo in r.json()["mensagem"]
        r = client.post("/api/raio-x", files={"arquivo": (f.name, f.read_bytes())},
                        data={"idade_anos": "4"})
        assert r.status_code == 422 and motivo in r.json()["mensagem"]
