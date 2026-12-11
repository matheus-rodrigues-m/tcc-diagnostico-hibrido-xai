"""Etapa 8.3: a conferência de reprodutibilidade passa no repositório e acusa os problemas."""

import hashlib
import json

from tcc_diag import reproducibility as R
from tcc_diag.paths import METRICS_DIR


def test_repository_passes():
    assert R.cadeias() == []
    resumos, total, falhas = R.verificacoes_gravadas()
    assert resumos >= 30 and total >= 300 and falhas == []
    n, div = R.ambiente()
    assert n > 100 and div == []


def test_chain_catches_reading_before_criteria(tmp_path):
    """Copia os resumos de uma cadeia e inverte a ordem: a conferência tem de acusar."""
    for nome, _ in R.CADEIAS["5.9d VinDr-PCXR externo"]:
        (tmp_path / f"{nome}.json").write_text(
            (METRICS_DIR / f"{nome}.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    m = json.loads((tmp_path / "13f_teste_manifesto.json").read_text(encoding="utf-8"))
    m["inicio"] = "2026-11-01T00:00:00"  # leitura "antes" dos critérios
    (tmp_path / "13f_teste_manifesto.json").write_text(json.dumps(m), encoding="utf-8")
    probs = [p for p in R.cadeias(tmp_path) if p.startswith("5.9d")]
    assert len(probs) == 1 and "antes de 13f_criterios_vindr.criado_em" in probs[0]


def test_failed_check_is_reported(tmp_path):
    (tmp_path / "x_resumo.json").write_text(
        json.dumps({"checks": [{"name": "a", "ok": True}, {"name": "b", "ok": False}]}),
        encoding="utf-8",
    )
    (tmp_path / "sem_checks.json").write_text("{}", encoding="utf-8")
    assert R.verificacoes_gravadas(tmp_path) == (1, 2, ["x_resumo.json: b"])


def test_data_states(tmp_path):
    (tmp_path / "base").mkdir()
    conteudo = b"303 pacientes"
    (tmp_path / "base" / "a.csv").write_bytes(conteudo)
    man = {
        "boa": {
            "local_dir": "base",
            "files": {"a.csv": {"sha256": hashlib.sha256(conteudo).hexdigest()}},
        },
        "alterada": {"local_dir": "base", "files": {"a.csv": "0" * 64}},
        "nao_baixada": {"local_dir": "falta", "files": {}},
    }
    (tmp_path / "m.json").write_text(json.dumps(man), encoding="utf-8")
    estado = {d["base"]: d["estado"] for d in R.dados(tmp_path / "m.json", tmp_path)}
    assert estado == {"boa": "ok", "alterada": "divergente", "nao_baixada": "ausente"}


def test_limitations_doc_covers_every_threat():
    """LIMITACOES_E_AMEACAS.md cobre toda ameaça T registrada nas NOTAS (§3)."""
    import re

    from tcc_diag.paths import PROJECT_ROOT

    notas = (PROJECT_ROOT / "NOTAS_ARTIGO.md").read_text(encoding="utf-8")
    secao = notas.split("## 3. Ameaças à validade")[1].split("\n## 4.")[0]
    registradas = {int(t) for t in re.findall(r"^\| T(\d+) \|", secao, flags=re.M)}
    doc = (PROJECT_ROOT / "LIMITACOES_E_AMEACAS.md").read_text(encoding="utf-8")
    citadas = {int(t) for linha in doc.splitlines() if linha.startswith("| T")
               for t in re.findall(r"T(\d+)", linha.split("|")[1])}
    assert registradas and registradas == citadas, (registradas - citadas, citadas - registradas)
    assert f"Síntese das {len(registradas)} ameaças" in doc
