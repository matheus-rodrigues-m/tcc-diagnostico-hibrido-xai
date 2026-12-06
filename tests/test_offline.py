"""Etapa 7.11 (D7.37): a ferramenta funciona sem internet.

Com qualquer conexão de rede para fora do próprio computador bloqueada, os serviços carregam os
modelos e respondem a um caso de cada módulo pela API local.
"""

from __future__ import annotations

import socket

import pytest
from fastapi.testclient import TestClient

from tcc_diag.paths import PROJECT_ROOT

CASOS = PROJECT_ROOT / "casos_teste"
LOCAIS = {"127.0.0.1", "localhost", "::1", "testserver"}


@pytest.fixture
def sem_internet(monkeypatch):
    tentativas: list = []
    original = socket.socket.connect

    def conectar(self, endereco):
        host = endereco[0] if isinstance(endereco, tuple) else str(endereco)
        if host not in LOCAIS:
            tentativas.append(endereco)
            raise OSError(f"teste sem internet: conexão para {endereco} bloqueada")
        return original(self, endereco)

    def resolver(host, *a, **k):
        if host not in LOCAIS:
            tentativas.append(host)
            raise socket.gaierror(f"teste sem internet: DNS de {host} bloqueado")
        return real_getaddrinfo(host, *a, **k)

    real_getaddrinfo = socket.getaddrinfo
    monkeypatch.setattr(socket.socket, "connect", conectar)
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    return tentativas


def test_the_tool_runs_with_the_network_blocked(sem_internet):
    from tcc_diag.web.api import create_app

    app = create_app(device="cpu", preload=False, serve_web=False)
    app.state.models.load()
    assert app.state.models.state == {"raio_x": "pronto", "cardiaco": "pronto"}
    with TestClient(app) as c:
        f = CASOS / "raio_x" / "R02_pneumonia_bacteriana.jpeg"
        r = c.post("/api/raio-x", files={"arquivo": (f.name, f.read_bytes())},
                   data={"idade_anos": "4"})
        assert r.status_code == 200 and r.json()["status"] == "positivo"
        dados = dict(age=63, sex=1, cp=1, trestbps=145, chol=233, fbs=1, restecg=2,
                     thalach=150, exang=0, oldpeak=2.3, slope=3, ca=0, thal=6)
        assert c.post("/api/cardiaco", json=dados).status_code == 200
        assert c.get("/api/modelos").status_code == 200
    assert sem_internet == []
