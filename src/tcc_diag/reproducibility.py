"""Conferência de reprodutibilidade do projeto (etapa 8.3).

Confere, numa máquina qualquer, o que pode ser conferido sem repetir os experimentos:

1. **ambiente:** cada pacote instalado na versão travada no `uv.lock`;
2. **dados** (se estiverem na máquina): SHA-256 dos arquivos do manifesto e contagem das imagens;
3. **modelos:** pesos e manifestos com o SHA-256 do índice (`model_index.check_index`);
4. **resultados:** toda verificação gravada pelos notebooks e scripts (`"checks"`) passou;
5. **pré-registros:** em cada leitura de teste, os critérios foram gravados antes da leitura
   (os horários estão nos próprios resumos; uma inversão é acusada).

A ideia é a da lista de reprodutibilidade de Pineau et al. (2021, JMLR 22(164)): o que o leitor
precisa para refazer e o que ele pode conferir de imediato.
Uso: `python scripts/verificar_reprodutibilidade.py`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import tomllib
from datetime import datetime
from pathlib import Path

from tcc_diag.paths import METRICS_DIR, PROJECT_ROOT

# leituras pré-registradas: (resumo, chave) em ordem que não pode voltar no tempo
CADEIAS: dict[str, list[tuple[str, str]]] = {
    "5.4 avaliação no teste oficial do Kermany": [
        ("11_pontos_operacao", "criado_em"),
        ("11_teste_manifesto", "teste_iniciado_em"),
    ],
    "5.4b primeira remediação": [
        ("11b_criterios", "criado_em"),
        ("11b_remediacao_resumo", "ordem.aceitacao"),
    ],
    "5.4c segunda remediação": [
        ("11c_criterios", "criado_em"),
        ("11c_remediacao_resumo", "ordem.aceitacao"),
    ],
    "5.5 Grad-CAM": [
        ("12_criterios_gradcam", "criado_em"),
        ("12_gradcam_resumo", "ordem.primeiro_resultado"),
    ],
    "5.6 validação externa no RSNA": [
        ("13_criterios_rsna", "criado_em"),
        ("13_pontos_operacao", "criado_em"),
        ("13_teste_manifesto", "teste_iniciado_em"),
    ],
    "5.9b adaptação à coorte": [
        ("13d_criterios_adaptacao", "criado_em"),
        ("13d_pontos_operacao", "criado_em"),
        ("13d_teste_manifesto", "inicio"),
    ],
    "5.9c módulo adulto": [
        ("13e_criterios_adulto", "criado_em"),
        ("13e_ponto_operacao", "criado_em"),
        ("13e_teste_manifesto", "inicio"),
    ],
    "5.9d VinDr-PCXR externo": [
        ("13f_criterios_vindr", "criado_em"),
        ("13f_teste_manifesto", "inicio"),
    ],
    "5.9e VinDr-PCXR adaptado": [
        ("13g_criterios_vindr_adaptacao", "criado_em"),
        ("13g_pontos_operacao", "criado_em"),
        ("13g_teste_manifesto", "inicio"),
    ],
    "5C.2b escolha da rede": [("5c2_criterios", "criado_em"), ("5c2b_rede_resumo", "criado_em")],
    "5C.2c recorte do pulmão": [
        ("5c2c_criterios", "criado_em"),
        ("5c2c_criterios_adendo", "criado_em"),
        ("5c2c_recorte_resumo", "avaliacao_inicio"),
    ],
    "5C.2d aumentação": [
        ("5c2d_criterios", "criado_em"),
        ("5c2d_aumentacao_resumo", "avaliacao_inicio"),
    ],
    "5C.2e modelo final": [("5c2e_criterios", "criado_em"), ("5c2e_final_resumo", "inicio")],
    "5C.3 teste final": [
        ("5c1c_criterios_teste_final", "criado_em"),
        ("5c3_manifesto", "inicio"),
        ("5c3_manifesto", "criado_em"),
        ("5c3_teste_final_resumo", "leitura_inicio"),
    ],
    "7.8b detector de domínio": [
        ("78b_criterios_dominio", "criado_em"),
        ("78b_dominio_resumo", "inicio"),
    ],
    "7.8b detector de domínio, 2.ª rodada": [
        ("78b_criterios_dominio_r2", "criado_em"),
        ("78b_dominio_r2_resumo", "inicio"),
    ],
    "7.8c validação local (VinDr)": [
        ("78c_criterios_validacao_local", "criado_em"),
        ("78c_demo_vindr_dev_pediatrico", "criado_em"),
    ],
    "7.8c.2 adendo (Kermany B)": [
        ("78c2_criterios_adendo", "criado_em"),
        ("78c_demo_kermany_b_pediatrico", "criado_em"),
    ],
    "7.12 portão": [("712_criterios_portao", "criado_em"), ("712_portao_resumo", "inicio")],
    "7.12 portão, 2.ª rodada": [
        ("712_criterios_portao_r2", "criado_em"),
        ("712_portao_r2_resumo", "inicio"),
    ],
    "7.12 portão, 3.ª rodada": [
        ("712_criterios_portao_r3", "criado_em"),
        ("712_portao_r3_resumo", "inicio"),
    ],
}


def _ler(metrics_dir: Path, nome: str) -> dict:
    return json.loads((metrics_dir / f"{nome}.json").read_text(encoding="utf-8"))


def _valor(d: dict, chave: str):
    for parte in chave.split("."):
        d = d[parte]
    return d


def cadeias(metrics_dir: Path = METRICS_DIR) -> list[str]:
    """Problemas de ordem nos pré-registros (lista vazia = todos em ordem)."""
    problemas = []
    for nome, passos in CADEIAS.items():
        anterior = None
        for arquivo, chave in passos:
            try:
                t = datetime.fromisoformat(_valor(_ler(metrics_dir, arquivo), chave))
            except (FileNotFoundError, KeyError) as e:
                problemas.append(f"{nome}: {arquivo}.{chave} ausente ({e})")
                break
            if anterior is not None and t < anterior[1]:
                problemas.append(
                    f"{nome}: {arquivo}.{chave} ({t}) antes de {anterior[0]} ({anterior[1]})"
                )
            anterior = (f"{arquivo}.{chave}", t)
    return problemas


def verificacoes_gravadas(metrics_dir: Path = METRICS_DIR) -> tuple[int, int, list[str]]:
    """(resumos com verificações, verificações, falhas) de todos os `"checks"` gravados."""
    resumos = total = 0
    falhas = []
    for f in sorted(metrics_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            falhas.append(f"{f.name}: JSON ilegível")
            continue
        checks = d.get("checks") if isinstance(d, dict) else None
        if not isinstance(checks, list) or not checks:
            continue
        resumos += 1
        for c in checks:
            total += 1
            if not c.get("ok", False):
                falhas.append(f"{f.name}: {c.get('name', c)}")
    return resumos, total, falhas


def ambiente(lock: Path = PROJECT_ROOT / "uv.lock") -> tuple[int, list[str]]:
    """(pacotes comparados, divergências) entre o instalado e o `uv.lock`."""
    pacotes = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    n, divergentes = 0, []
    for p in pacotes:
        try:
            v = md.version(p["name"])
        except md.PackageNotFoundError:
            continue  # pacote de outra plataforma ou opcional
        n += 1
        if v != p.get("version"):
            divergentes.append(f"{p['name']}: instalado {v}, travado {p.get('version')}")
    return n, divergentes


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def dados(
    manifest: Path = PROJECT_ROOT / "configs" / "data_manifest.json", raiz: Path = PROJECT_ROOT
) -> list[dict]:
    """Estado de cada base do manifesto: "ok", "ausente" (não baixada) ou "divergente"."""
    m = json.loads(manifest.read_text(encoding="utf-8"))
    estado = []
    for base, e in m.items():
        pasta = raiz / e["local_dir"]
        if not pasta.is_dir():
            estado.append(
                {"base": base, "estado": "ausente", "detalhe": f"{e['local_dir']} não existe"}
            )
            continue
        # o manifesto guarda {arquivo: {"sha256": ...}} ou, no RSNA, {arquivo: sha256}
        esperado = {
            n: (i["sha256"] if isinstance(i, dict) else i)
            for n, i in (e.get("files") or {}).items()
        }
        erros = [
            n for n, h in esperado.items() if not (pasta / n).is_file() or _sha256(pasta / n) != h
        ]
        if "counts" in e:  # imagens do Kermany por parte/classe
            for parte, n in e["counts"].items():
                achadas = len(list((pasta / parte).glob("*.jpeg")))
                if achadas != n:
                    erros.append(f"{parte}: {achadas} imagens, esperadas {n}")
        if "n_train_dicoms" in e:
            achadas = len(list((pasta / "stage_2_train_images").glob("*.dcm")))
            if achadas != e["n_train_dicoms"]:
                erros.append(
                    f"stage_2_train_images: {achadas} DICOM, esperados {e['n_train_dicoms']}"
                )
        estado.append(
            {
                "base": base,
                "estado": "divergente" if erros else "ok",
                "detalhe": "; ".join(erros) or "SHA-256 e contagens conferem",
            }
        )
    return estado


def modelos() -> list[str]:
    """Problemas nos artefatos dos modelos (pesos ausentes ou com outro SHA-256)."""
    from tcc_diag import model_index as MI

    return MI.check_index(require_weights=True)
