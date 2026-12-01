"""Índice dos artefatos da ferramenta, `models/manifest.json` (etapa 6.2, D6.6).

Um só arquivo lista os quatro módulos (cardíaco completo e reduzido; raio-X pediátrico e adulto)
com o SHA-256 de cada manifesto, *model card*, predições de referência e arquivo de pesos. A
interface (Fase 7) lê o índice para saber o que carregar; `check_index` confere tudo contra o
disco (Sculley et al. 2015, p. 8: reprodutibilidade).

Os pesos ficam fora do git (pesados; regeneráveis pelos scripts): `check_index` só os confere
quando existem. Manifestos, cards e predições de referência são versionados e sempre conferidos.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tcc_diag.paths import HEART_MODELS_DIR, MODELS_DIR, PROJECT_ROOT, XRAY_MODELS_DIR

INDEX = MODELS_DIR / "manifest.json"

# módulo → (pasta, manifesto, card, predições de referência, tipo)
MODULES: dict[str, tuple[Path, str, str, str, str]] = {
    "cardiaco_completo": (HEART_MODELS_DIR, "manifest.json", "model_card.md",
                          "golden_predictions.csv", "tabular"),
    "cardiaco_reduzido": (HEART_MODELS_DIR, "manifest_reduzido.json", "model_card_reduzido.md",
                          "golden_predictions_reduzido.csv", "tabular"),
    "raiox_pediatrico": (XRAY_MODELS_DIR / "pediatrico", "manifest.json", "model_card.md",
                         "golden_predictions.csv", "raio-x"),
    "raiox_adulto": (XRAY_MODELS_DIR / "adulto", "manifest.json", "model_card.md",
                     "golden_predictions.csv", "raio-x"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path) -> str:
    return p.resolve().relative_to(PROJECT_ROOT).as_posix()


def weight_files(manifest: dict) -> list[dict]:
    """Arquivos de pesos declarados no manifesto (formato cardíaco ou de raio-X)."""
    if "pesos" in manifest:
        return [{"arquivo": w["arquivo"], "sha256": w["sha256"]} for w in manifest["pesos"]]
    return [{"arquivo": manifest["artifact"]["file"], "sha256": manifest["artifact"]["sha256"]}]


def build_index() -> dict:
    mods = {}
    for key, (d, man, card, golden, kind) in MODULES.items():
        m = json.loads((d / man).read_text(encoding="utf-8"))
        mods[key] = {
            "tipo": kind,
            "pasta": _rel(d),
            "manifesto": {"arquivo": man, "sha256": sha256_file(d / man)},
            "model_card": {"arquivo": card, "sha256": sha256_file(d / card)},
            "predicoes_referencia": {"arquivo": golden, "sha256": sha256_file(d / golden)},
            "pesos": weight_files(m),
        }
    return {"descricao": "Índice dos artefatos da ferramenta (etapa 6.2). Pesos fora do git; "
                         "regeneráveis por scripts/train_heart_final.py e "
                         "scripts/export_xray_modules.py.",
            "modulos": mods}


def write_index(path: Path = INDEX) -> dict:
    idx = build_index()
    path.write_text(json.dumps(idx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return idx


def check_index(idx: dict | None = None, require_weights: bool = False) -> list[str]:
    """Lista de problemas (vazia = índice coerente com o disco)."""
    idx = idx or json.loads(INDEX.read_text(encoding="utf-8"))
    problems = []
    if set(idx["modulos"]) != set(MODULES):
        problems.append(f"módulos do índice {sorted(idx['modulos'])} ≠ {sorted(MODULES)}")
    for key, e in idx["modulos"].items():
        d = PROJECT_ROOT / e["pasta"]
        for part in ("manifesto", "model_card", "predicoes_referencia"):
            p = d / e[part]["arquivo"]
            if not p.is_file():
                problems.append(f"{key}: {p.name} ausente")
            elif sha256_file(p) != e[part]["sha256"]:
                problems.append(f"{key}: SHA-256 de {p.name} difere do índice")
        man = json.loads((d / e["manifesto"]["arquivo"]).read_text(encoding="utf-8"))
        if weight_files(man) != e["pesos"]:
            problems.append(f"{key}: pesos do índice diferem do manifesto")
        for w in e["pesos"]:
            p = d / w["arquivo"]
            if p.is_file():
                if sha256_file(p) != w["sha256"]:
                    problems.append(f"{key}: SHA-256 de {p.name} difere do manifesto")
            elif require_weights:
                problems.append(f"{key}: {p.name} ausente")
    return problems
