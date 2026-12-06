"""Etapa 7.12: portão "isto é uma radiografia de tórax?" antes de qualquer análise (D7.38).

**Por quê.** O detector de domínio (7.8b) torna inconclusiva uma radiografia diferente das do
treino, mas continua mostrando a leitura da rede (fechada, "não validada"). Para um arquivo que
nem é radiografia (paisagem, veículo, objeto, bicho, planta), a ferramenta deve recusar a análise
e dizer por quê (pedido do discente no gate da 7.11).

**Como.** Regressão logística sobre traços que a ferramenta já calcula: a média por canal da saída
dos blocos 3, 4 e 6 das 3 redes do módulo pediátrico (936 números), na mesma entrada da análise
(arquivo → `prepare` → tons de cinza 224 px). Escore = probabilidade de ser radiografia; abaixo
do limiar, a análise é recusada.

**Dados e divisão** (fixados em `CRITERIA` antes de qualquer medida):
- radiografias: treino e validação do Kermany e do adulto (RSNA); **o VinDr-PCXR fica inteiro fora
  do treino** e só entra no teste, como hospital nunca visto pelo portão;
- não radiografias: Caltech-101 (101 categorias de objetos, animais, veículos, plantas e uma de
  cenas variadas), dividida **por categoria** (treino, validação e teste com categorias
  diferentes, sorteadas com semente fixa); paisagens da Intel Image Classification **só no
  teste** (tipo de imagem nunca visto pelo portão).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR, RAW_DIR, XRAY_MODELS_DIR

CRITERIA_FILE = METRICS_DIR / "712_criterios_portao.json"        # 1.ª rodada (reprovada)
SUMMARY = METRICS_DIR / "712_portao_resumo.json"
CRITERIA_FILE_R2 = METRICS_DIR / "712_criterios_portao_r2.json"  # 2.ª rodada (traços instáveis)
SUMMARY_R2 = METRICS_DIR / "712_portao_r2_resumo.json"
CRITERIA_FILE_R3 = METRICS_DIR / "712_criterios_portao_r3.json"  # 3.ª rodada (instalada)
SUMMARY_R3 = METRICS_DIR / "712_portao_r3_resumo.json"
FEATURES_FILE = INTERIM_DIR / "712_tracos_portao.npz"   # por imagem: fora do git
GATE_DIR: Path = XRAY_MODELS_DIR / "portao"
NEG_DIR: Path = RAW_DIR / "nao_radiografia"
CALTECH = NEG_DIR / "caltech101" / "caltech-101"
INTEL = NEG_DIR / "intel"
BLOCKS = (3, 4, 6)          # traços extraídos nas rodadas 1 e 2 (por rede: 40 + 80 + 192)
BLOCKS_R3 = (3, 4)          # 3.ª rodada: só os blocos estáveis (por rede: 40 + 80)
PER_NET = 40 + 80 + 192
N_STAB = 500                # C4: fotos e radiografias do teste na amostra de estabilidade
STAB_MIN = 0.998
SEED = 712
SPLIT_FRAC = (0.6, 0.2, 0.2)          # categorias da Caltech: treino, validação, teste
N_POS_TRAIN = {"kermany": 3000, "adulto": 3420}
ACCEPT_VAL = 0.995                     # limiar: aceita ≥ 99,5% das radiografias da validação
ACCEPT_MIN, REJECT_MIN, REJECT_CAT_MIN = 0.995, 0.995, 0.95

CRITERIA = {
    "etapa": "7.12",
    "base": "gate da 7.11: 'Garanta que se mandar imagem que não seja de uma radiografia "
            "(paisagem, veículo, objeto, bicho, planta, etc), a ferramenta aponta que não é "
            "possível realizar a análise por não se tratar de uma radiografia'",
    "tracos": "média por canal da saída dos blocos 3, 4 e 6 de cada uma das 3 redes do módulo "
              "pediátrico (936 números), na entrada da análise (prepare → 224 px em tons de "
              "cinza; cache de 256 px para as radiografias, com paridade da 6.1)",
    "modelo": "padronização + regressão logística L2, C entre 13 valores de 1e-4 a 1e2 por "
              "validação cruzada estratificada de 5 folds (semente 42, AUC), pesos de classe "
              "balanceados",
    "radiografias": {
        "treino": "Kermany (amostra de 3.000 do treino) e adulto RSNA (treino, 3.420)",
        "validacao": "Kermany (validação, 825) e adulto (validação, 560)",
        "teste": "Kermany metade B (312), adulto teste novo (3.000) e VinDr-PCXR inteiro "
                 "(treino, validação e teste; hospital nunca visto pelo portão), além das "
                 "radiografias de casos_teste/",
    },
    "nao_radiografias": {
        "caltech101": f"categorias sorteadas (semente {SEED}): {SPLIT_FRAC[0]:.0%} treino, "
                      f"{SPLIT_FRAC[1]:.0%} validação, {SPLIT_FRAC[2]:.0%} teste; uma categoria "
                      "nunca aparece em dois conjuntos",
        "intel": "paisagens (prédios, floresta, geleira, montanha, mar, rua; seg_test e "
                 "seg_pred): só no teste",
    },
    "limiar": f"o maior escore que aceita ≥ {ACCEPT_VAL:.1%} das radiografias da validação "
              "(Kermany e adulto); abaixo dele, a análise é recusada",
    "aprovacao": {
        "C1": f"no teste, aceita ≥ {ACCEPT_MIN:.1%} das radiografias em cada fonte (Kermany B, "
              "adulto, VinDr)",
        "C2": f"recusa ≥ {REJECT_MIN:.1%} das não radiografias do teste (categorias da Caltech "
              f"nunca vistas e paisagens da Intel), e ≥ {REJECT_CAT_MIN:.0%} em cada categoria",
        "C3": "aceita todas as radiografias de casos_teste/ e recusa as imagens de não "
              "radiografia de casos_teste/",
    },
    "consequencia": "C1–C3 → o portão é instalado e recusa a análise; se algum falhar, não é "
                    "instalado, e a falha é relatada ao discente antes de qualquer ajuste "
                    "(nova rodada exigiria novo pré-registro)",
    "dicom": "independente do portão: DICOM cuja modalidade não é de radiografia (CR, DX, DR, RG, "
             "OT, SC) ou cuja região não é tórax é recusado pelo cabeçalho, em vez do alerta da "
             "7.3",
}


CRITERIA_R2 = {
    "etapa": "7.12, segunda rodada",
    "base": "1.ª rodada reprovada em C1 (radiografias aceitas: Kermany B 99,0%, adulto 97,9%, "
            "VinDr 75,5%; não radiografias recusadas: 100%); o limiar de 99,5% das radiografias "
            "da validação ficou em 0,94, longe da foto de maior escore do teste (0,40). Segunda "
            "rodada aprovada pelo discente ('Aprovado, pode seguir com a segunda rodada')",
    "mudancas": [
        "radiografias do VinDr-PCXR entram no treino (treino oficial, parte 'treino', 5.196) e "
        "na validação (partes 'validacao' e 'fora', 2.532); o teste do VinDr (1.397) fica fora",
        "limiar = ponto médio, em log-odds, entre o maior escore das não radiografias da "
        "validação e o escore que aceita 99,5% das radiografias da validação (as três "
        "fontes); se as classes se sobrepuserem na validação, vale o maior escore das não "
        "radiografias (prioridade: recusar fotos)",
    ],
    "igual_a_1a_rodada": "traços (os mesmos, já extraídos), modelo, divisão das categorias da "
                         "Caltech (semente 712), paisagens da Intel só no teste, casos_teste/ e os "
                         "critérios C1–C3",
    "teste": "Kermany metade B (312), adulto teste novo (3.000), teste oficial do VinDr (1.397), "
             "categorias da Caltech nunca vistas e paisagens da Intel",
    "aprovacao": CRITERIA["aprovacao"],
    "ressalva": "o teste do VinDr já foi visto na 1.ª rodada (só pelos escores do portão, sem "
                "relação com o diagnóstico); não há outro hospital intocado disponível",
    "consequencia": "C1–C3 → o portão é instalado; senão, zona intermediária (recusa abaixo de "
                    "um limiar baixo, alerta entre os dois) volta ao discente",
}


CRITERIA_R3 = {
    "etapa": "7.12, terceira rodada",
    "base": "2.ª rodada aprovada em C1–C3, mas, na integração, os traços do bloco 6 se "
            "mostraram numericamente instáveis para imagens que não são radiografia (mesma foto: "
            "escore 1,0 num lote e 0,06 sozinha; diferença de até 7.630 entre GPU e CPU); a "
            "medida em lote não representava o uso, uma imagem por vez. Terceira rodada aprovada "
            "pelo discente ('Aprovado, pode seguir com a terceira rodada')",
    "mudancas": [
        "traços: só os blocos 3 e 4 de cada uma das 3 redes pediátricas (360 números), os "
        "mesmos do detector de domínio da 7.8b; recortados dos traços já extraídos",
        f"C4 (estabilidade): numa amostra sorteada antes (semente {SEED}) de {N_STAB} não "
        f"radiografias e {N_STAB} radiografias do teste, a decisão do portão é a mesma em pelo "
        f"menos {STAB_MIN:.1%} dos casos entre (a) traços em lote na GPU, como na medida, "
        "(b) uma imagem por vez na GPU e (c) uma imagem por vez na CPU, como no uso",
    ],
    "igual_a_2a_rodada": "radiografias dos três hospitais no treino (teste do VinDr fora), "
                         "divisão da Caltech por categoria, paisagens da Intel só no teste, limiar "
                         "no ponto médio da validação, casos_teste/ e critérios C1–C3",
    "aprovacao": {**CRITERIA["aprovacao"], "C4": "estabilidade, como acima"},
    "ressalva": "o teste já foi visto nas rodadas 1 e 2 (só pelos escores do portão)",
    "consequencia": "C1–C4 → o portão é instalado; senão, zona intermediária volta ao discente",
}


def slice_blocks34(feats: np.ndarray, n_nets: int = 3) -> np.ndarray:
    """Dos traços (3, 4, 6) de cada rede, só os blocos 3 e 4 (os 120 primeiros de cada 312)."""
    f = np.asarray(feats)
    return np.concatenate([f[:, k * PER_NET:k * PER_NET + 120] for k in range(n_nets)], axis=1)


def midpoint_threshold(val_pos: np.ndarray, val_neg: np.ndarray,
                       accept: float = ACCEPT_VAL) -> tuple[float, dict]:
    """Ponto médio em log-odds entre a maior não radiografia e o quantil de aceitação das
    radiografias da validação (2.ª rodada)."""
    lo = float(np.max(val_neg))
    hi = threshold_for(val_pos, accept)
    logit = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
    info = {"maior_nao_radiografia": lo, "quantil_radiografias": hi, "sobreposicao": lo >= hi}
    if lo >= hi:
        return lo, info
    m = (logit(np.clip(lo, 1e-9, 1 - 1e-9)) + logit(np.clip(hi, 1e-9, 1 - 1e-9))) / 2
    return float(1 / (1 + np.exp(-m))), info


# ------------------------------------------------------------------ divisão


def caltech_split(categories: list[str], seed: int = SEED) -> dict[str, str]:
    """{categoria: "treino" | "validacao" | "teste"}, sorteio com semente fixa."""
    cats = sorted(categories)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cats))
    n_tr = round(SPLIT_FRAC[0] * len(cats))
    n_va = round(SPLIT_FRAC[1] * len(cats))
    out = {}
    for rank, i in enumerate(order):
        out[cats[i]] = "treino" if rank < n_tr else "validacao" if rank < n_tr + n_va else "teste"
    return out


def negatives(caltech: Path = CALTECH, intel: Path = INTEL) -> pd.DataFrame:
    """Arquivos de não radiografia com fonte, categoria e conjunto."""
    rows = []
    cats = [d.name for d in sorted(caltech.iterdir()) if d.is_dir()]
    split = caltech_split(cats)
    for c in cats:
        for f in sorted((caltech / c).glob("*")):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                rows.append({"arquivo": str(f), "fonte": "caltech101", "categoria": c,
                             "conjunto": split[c]})
    for parte in ("seg_test/seg_test", "seg_pred/seg_pred"):
        base = intel / parte
        for f in sorted(base.rglob("*.jpg")):
            cat = f.parent.name if f.parent != base else "sem_rotulo"
            rows.append({"arquivo": str(f), "fonte": "intel", "categoria": cat,
                         "conjunto": "teste"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ limiar e critérios


def threshold_for(scores_val_pos: np.ndarray, accept: float = ACCEPT_VAL) -> float:
    """Maior limiar que aceita (escore ≥ limiar) pelo menos `accept` das radiografias."""
    s = np.sort(np.asarray(scores_val_pos, float))
    k = int(np.floor((1 - accept) * len(s) + 1e-12))
    return float(s[min(k, len(s) - 1)])


def verdict(accept_by_source: dict[str, float], reject_overall: float,
            reject_by_category: dict[str, float], cases_ok: bool) -> dict:
    c1 = all(v >= ACCEPT_MIN for v in accept_by_source.values())
    c2 = reject_overall >= REJECT_MIN and all(v >= REJECT_CAT_MIN
                                              for v in reject_by_category.values())
    return {"C1": bool(c1), "C2": bool(c2), "C3": bool(cases_ok),
            "aprovado": bool(c1 and c2 and cases_ok)}


# ------------------------------------------------------------------ artefato


def gate_arrays(clf) -> dict[str, np.ndarray]:
    sc, lr = clf[0], clf[-1]
    return {"media": sc.mean_.astype(np.float64), "escala": sc.scale_.astype(np.float64),
            "coef": lr.coef_.ravel().astype(np.float64),
            "intercepto": np.array([float(lr.intercept_[0])])}


def score(arrays: dict[str, np.ndarray], feats: np.ndarray) -> np.ndarray:
    """Probabilidade de ser radiografia."""
    z = (np.asarray(feats, np.float64) - arrays["media"]) / arrays["escala"]
    m = z @ arrays["coef"] + arrays["intercepto"][0]
    return 1.0 / (1.0 + np.exp(-m))


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_gate(clf, meta: dict, module_manifest_sha: str, root: Path = GATE_DIR,
              blocks: tuple[int, ...] = BLOCKS) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    npz = root / "portao.npz"
    np.savez(npz, **gate_arrays(clf))
    doc = {"arquivo": npz.name, "sha256": _sha(npz), "blocos": list(blocks),
           "modulo_dos_tracos": "pediatrico", "modulo_manifesto_sha256": module_manifest_sha,
           **meta}
    (root / "portao.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return doc


class GateError(RuntimeError):
    pass


def load_gate(module_manifest_sha: str, root: Path = GATE_DIR) -> tuple[dict, dict]:
    """(números, documento); recusa arquivo adulterado ou de outro módulo pediátrico."""
    doc = json.loads((root / "portao.json").read_text(encoding="utf-8"))
    npz = root / doc["arquivo"]
    if _sha(npz) != doc["sha256"]:
        raise GateError("SHA-256 do portão não confere")
    if doc["modulo_manifesto_sha256"] != module_manifest_sha:
        raise GateError("portão treinado com outro módulo pediátrico: refaça a etapa 7.12")
    with np.load(npz, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}, doc
