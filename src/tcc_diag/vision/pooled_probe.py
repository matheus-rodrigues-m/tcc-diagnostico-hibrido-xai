"""Fase 5C.2e: a receita vencedora (Lj) treinada com Kermany + VinDr e o seu limiar.

**Regra congelada em 2026-12-04** (`5c2_criterios.json`, etapa 5C.2e): "receita vencedora
treinada com Kermany + VinDr (treinos somados; parada na soma das validações); limiar = o menor
entre os dois limiares que dão sensibilidade ≥ 0,90 em cada validação".

**Leitura operacional para Lj** (congelada em `5c2e_criterios.json` antes de extrair traços):
- a sonda linear não tem parada antecipada: o C é escolhido por validação cruzada no treino
  somado, exatamente como em L e Lj (5C.2b–5C.2d). As duas validações não entram no ajuste;
  servem só para o limiar e para as medidas descritivas;
- limiar de cada hospital = a **maior** margem t com sensibilidade(t) ≥ 0,90 na sua validação
  (a k-ésima maior margem dos positivos, k = ⌈0,90 · positivos⌉); limiar final = o menor dos
  dois, que garante a meta nas duas validações (Zech et al. 2018, p. 6, fixam o limiar pela
  sensibilidade-alvo em cada conjunto, como numa triagem);
- AUC sempre **por hospital**, nunca nas validações somadas: com prevalências diferentes, a AUC
  somada premia o modelo que reconhece o hospital (Zech et al. 2018, p. 8 e p. 11: 0,931 somada
  contra 0,805 e 0,733 em cada hospital; um modelo que só usa a prevalência do hospital chega a
  0,861). O valor desse modelo trivial nas nossas validações é relatado para dar a escala.

**Artefato.** A sonda é guardada como números (`.npz`: média e escala do padronizador,
coeficientes, intercepto) e não como objeto Python serializado, para que carregar o modelo nunca
execute código do arquivo; o `.json` ao lado registra o SHA-256 do `.npz`, os pesos da
TorchXRayVision e do PSPNet, a regra de recorte, o C e o limiar. `.npz` fora do git (treinado com
o VinDr).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR, XRAY_MODELS_DIR
from tcc_diag.vision import cxr_pretrained as CP
from tcc_diag.vision import lung_crop as LC
from tcc_diag.vision.ablation import _boot_indices

SENS_TARGET = 0.90
HOSPITALS: tuple[str, ...] = ("kermany", "vindr")
TRAIN_SET = {"kermany": "k_treino", "vindr": "v_treino"}
VAL_SET = {"kermany": "k_validacao", "vindr": "v_validacao"}
CRITERIA_FILE = METRICS_DIR / "5c2e_criterios.json"
SUMMARY_E = METRICS_DIR / "5c2e_final_resumo.json"
MARGINS_E = INTERIM_DIR / "5c2e_margens_validacao.csv"  # por imagem (inclui o VinDr): fora do git
ART_DIR: Path = XRAY_MODELS_DIR / "candidato_5c"
FINAL = "lj_kermany_vindr"   # modelo final (adaptação local no teste do VinDr, D5C.5 item 2)
K_ONLY = "lj_kermany"        # sentido K→V (teste principal de hospital novo, D5C.5 item 1)
N_BOOT = 2000
BOOT_SEED = 0

CRITERIA = {
    "etapa": "5C.2e",
    "base": "5c2_criterios.json (2026-12-04T17:06:49), etapa 5C.2e: 'receita vencedora treinada "
            "com Kermany + VinDr (treinos somados; parada na soma das validações); limiar = o "
            "menor entre os dois limiares que dão sensibilidade ≥ 0,90 em cada validação'",
    "receita": "Lj (D5C.8, mantida na D5C.9): caixa justa dos pulmões (PSPNet, margem de 10%) → "
               "224 px → TorchXRayVision densenet121-res224-all congelada → 1.024 traços → "
               "padronização + regressão logística L2, C entre 13 valores de 1e-4 a 1e2 por "
               "validação cruzada estratificada de 5 folds (semente 42, AUC)",
    "treino": "treino do Kermany (4.719) + treino do VinDr (5.187) = 9.906 imagens",
    "parada": "a sonda linear não tem parada antecipada; o C é escolhido no treino somado, como "
              "em L e Lj; as validações (825 + 863) não entram no ajuste e servem só para o "
              "limiar e para as medidas descritivas",
    "limiar": "em cada validação, a maior margem t com sensibilidade(t) ≥ 0,90 (k-ésima maior "
              "margem dos positivos, k = ⌈0,90 · positivos⌉); limiar final = o menor dos dois; "
              "alerta = margem ≥ limiar",
    "descritivo": [
        "AUC em cada validação, com IC 95% por bootstrap estratificado (2.000, semente 0); "
        "nunca a AUC das validações somadas",
        "sensibilidade, especificidade, VPP e VPN em cada validação no limiar final e na margem "
        "0 (p = 0,5); a sensibilidade no limiar é otimista por construção (escolhida nessas "
        "mesmas imagens)",
        "variação do limiar por bootstrap das duas validações (2.000, semente 0): IC 95% do "
        "limiar e de qual hospital o define",
        "AUC do modelo trivial que só usa a prevalência do hospital, nas validações somadas "
        "(escala do atalho de Zech et al. 2018)",
        "AUC no próprio hospital dos modelos de um hospital só (Lj K→V e V→K da 5C.2d), para "
        "ver se somar os treinos custa algo em cada hospital",
        "C escolhido com os folds agrupados por paciente (Kermany: patient_key; VinDr sem ID: "
        "cada imagem é um grupo) e a AUC resultante; só descritivo, o artefato segue a receita",
        "Brier em cada validação (calibração; a probabilidade exibida na ferramenta é decidida "
        "na 5C.4)",
    ],
    "conferencias": [
        "Lj treinado só no Kermany reproduz a AUC K→V da 5C.2d (mesmos traços)",
        "o artefato relido do .npz dá as mesmas margens que o modelo ajustado",
    ],
    "artefatos": f"models/xray/candidato_5c/{FINAL}.npz e .json (final, com limiar) e "
                 f"{K_ONLY}.npz e .json (sentido K→V, limiar a definir na 5C.1c); .npz fora do "
                 "git; nenhum troca o módulo da ferramenta (decisão na 5C.4)",
    "testes": "nenhum conjunto de teste é lido",
}


# ------------------------------------------------------------------ limiar e ponto de operação


def sens_threshold(y: np.ndarray, m: np.ndarray, target: float = SENS_TARGET) -> float:
    """Maior margem t com sensibilidade(t) = P(m ≥ t | y = 1) ≥ `target`."""
    pos = np.sort(np.asarray(m, float)[np.asarray(y) == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("sem positivos para fixar o limiar")
    k = math.ceil(target * len(pos) - 1e-12)
    return float(pos[max(k, 1) - 1])


def pooled_threshold(parts: dict[str, tuple[np.ndarray, np.ndarray]],
                     target: float = SENS_TARGET) -> tuple[float, dict[str, float]]:
    """(limiar final, limiar de cada hospital): o menor dos limiares de sensibilidade."""
    per = {h: sens_threshold(y, m, target) for h, (y, m) in parts.items()}
    return min(per.values()), per


def operating_point(y: np.ndarray, m: np.ndarray, t: float) -> dict:
    y, a = np.asarray(y) == 1, np.asarray(m) >= t
    tp, fn = int((a & y).sum()), int((~a & y).sum())
    fp, tn = int((a & ~y).sum()), int((~a & ~y).sum())
    div = lambda n, d: float(n / d) if d else float("nan")  # noqa: E731
    return {"sensibilidade": div(tp, tp + fn), "especificidade": div(tn, tn + fp),
            "vpp": div(tp, tp + fp), "vpn": div(tn, tn + fn),
            "vp": tp, "fn": fn, "fp": fp, "vn": tn}


def boot_threshold(parts: dict[str, tuple[np.ndarray, np.ndarray]], *, n_boot: int = N_BOOT,
                   seed: int = BOOT_SEED, target: float = SENS_TARGET) -> dict:
    """Limiar final em reamostragens estratificadas independentes de cada validação."""
    idx = {h: _boot_indices(np.asarray(y), n_boot, seed + k)
           for k, (h, (y, _)) in enumerate(parts.items())}
    per = {h: np.array([sens_threshold(y[i], m[i], target) for i in idx[h]])
           for h, (y, m) in parts.items()}
    hs = list(parts)
    stack = np.stack([per[h] for h in hs])
    final = stack.min(axis=0)
    who = np.array(hs)[stack.argmin(axis=0)]
    return {"limiar": final, "quem_define": who, "por_hospital": per}


# ------------------------------------------------------------------ artefato


def probe_arrays(clf) -> dict[str, np.ndarray]:
    """Números de um `make_pipeline(StandardScaler(), LogisticRegression[CV])` ajustado."""
    sc, lr = clf[0], clf[-1]
    return {"media": sc.mean_.astype(np.float64), "escala": sc.scale_.astype(np.float64),
            "coef": lr.coef_.ravel().astype(np.float64),
            "intercepto": np.array([float(lr.intercept_[0])])}


def margin(arrays: dict[str, np.ndarray], feats: np.ndarray) -> np.ndarray:
    """Margem (log-odds de pneumonia) a partir dos traços de 1.024 da TorchXRayVision."""
    z = (np.asarray(feats, np.float64) - arrays["media"]) / arrays["escala"]
    return z @ arrays["coef"] + arrays["intercepto"][0]


def save_probe(name: str, clf, meta: dict, art_dir: Path = ART_DIR) -> dict:
    """Grava `<name>.npz` e `<name>.json` (com o SHA-256 do .npz) e devolve o .json."""
    art_dir = Path(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    npz = art_dir / f"{name}.npz"
    np.savez(npz, **probe_arrays(clf))
    doc = {"nome": name, "arquivo": npz.name, "sha256": CP.sha256(npz),
           "torchxrayvision": {"peso": CP.WEIGHTS, "arquivo": CP.WEIGHTS_FILE,
                               "sha256": CP.WEIGHTS_SHA256},
           "segmentacao": {"arquivo": LC.SEG_FILE, "sha256": LC.SEG_SHA256},
           "recorte": "caixa justa dos dois pulmões com 10% de margem (lung_crop.tight_box); "
                      "imagem reprovada no controle de plausibilidade entra inteira",
           "entrada": "cache de 256 px do projeto → recorte → 224 × 224", **meta}
    (art_dir / f"{name}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return doc


def load_probe(name: str, art_dir: Path = ART_DIR) -> tuple[dict[str, np.ndarray], dict]:
    """(números, documento); recusa .npz cujo SHA-256 difere do registrado."""
    art_dir = Path(art_dir)
    doc = json.loads((art_dir / f"{name}.json").read_text(encoding="utf-8"))
    npz = art_dir / doc["arquivo"]
    if CP.sha256(npz) != doc["sha256"]:
        raise RuntimeError(f"SHA-256 de {npz.name} não confere com {name}.json")
    with np.load(npz, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    return arrays, doc
