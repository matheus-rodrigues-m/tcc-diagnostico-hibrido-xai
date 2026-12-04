"""Etapa 7.8b, análise EXPLORATÓRIA (não pré-registrada, não muda a ferramenta).

Depois da reprovação do detector da penúltima camada (P2: 0,4% do VinDr marcado; AUC 0,576), a
pergunta é onde está o sinal de "outro hospital": em alguma camada da rede ou nos tons da imagem?
Para cada bloco da EfficientNet-B0 (rede da semente 42 do módulo pediátrico), a média de cada
canal (pooling global) entra numa distância de Mahalanobis ajustada no treino do Kermany (média
única e Ledoit-Wolf, como em Lee et al. 2018, que combinam várias camadas). Linha de base sem rede:
histograma de 32 tons da imagem de 256 px. Medida: AUC do escore entre o Kermany B (dentro) e o
treino + validação do VinDr (fora) e fração do VinDr acima do percentil 95 da validação do Kermany.

Como o VinDr é usado para comparar as opções, um detector escolhido aqui exigiria novo
pré-registro e conferência em outra base (Fase 5C).

    python scripts/explore_domain_78b.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import data as D
from tcc_diag.vision import prepare as PR
from tcc_diag.vision import vindr_adapt as VA
from tcc_diag.vision.preprocess import read_png

OUT = METRICS_DIR / "78b_dominio_exploratorio.json"
CHUNK = 128


def block_features(model, paths, dev) -> tuple[list[np.ndarray], np.ndarray]:
    """Média por canal da saída de cada bloco de `model.features` e histograma de 32 tons."""
    per_block, hists = None, []
    paths = list(paths)
    for i in range(0, len(paths), CHUNK):
        smalls = [read_png(D.CACHE_DIR / p) for p in paths[i:i + CHUNK]]
        hists += [np.histogram(s, bins=32, range=(0, 256))[0] / s.size for s in smalls]
        x = torch.stack([PR.to_tensor(s, "raw") for s in smalls]).to(dev)
        outs = []
        with torch.inference_mode():
            h = x
            for blk in model.features:
                h = blk(h)
                outs.append(h.mean(dim=(2, 3)).float().cpu().numpy())
        if per_block is None:
            per_block = [[] for _ in outs]
        for k, o in enumerate(outs):
            per_block[k].append(o)
    return [np.concatenate(b) for b in per_block], np.asarray(hists)


def maha(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mu = train.mean(axis=0)
    prec = np.linalg.pinv(LedoitWolf().fit(train).covariance_)
    return [np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", o - mu, prec, o - mu), 0)) for o in others]


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = AR.XrayModule.load("pediatrico", dev)
    net = mod.models[0]
    K = A.ab_table()
    sets = {"treino": K[K[A.SPLIT_COL] == "train"]["cache_path"],
            "validacao": K[K[A.SPLIT_COL] == "val"]["cache_path"],
            "kermany_B": K[K[A.SPLIT_COL] == "test"]["cache_path"]}
    vp = VA.vindr_parts()
    sets["vindr_dev"] = pd.concat([vp["train"], vp["val"]])["cache_path"]
    F, H = {}, {}
    for k, p in sets.items():
        print(f"{k} ({len(p)})", flush=True)
        F[k], H[k] = block_features(net, p, dev)

    rows = []

    def row(name: str, tr, va, b, v):
        s_va, s_b, s_v = maha(tr, va, b, v)
        thr = float(np.quantile(s_va, 0.95))
        auc = float(roc_auc_score(np.r_[np.zeros(len(s_b)), np.ones(len(s_v))], np.r_[s_b, s_v]))
        rows.append({"representacao": name, "dim": int(tr.shape[1]), "auc_B_x_vindr": auc,
                     "marcadas_B": float((s_b > thr).mean()),
                     "marcadas_vindr": float((s_v > thr).mean())})
        print(rows[-1], flush=True)

    row("histograma de tons (sem rede)", H["treino"], H["validacao"], H["kermany_B"],
        H["vindr_dev"])
    for k in range(len(F["treino"])):
        row(f"bloco features[{k}]", F["treino"][k], F["validacao"][k], F["kermany_B"][k],
            F["vindr_dev"][k])
    OUT.write_text(json.dumps({"etapa": "7.8b", "tipo": "exploratório, não pré-registrado",
                               "rede": "pediátrico, semente 42", "linhas": rows},
                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
