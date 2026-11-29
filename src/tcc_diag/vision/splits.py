"""Divisões dos dados de imagem (etapa 4.2).

**Kermany.**
- O teste oficial (624 imagens) fica intocado. Imagens duplicadas dentro dele são marcadas para a
  análise de sensibilidade com o teste deduplicado (T8).
- Treino (5.216) + "val" do Kaggle (16) formam o conjunto de desenvolvimento. Ele é dividido em
  treino e validação por `StratifiedGroupKFold` (7 partes; a parte 0 é a validação, ~14%).
- Os grupos são a **união** de: mesmo ID de paciente, mesma imagem (SHA-256) e pHash idêntico.
  Assim, nenhuma imagem de um paciente, nem uma cópia dela, fica dos dois lados.
- A estratificação é pelo subtipo (normal / bacteriana / viral), o que equilibra também a tarefa
  binária.
- **Divisão com vazamento** (só para a replicação da etapa 5.7): sorteio por IMAGEM do Kermany
  reunido, com os mesmos tamanhos, como fazem Salehi 2021, Sebastian 2025 e Kundu 2021.

**RSNA.**
- Não há ID de paciente real (etapa 0.5). Os grupos são os pares com pHash idêntico.
- Estratificação por classe × incidência (AP/PA), em 10 partes: 3 para o teste externo (30%), 1 para
  a validação do ajuste fino (10%) e 6 para o treino do ajuste fino (60%).
- **Subconjunto equilibrado por incidência** para o ajuste fino (opacidade × normal): em cada
  incidência, mesmo número de imagens das duas classes. Assim, a incidência não carrega informação
  sobre o rótulo, o que desfaz por desenho o confundidor AP/PA (etapa 0.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

SEED = 42
KERMANY_N_FOLDS = 7
RSNA_N_FOLDS = 10
RSNA_TEST_FOLDS = (0, 1, 2)
RSNA_VAL_FOLDS = (3,)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def group_ids(n: int, keys: list[pd.Series], pairs: list[tuple[int, int]] = ()) -> np.ndarray:
    """Grupos pela união transitiva: imagens com o mesmo valor em qualquer uma das `keys` (posições
    0..n−1) ou ligadas por um par em `pairs` ficam no mesmo grupo."""
    uf = UnionFind(n)
    for key in keys:
        first: dict = {}
        for i, v in enumerate(key.to_numpy()):
            if pd.isna(v):
                continue
            if v in first:
                uf.union(first[v], i)
            else:
                first[v] = i
    for i, j in pairs:
        uf.union(int(i), int(j))
    roots = np.array([uf.find(i) for i in range(n)])
    _, gid = np.unique(roots, return_inverse=True)
    return gid


def kermany_splits(inv: pd.DataFrame, dup_pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Recebe o inventário do Kermany (etapa 0.4) e devolve uma linha por imagem com `split`
    (train/val/test), `fold`, `group`, `test_dedup_keep` e `leaky_split`.

    `dup_pairs`: pares (i, j) de posições do inventário com pHash idêntico (dist = 0)."""
    df = inv.reset_index(drop=True).copy()
    df["y"] = (df["label"] == "PNEUMONIA").astype(int)
    # namespace de paciente por bloco de origem: o teste tem numeração independente (T7)
    df["block"] = np.where(df["split"] == "test", "test", "dev")
    df["patient_key"] = df["block"] + ":" + df["patient_id"].astype(str)
    pairs = [] if dup_pairs is None else list(zip(dup_pairs["i"], dup_pairs["j"], strict=True))
    df["group"] = group_ids(len(df), [df["patient_key"], df["sha256"]], pairs)
    df["orig_split"] = df["split"]
    dev = df["block"] == "dev"
    if (df.groupby("group")["block"].nunique() > 1).any():
        raise ValueError("um grupo cruza desenvolvimento e teste: o teste oficial não é "
                         "independente")
    d = df[dev]
    sgkf = StratifiedGroupKFold(n_splits=KERMANY_N_FOLDS, shuffle=True, random_state=SEED)
    fold = pd.Series(-1, index=df.index)
    for k, (_, te) in enumerate(sgkf.split(d, d["subtype"], groups=d["group"])):
        fold.loc[d.index[te]] = k
    df["fold"] = fold
    df["split"] = np.where(~dev, "test", np.where(df["fold"] == 0, "val", "train"))
    # teste deduplicado: mantém a primeira imagem de cada grupo de SHA-256 idêntico
    t = df["split"] == "test"
    df["test_dedup_keep"] = False
    df.loc[t, "test_dedup_keep"] = ~df.loc[t, "sha256"].duplicated(keep="first")
    df["leaky_split"] = leaky_image_split(df, sizes=df["split"].value_counts().to_dict())
    return df.drop(columns=["block"])


def leaky_image_split(df: pd.DataFrame, sizes: dict) -> np.ndarray:
    """Divisão por IMAGEM (com vazamento), estratificada pela classe, com os tamanhos dados."""
    idx = np.arange(len(df))
    rest, test = train_test_split(idx, test_size=sizes["test"], stratify=df["y"], random_state=SEED)
    train, val = train_test_split(rest, test_size=sizes["val"], stratify=df["y"].to_numpy()[rest],
                                  random_state=SEED)
    out = np.empty(len(df), dtype=object)
    out[train], out[val], out[test] = "train", "val", "test"
    return out


def patient_overlap(df: pd.DataFrame, split_col: str, a: str = "train", b: str = "test") -> float:
    """Fração das imagens de `b` cujo paciente (`patient_key`) também tem imagem em `a`."""
    pa = set(df.loc[df[split_col] == a, "patient_key"])
    sb = df[df[split_col] == b]
    return float(sb["patient_key"].isin(pa).mean())


def rsna_splits(inv: pd.DataFrame) -> pd.DataFrame:
    """Recebe o inventário do RSNA (etapa 0.5) e devolve uma linha por imagem com `split`
    (ft_train/ft_val/test), `fold`, `group`, `primary_label` e `ft_balanced`."""
    df = inv.reset_index(drop=True).copy()
    df["group"] = group_ids(len(df), [df["phash"]])  # pHash idêntico = mesma imagem/paciente
    df["stratum"] = df["class"] + "|" + df["view"]
    sgkf = StratifiedGroupKFold(n_splits=RSNA_N_FOLDS, shuffle=True, random_state=SEED)
    fold = np.full(len(df), -1)
    for k, (_, te) in enumerate(sgkf.split(df, df["stratum"], groups=df["group"])):
        fold[te] = k
    df["fold"] = fold
    df["split"] = np.where(np.isin(fold, RSNA_TEST_FOLDS), "test",
                           np.where(np.isin(fold, RSNA_VAL_FOLDS), "ft_val", "ft_train"))
    # tarefa principal: opacidade (1) × normal (0); "Not Normal" fica fora (análise secundária)
    df["primary_label"] = df["class"].map({"Lung Opacity": 1, "Normal": 0})
    df["ft_balanced"] = False
    rng = np.random.default_rng(SEED)
    for split in ("ft_train", "ft_val"):
        for view in ("AP", "PA"):
            m = (df["split"] == split) & (df["view"] == view) & df["primary_label"].notna()
            pos = df.index[m & (df["primary_label"] == 1)]
            neg = df.index[m & (df["primary_label"] == 0)]
            n = min(len(pos), len(neg))
            keep = np.concatenate([rng.choice(pos, n, replace=False),
                                   rng.choice(neg, n, replace=False)])
            df.loc[keep, "ft_balanced"] = True
    return df
