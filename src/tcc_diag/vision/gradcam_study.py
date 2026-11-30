"""Estudo de explicabilidade da etapa 5.5: o que as redes da 5.3 olham, e se o mapa é confiável.

**Modelos:** os 9 da 5.3 (3 arquiteturas × 3 sementes). A referência da interface é o conjunto das
3 sementes da EfficientNet-B0 (D5.17, mantida em D5.35).

**Pré-registro** (`12_criterios_gradcam.json`, gravado antes de qualquer mapa). Único critério
**bloqueante**, como no plano mestre (§5: "Grad-CAM falha no sanity check = bloqueio"):
- **S1:** em cada arquitetura (semente 42), a correlação de Spearman mediana entre o mapa da rede
  treinada e o da rede totalmente randomizada (cascata completa) deve ser ≤ 0,3, em 64 imagens da
  validação (32 normais e 32 pneumonias, sorteio fixo). Se falhar, o Grad-CAM não vai para a
  interface.

**Análises descritivas** (perguntas fixadas antes; não escolhem modelo nem limiar):
- A1: concordância Grad-CAM × oclusão (borrar regiões de 32 px, passo 16) por grupo de decisão;
- A2: fração da massa do mapa nas bordas (faixa de 12,5%) por grupo do teste (VP/FP/VN/FN, decisão
  da 5.4) e por tercil de proporção das normais do teste — investiga T29 e T30;
- A3: mudança do mapa nas normais da validação sob as intervenções `proporcao`, `faixas_media` e
  `faixas_borda` (5.4b);
- A4: concordância entre as três arquiteturas no teste;
- A5: galeria de exemplos (os mais confiantes de cada grupo e sorteados com semente fixa).

O teste do Kermany já foi lido uma vez (5.4). Usá-lo aqui é **descritivo**: explica os erros que
a 5.4 relatou e não altera nenhuma decisão.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tcc_diag.paths import METRICS_DIR, PROCESSED_DIR, TABLES_DIR
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision import gradcam as G
from tcc_diag.vision.train import load_checkpoint

OUT_DIR: Path = PROCESSED_DIR / "gradcam"
CRITERIA_FILE: Path = METRICS_DIR / "12_criterios_gradcam.json"
SANITY_FILE: Path = TABLES_DIR / "12_sanidade_cascata.csv"
SANITY_N_PER_CLASS = 32
SANITY_SEED = 42
REF = V.REF_ARCH

CRITERIA = {
    "etapa": "5.5",
    "metodo": "Grad-CAM (Selvaraju et al. 2017) sobre a margem (logit1 − logit0); camadas: "
              "EfficientNet-B0 features, DenseNet-121 features (norm5), ResNet-50 layer4; mapa "
              "nativo 7 × 7; conjunto de sementes = média das massas",
    "S1": {"descricao": "Spearman mediano (7 × 7) entre o mapa treinado e o da rede totalmente "
                        "randomizada (cascata do topo para a base; Adebayo et al. 2018), semente "
                        "42 de cada arquitetura, 64 imagens da validação (32 + 32, sorteio fixo)",
           "max": 0.3, "bloqueante": True},
    "descritivo": {
        "A1": "concordância Grad-CAM × oclusão (blur, janela 32, passo 16; Spearman 13 × 13) por "
              "grupo de decisão",
        "A2": "fração da massa nas bordas (12,5%) por grupo do teste (VP/FP/VN/FN da 5.4) e por "
              "tercil de proporção das normais do teste; FP × VN por Mann-Whitney",
        "A3": "mudança do mapa nas normais da validação sob proporcao, faixas_media e "
              "faixas_borda",
        "A4": "concordância entre arquiteturas (Spearman 7 × 7 entre os conjuntos) no teste",
        "A5": "galeria: os 2 mais confiantes e 2 sorteados (semente 0) de cada grupo",
    },
    "uso_do_teste": "descritivo; o teste já foi lido na 5.4 e nada aqui escolhe modelo ou limiar",
}


# ------------------------------------------------------------------ dados e modelos


def load_models(arch: str, seeds=E.SEEDS, device: str = "cuda") -> list[torch.nn.Module]:
    return [load_checkpoint(E.run_dir(arch, s) / "best.pt", device)[0] for s in seeds]


def tensors(cache_paths) -> torch.Tensor:
    """Entradas de avaliação (n, 3, 224, 224) a partir do cache, sem augmentation."""
    paths = list(cache_paths)
    ds = D.XrayDataset(paths, np.zeros(len(paths), int), contrast="raw", train=False)
    return torch.stack([ds[i][0] for i in range(len(ds))])


def split_table(split: str) -> pd.DataFrame:
    K = D.kermany_table(with_size=True)
    return K[K["split"] == split].reset_index(drop=True)


def sanity_subset(n_per_class: int = SANITY_N_PER_CLASS, seed: int = 0) -> pd.DataFrame:
    vt = split_table("val")
    rng = np.random.default_rng(seed)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(vt["y"] == c), n_per_class,
                                             replace=False) for c in (0, 1)]))
    return vt.iloc[idx].reset_index(drop=True)


# ------------------------------------------------------------------ S1: sanidade


def run_sanity(device: str = "cuda", log: Callable[[str], None] | None = print
               ) -> tuple[pd.DataFrame, dict]:
    """Randomização em cascata para cada arquitetura (semente de `SANITY_SEED`).

    Devolve (tabela por passo, mapas {arch: (passos + 1, n, 7, 7)}); o índice 0 é a rede
    treinada."""
    sub = sanity_subset()
    x = tensors(sub["cache_path"])
    rows, maps = [], {}
    for arch in E.ARCHS:
        model = load_models(arch, (SANITY_SEED,), device)[0]
        ref, _ = G.gradcam(model, arch, x)
        stack = [ref]
        for i, (name, block) in enumerate(G.cascade_blocks(model, arch)):
            G.randomize_(block, seed=1000 + i)
            cam, _ = G.gradcam(model, arch, x)
            stack.append(cam)
            sp, ss = G.spearman_maps(ref, cam), G.ssim_maps(ref, cam)
            rows.append({"arch": arch, "passo": i + 1, "bloco": name,
                         "spearman_mediana": float(np.median(sp)),
                         "spearman_q25": float(np.quantile(sp, 0.25)),
                         "spearman_q75": float(np.quantile(sp, 0.75)),
                         "ssim_mediana": float(np.median(ss)),
                         "frac_mapas_nulos": float(np.mean(cam.reshape(len(cam), -1).max(1) == 0))})
        maps[arch] = np.stack(stack)
        if log:
            log(f"sanidade {arch}: {len(stack) - 1} passos; Spearman final "
                f"{rows[-1]['spearman_mediana']:.3f}")
        del model
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    SANITY_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SANITY_FILE, index=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "sanidade_mapas.npz", **maps,
                        relpath=sub["relpath"].to_numpy(), y=sub["y"].to_numpy())
    return table, maps


def sanity_verdict(table: pd.DataFrame, criteria: dict = CRITERIA) -> pd.DataFrame:
    """Último passo (rede inteira randomizada) de cada arquitetura e o veredito de S1."""
    last = table.sort_values("passo").groupby("arch").tail(1).set_index("arch")
    last["S1"] = last["spearman_mediana"] <= criteria["S1"]["max"]
    return last


# ------------------------------------------------------------------ mapas de todos os modelos


def compute_cams(split: str, device: str = "cuda", log: Callable[[str], None] | None = print
                 ) -> Path:
    """Massas 7 × 7 e margens dos 9 modelos numa divisão; grava `cams_<split>.npz`."""
    t = split_table(split)
    x = tensors(t["cache_path"])
    out = {"relpath": t["relpath"].to_numpy(), "y": t["y"].to_numpy()}
    for arch in E.ARCHS:
        for s, model in zip(E.SEEDS, load_models(arch, E.SEEDS, device), strict=True):
            cam, mg = G.gradcam(model, arch, x)
            out[f"{arch}_s{s}_massa"] = G.to_mass(cam).astype(np.float32)
            out[f"{arch}_s{s}_margem"] = mg
            if log:
                log(f"mapas {split}: {arch}_s{s}")
            del model
        torch.cuda.empty_cache()
    path = OUT_DIR / f"cams_{split}.npz"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def load_cams(split: str) -> dict:
    with np.load(OUT_DIR / f"cams_{split}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def null_mask(cams: dict, arch: str, prefix: str = "") -> np.ndarray:
    """(n, sementes): mapa todo zero (nenhuma evidência de pneumonia). `to_mass` converte um mapa
    nulo em massa uniforme; aqui ele é identificado para ficar fora das médias."""
    return np.stack([np.ptp(cams[f"{prefix}{arch}_s{s}_massa"].reshape(
        len(cams[f"{prefix}{arch}_s{s}_massa"]), -1), axis=1) == 0 for s in E.SEEDS], axis=1)


def ensemble_mass(cams: dict, arch: str, prefix: str = "") -> np.ndarray:
    """Média das massas das sementes **com mapa não nulo**; NaN se as três forem nulas."""
    stack = np.stack([cams[f"{prefix}{arch}_s{s}_massa"] for s in E.SEEDS], axis=1).astype(float)
    ok = ~null_mask(cams, arch, prefix)
    w = ok[:, :, None, None].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (stack * w).sum(1) / w.sum(1)


def ensemble_margin(cams: dict, arch: str) -> np.ndarray:
    return np.mean([cams[f"{arch}_s{s}_margem"] for s in E.SEEDS], axis=0)


def groups(y: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """VP, FP, VN, FN no limiar de margem 0."""
    pred = margin >= 0
    return np.where(pred & (y == 1), "VP", np.where(pred, "FP", np.where(y == 0, "VN", "FN")))


# ------------------------------------------------------------------ A1: oclusão


def occlusion_subset(cams: dict, n_per_group: int = 40, seed: int = 0) -> np.ndarray:
    """Índices do teste para a oclusão: todos os FP e FN, e até `n_per_group` VP e VN sorteados."""
    g = groups(cams["y"], ensemble_margin(cams, REF))
    rng = np.random.default_rng(seed)
    idx = []
    for k in ("VP", "FP", "VN", "FN"):
        pos = np.flatnonzero(g == k)
        if k in ("VP", "VN") and len(pos) > n_per_group:
            pos = rng.choice(pos, n_per_group, replace=False)
        idx.append(np.sort(pos))
    return np.concatenate(idx)


def run_occlusion(idx: np.ndarray, device: str = "cuda",
                  log: Callable[[str], None] | None = print) -> Path:
    """Oclusão por borramento com as 3 sementes da referência, nas imagens `idx` do teste."""
    t = split_table("test").iloc[idx]
    x = tensors(t["cache_path"])
    out = {"idx": idx, "relpath": t["relpath"].to_numpy()}
    for s, model in zip(E.SEEDS, load_models(REF, E.SEEDS, device), strict=True):
        out[f"s{s}"] = G.occlusion_map(model, x)
        if log:
            log(f"oclusão {REF}_s{s}: {len(idx)} imagens")
        del model
        torch.cuda.empty_cache()
    path = OUT_DIR / "oclusao_teste.npz"
    np.savez_compressed(path, **out)
    return path


# ------------------------------------------------------------------ A3: intervenções


def run_interventions(device: str = "cuda", log: Callable[[str], None] | None = print) -> Path:
    """Mapas da referência (3 sementes) nas normais da validação, original e sob 3 intervenções."""
    from tcc_diag.paths import KERMANY_RAW_DIR
    from tcc_diag.vision.io import read_kermany

    vt = split_table("val")
    vt = vt[vt["y"] == 0].reset_index(drop=True)
    _, aspect = V.counterfactual_params()
    variants = {"original": lambda g: g,
                "proporcao": lambda g: V.crop_to_aspect(g, aspect),
                "faixas_media": lambda g: V.band_variant(g, aspect, fill="mean"),
                "faixas_borda": lambda g: V.band_variant(g, aspect, fill="edge")}
    grays = [read_kermany(KERMANY_RAW_DIR / p) for p in vt["relpath"]]
    models = load_models(REF, E.SEEDS, device)
    out = {"relpath": vt["relpath"].to_numpy()}
    for name, f in variants.items():
        x = torch.stack([V.cache_tensor(f(g)) for g in grays])
        res = [G.gradcam(m, REF, x) for m in models]
        for s, (c, _) in zip(E.SEEDS, res, strict=True):
            out[f"{name}_{REF}_s{s}_massa"] = G.to_mass(c).astype(np.float32)
        out[f"{name}_margem"] = np.mean([mg for _, mg in res], axis=0)
        if log:
            log(f"intervenção {name}: {len(x)} normais")
    del models
    torch.cuda.empty_cache()
    path = OUT_DIR / "intervencoes_val.npz"
    np.savez_compressed(path, **out)
    return path


def criteria_frozen() -> dict:
    return json.loads(CRITERIA_FILE.read_text(encoding="utf-8"))
