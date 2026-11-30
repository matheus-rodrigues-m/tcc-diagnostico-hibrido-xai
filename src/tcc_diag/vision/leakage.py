"""Replicação do vazamento nas imagens (etapa 5.7): quanto os protocolos da literatura inflam o
resultado, e se o ganho aparente generaliza.

A auditoria da literatura (NOTAS §4) encontrou três práticas que vazam informação do teste:
1. **`por_imagem`** — divisão aleatória por imagem, sem agrupar por paciente (Salehi et al. 2021;
   Sebastian et al. 2025; Kundu et al. 2021). Usa a divisão `leaky_split` da etapa 4.2: mesmos
   tamanhos da divisão correta, 56% do teste com paciente no treino.
2. **`selecao_teste`** — escolher a época (o checkpoint) pelo teste (Kermany et al. 2018, p. 13).
   Mesma divisão correta da 5.3; o *early stopping* e o checkpoint olham o teste oficial em vez da
   validação. Como o treino é determinístico (etapa 5.1), a trajetória é **idêntica** à da execução
   da 5.3 com a mesma semente: a diferença isola o otimismo da seleção.
3. **`aug_antes`** — aumento de dados antes da divisão (Salehi et al. 2021): cada normal ganha 2
   cópias aumentadas (rotação, translação, escala, brilho e contraste fixos por cópia; o mesmo
   *augmentation* do treino), equilibrando as classes; depois, divisão aleatória por imagem. Cópias
   da mesma radiografia caem em partes diferentes.

**Avaliação.** Cada variante é medida (i) no **próprio teste**, como a literatura faria; (ii) no
**subconjunto limpo** desse teste: imagens sem paciente (nem cópia) no treino; (iii) no **teste do
RSNA** (domínio externo, intocado pelo vazamento). Comparação com o protocolo correto: a
EfficientNet-B0 da 5.3 (teste oficial na 5.4; RSNA na 5.6). EfficientNet-B0, protocolo da 5.3,
sementes 42–44.

**Hipóteses (pré-registradas em `13b_criterios_vazamento.json`):** H1, as métricas internas das
variantes com vazamento ficam acima das do protocolo correto; H2, no RSNA, elas não ficam acima.
Sem critério de aprovação: a etapa mede um viés.

**Controle (etapa 5.7b).** A divisão por imagem difere da correta em duas coisas: o vazamento de
paciente e a **mistura das coortes** (o teste oficial do Kermany é outra coorte, e a redivisão põe
parte dele no treino e tira a maior parte do teste). O controle **`misturado_paciente`** mistura as
coortes como a `por_imagem`, mas divide agrupando por paciente (sem vazamento): separa os dois
efeitos. Hipóteses próprias, pré-registradas em `13b_criterios_controle.json`.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Subset

from tcc_diag.paths import METRICS_DIR, TABLES_DIR
from tcc_diag.seed import set_seed
from tcc_diag.vision import data as D
from tcc_diag.vision import experiment as E
from tcc_diag.vision import external as X
from tcc_diag.vision.models import build_model
from tcc_diag.vision.train import (
    RUNS_DIR,
    TrainConfig,
    fit,
    load_checkpoint,
    predict,
    stratified_subset,
)

ARCH = "efficientnet_b0"
VARIANTS: tuple[str, ...] = ("por_imagem", "selecao_teste", "aug_antes")
CONTROLS: tuple[str, ...] = ("misturado_paciente",)
SPLIT_COL = {"por_imagem": "leaky_split", "selecao_teste": "sel_split", "aug_antes": "aug_split",
             "misturado_paciente": "mix_split"}
N_COPIES = 2
LEAK_DIR: Path = RUNS_DIR / "57_vazamento"
CRITERIA_FILE: Path = METRICS_DIR / "13b_criterios_vazamento.json"
PREDS_FILE: Path = TABLES_DIR / "13b_predicoes.csv"
RSNA_FILE: Path = TABLES_DIR / "13b_rsna_predicoes.csv"
CONTROL_CRITERIA_FILE: Path = METRICS_DIR / "13b_criterios_controle.json"
CONTROL_PREDS_FILE: Path = TABLES_DIR / "13b_controle_predicoes.csv"
CONTROL_RSNA_FILE: Path = TABLES_DIR / "13b_controle_rsna_predicoes.csv"
SEED = 42

CRITERIA = {
    "etapa": "5.7",
    "variantes": {
        "por_imagem": "divisão aleatória por imagem (leaky_split da 4.2; 56% do teste com paciente "
                      "no treino); seleção pela validação vazada",
        "selecao_teste": "divisão correta; época/checkpoint escolhidos pela AUC do teste oficial",
        "aug_antes": f"{N_COPIES} cópias aumentadas de cada normal antes da divisão; divisão "
                     "aleatória por imagem estratificada, com as proporções da divisão correta",
    },
    "modelo": "EfficientNet-B0, protocolo da 5.3, sementes 42–44",
    "avaliacao": ["próprio teste (como a literatura)", "subconjunto limpo do próprio teste (sem "
                  "paciente nem cópia no treino)", "teste do RSNA, tarefa principal, geral e "
                  "dentro de AP/PA"],
    "comparacao": "EfficientNet-B0 da 5.3 (protocolo correto): teste oficial (5.4) e RSNA (5.6)",
    "hipoteses": {"H1": "métricas internas com vazamento > protocolo correto",
                  "H2": "AUC no RSNA com vazamento não é maior que a do protocolo correto"},
    "sem_criterio_de_aprovacao": "a etapa mede um viés; resultados relatados como estão",
}

CONTROL_CRITERIA = {
    "etapa": "5.7b",
    "motivo": "na 5.7, a divisão por imagem superou o protocolo correto no RSNA (H2 refutada) e o "
              "teste dela é 90% da coorte de desenvolvimento; a diferença pode vir da mistura das "
              "coortes, não do vazamento de paciente",
    "controle": "misturado_paciente: todas as 5.856 imagens (desenvolvimento + teste oficial), "
                "divisão agrupada por paciente/duplicata (StratifiedGroupKFold pelo subtipo; 9 "
                "partes para o teste, depois 7 para a validação, semente 42); seleção pela "
                "validação; EfficientNet-B0, protocolo da 5.3, sementes 42–44",
    "hipoteses": {
        "H3": "sem vazamento de paciente, a mistura das coortes mantém ao menos metade do ganho de "
              "acurácia interna (conjunto, margem 0) da por_imagem sobre o protocolo correto",
        "H4": "no RSNA, o controle supera o protocolo correto (DeLong, p < 0,05) e não difere da "
              "por_imagem (DeLong, p >= 0,05)",
    },
    "leitura": "H3 e H4 confirmadas: o que infla o resultado interno e o que muda o RSNA é a "
               "mistura das coortes, não o vazamento de paciente",
}


# ------------------------------------------------------------------ tabelas das variantes


def variant_table(variant: str) -> pd.DataFrame:
    """Tabela de imagens com a coluna de divisão da variante e `copia` (0 = original)."""
    K = D.kermany_table()
    K["copia"] = 0
    if variant == "por_imagem":
        return K
    if variant == "selecao_teste":
        # o teste oficial vira o conjunto de escolha ("val"); a validação correta fica de fora
        K["sel_split"] = K["split"].map({"train": "train", "test": "val", "val": "fora"})
        return K
    if variant == "aug_antes":
        norm = K[K["y"] == 0]
        copies = [norm.assign(copia=c) for c in range(1, N_COPIES + 1)]
        T = pd.concat([K, *copies], ignore_index=True)
        sizes = K["split"].value_counts()
        frac_test, frac_val = sizes["test"] / len(K), sizes["val"] / len(K)
        idx = np.arange(len(T))
        rest, test = train_test_split(idx, test_size=frac_test, stratify=T["y"], random_state=SEED)
        train, val = train_test_split(rest, test_size=frac_val / (1 - frac_test),
                                      stratify=T["y"].to_numpy()[rest], random_state=SEED)
        T["aug_split"] = ""
        T.loc[train, "aug_split"], T.loc[val, "aug_split"], T.loc[test, "aug_split"] = (
            "train", "val", "test")
        return T
    if variant == "misturado_paciente":
        K["mix_split"] = mixed_patient_split(K)
        return K
    raise ValueError(variant)


def mixed_patient_split(K: pd.DataFrame) -> np.ndarray:
    """Divisão agrupada (por `group`: paciente e duplicatas) de todas as imagens, estratificada pelo
    subtipo: a parte 0 de 9 é o teste (~651) e, no resto, a parte 0 de 7 é a validação (~744)."""
    idx = np.arange(len(K))
    y, g = K["subtype"].to_numpy(), K["group"].to_numpy()
    sg = StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=SEED)
    rest, test = next(sg.split(idx, y, groups=g))
    sg = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    tr, va = next(sg.split(rest, y[rest], groups=g[rest]))
    out = np.empty(len(K), dtype=object)
    out[rest[tr]], out[rest[va]], out[test] = "train", "val", "test"
    return out


def clean_mask(T: pd.DataFrame, split_col: str) -> np.ndarray:
    """No teste da variante: imagem sem paciente **e** sem cópia (mesmo arquivo) no treino."""
    tr = T[T[split_col] == "train"]
    te = T[T[split_col] == "test"]
    ok = ~te["patient_key"].isin(set(tr["patient_key"])) & ~te["relpath"].isin(set(tr["relpath"]))
    return ok.to_numpy()


class CopyDataset(D.XrayDataset):
    """Como `XrayDataset`, mas a cópia k > 0 recebe um *augmentation* **fixo** (semente derivada do
    arquivo e de k), aplicado antes do pipeline normal: é a cópia aumentada que a literatura salva
    em disco antes de dividir."""

    def __init__(self, paths, labels, copies, **kw):
        super().__init__(paths, labels, **kw)
        self.copies = np.asarray(copies, dtype=int)
        self.fixed = D.train_transform(D.DEFAULT_AUG)

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.load_gray(i)).float().div_(255).unsqueeze(0)
        if self.copies[i] > 0:
            seed = zlib.crc32(f"{self.paths[i]}#{self.copies[i]}".encode())
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                x = self.fixed(x).clamp_(0, 1)
        x = self.transform(x).clamp_(0, 1)
        return D.to_model_input(x), int(self.labels[i])


# ------------------------------------------------------------------ treino


def make_config(variant: str, seed: int, *, win: dict | None = None) -> TrainConfig:
    if variant not in VARIANTS + CONTROLS:
        raise ValueError(variant)
    win = win or E.winner()
    return TrainConfig(arch=ARCH, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]), split_col=SPLIT_COL[variant])


def grid(variants: tuple[str, ...] = VARIANTS) -> list[dict]:
    return [{"variant": v, "seed": s} for s in E.SEEDS for v in variants]


def run_dir(variant: str, seed: int) -> Path:
    return LEAK_DIR / f"{variant}_s{seed}"


def datasets(variant: str, cfg: TrainConfig) -> dict:
    T = variant_table(variant)
    col = cfg.split_col
    out = {}
    for s in ("train", "val", "test"):
        part = T[T[col] == s]
        out[s] = CopyDataset(part["cache_path"], part["y"], part["copia"], contrast=cfg.contrast,
                             train=(s == "train"))
    out["train_labels"] = T.loc[T[col] == "train", "y"].to_numpy()
    out["table"] = T
    return out


def run_variant(variant: str, seed: int, *, log: Callable[[str], None] | None = print) -> dict:
    cfg = make_config(variant, seed)
    set_seed(cfg.seed)
    model = build_model(cfg.arch, dropout=cfg.dropout)
    ds = datasets(variant, cfg)
    loaders = {
        "train": D.make_loader(ds["train"], batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed,
                               num_workers=cfg.num_workers),
        "val": D.make_loader(ds["val"], batch_size=64, num_workers=cfg.num_workers)}
    ev = CopyDataset(ds["train"].paths, ds["train"].labels, ds["train"].copies,
                     contrast=cfg.contrast, train=False)
    sub = stratified_subset(ds["train_labels"], 1000, seed=cfg.seed)
    tel = D.make_loader(Subset(ev, sub.tolist()), batch_size=64, num_workers=cfg.num_workers)
    cw = D.class_weights(ds["train_labels"]) if cfg.class_weighted else None
    summary = fit(model, loaders["train"], loaders["val"], cfg, run_dir(variant, seed),
                  train_eval_loader=tel, class_weight=cw, log=log)
    del model
    torch.cuda.empty_cache()
    return summary


def run_all(variants: tuple[str, ...] = VARIANTS, *, force: bool = False,
            log: Callable[[str], None] | None = print) -> list[dict]:
    from tcc_diag.vision.ablation import is_done

    done = []
    G = grid(variants)
    for i, g in enumerate(G, 1):
        d = run_dir(**g)
        cfg = make_config(**g)
        tag = f"[{i}/{len(G)}] {d.name}"
        rj = d / "run.json"
        if not force and rj.is_file() and (d / "post.json").is_file() and is_done(d, cfg):
            if log:
                log(f"{tag}: já executada")
            done.append(g)
            continue
        if log:
            log(f"{tag}: treinando")
        s = run_variant(**g, log=log)
        (d / "post.json").write_text("{}", encoding="utf-8")
        if log:
            log(f"{tag}: melhor época {s['best']['epoch']}, AUC de escolha "
                f"{s['best']['val_auc']:.4f}, {s['total_s'] / 60:.1f} min")
        done.append(g)
    return done


# ------------------------------------------------------------------ predições


def predict_all(variants: tuple[str, ...] = VARIANTS, *, preds_file: Path = PREDS_FILE,
                rsna_file: Path = RSNA_FILE,
                log: Callable[[str], None] | None = print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Margens de cada execução no teste da própria variante e no teste do RSNA."""
    dev = torch.device("cuda")
    rows = []
    te = X.rsna_parts()["test"]
    te = te[te["y"].notna()].reset_index(drop=True)
    rl = D.make_loader(D.XrayDataset(te["cache_path"], te["y"].astype(int)), batch_size=64,
                       num_workers=4)
    rs = te[["patientId", "view", "y"]].copy()
    for g in grid(variants):
        cfg = make_config(**g)
        ds = datasets(g["variant"], cfg)
        T = ds["table"]
        tt = T[T[cfg.split_col] == ("val" if g["variant"] == "selecao_teste" else "test")]
        model, _ = load_checkpoint(run_dir(**g) / "best.pt", dev)
        loader = D.make_loader(CopyDataset(tt["cache_path"], tt["y"], tt["copia"]), batch_size=64,
                               num_workers=4)
        lg, y = predict(model, loader, dev)
        clean = (np.ones(len(tt), bool) if g["variant"] == "selecao_teste"
                 else clean_mask(T, cfg.split_col))
        rows.append(pd.DataFrame({"variant": g["variant"], "seed": g["seed"],
                                  "relpath": tt["relpath"].to_numpy(),
                                  "copia": tt["copia"].to_numpy(), "y": y, "limpo": clean,
                                  "margin": lg[:, 1] - lg[:, 0]}))
        lr, _ = predict(model, rl, dev)
        rs[f"{g['variant']}_s{g['seed']}"] = lr[:, 1] - lr[:, 0]
        if log:
            log(f"predições {g['variant']}_s{g['seed']}")
        del model
        torch.cuda.empty_cache()
    own = pd.concat(rows, ignore_index=True)
    own.to_csv(preds_file, index=False, float_format="%.6f")
    rs.to_csv(rsna_file, index=False, float_format="%.6f")
    return own, rs
