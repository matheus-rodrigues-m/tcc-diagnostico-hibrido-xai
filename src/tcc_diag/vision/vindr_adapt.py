"""Adaptação do módulo pediátrico ao VinDr-PCXR (etapa 5.9e).

A 5.9d reprovou o módulo pediátrico no teste do VinDr-PCXR (AUC 0,698; sensibilidade 0,088) e o
Grad-CAM mostrou a evidência no abdome. Esta etapa mede quanto uma **adaptação com dados do
próprio domínio** recupera, no desenho da 5.9b: escolha só com dados de desenvolvimento, teste
relido uma vez para modelos que nunca o viram, resultado relatado como "com adaptação local" (o da
5.9d continua sendo o resultado de generalização).

**Dados do VinDr** (treino oficial, 7.728 imagens; um radiologista por imagem): mesma tarefa da
5.9d (Pneumonia ∪ Broncopneumonia ∪ Pleuropneumonia × "No finding"; idade < 18 ou ausente);
dividido **por imagem** (o VinDr não tem ID de paciente) em treino (85%) e validação (15%),
estratificado pelo rótulo, semente 42. Bronquite, bronquiolite e outras doenças ficam fora.

**Braços** (EfficientNet-B0 do ImageNet, protocolo da 5.3 + augmentation da 5.4c, 3 sementes):
- `vindr`: treino = treino do VinDr;
- `kermany_vindr`: treino = treino do `coorte_54c` (desenvolvimento do Kermany + A) + treino do
  VinDr.
Nos dois, a validação (parada antecipada e escolhas) é a **validação do VinDr**.

**Ponto de operação:** o domínio novo tem outra prevalência (~15% de pneumonia × ~74% no Kermany),
então o limiar principal é escolhido na validação do VinDr: o maior limiar de margem com
sensibilidade ≥ 0,90 (folga sobre a meta de 0,85). A margem 0 é relatada como secundária.

**Escolha:** maior AUC (conjunto das 3 sementes) na validação do VinDr; diferença < 0,005 →
`kermany_vindr` (mantém o conhecimento do Kermany). **Substitui o `coorte_54c` na ferramenta** se
for aprovado no teste do VinDr pelos critérios da 5.9d **e** mantiver AUC ≥ 0,95 na metade B do
teste oficial do Kermany (o módulo precisa continuar funcionando na população original).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Subset

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR, SPLITS_DIR, TABLES_DIR
from tcc_diag.seed import set_seed
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import data as D
from tcc_diag.vision import experiment as E
from tcc_diag.vision import remediation as R
from tcc_diag.vision import vindr as VD
from tcc_diag.vision.models import build_model
from tcc_diag.vision.train import RUNS_DIR, TrainConfig, fit, stratified_subset

ARCH = A.ARCH
SEED = 42
VAL_FRAC = 0.15
ARMS: tuple[str, ...] = ("vindr", "kermany_vindr")
TIE = 0.005
SENS_TARGET = 0.90
KERMANY_B_MIN_AUC = 0.95
RUN_ROOT: Path = RUNS_DIR / "59e_vindr"
TRAIN_DIR: Path = VD.RAW / "train"
TRAIN_LABELS: Path = VD.RAW / "image_labels_train.csv"
TRAIN_TABLE: Path = INTERIM_DIR / "vindr_pcxr_treino.csv"
SPLIT_FILE: Path = SPLITS_DIR / "vindr_pcxr_treino_divisao.csv"
CRITERIA_FILE: Path = METRICS_DIR / "13g_criterios_vindr_adaptacao.json"
PREP_FILE: Path = METRICS_DIR / "13g_preparo.json"
OP_FILE: Path = METRICS_DIR / "13g_pontos_operacao.json"
MANIFEST: Path = METRICS_DIR / "13g_teste_manifesto.json"
TEST_PREDS: Path = TABLES_DIR / "13g_vindr_teste_predicoes.csv"  # fora do git (termo de uso)
B_PREDS: Path = TABLES_DIR / "13g_kermany_b_predicoes.csv"
GRADCAM_FILE: Path = VD.GRADCAM_FILE.parent / "gradcam_adaptado.npz"

CRITERIA = {
    "etapa": "5.9e",
    "dados_vindr": "treino oficial do VinDr-PCXR (7.728), tarefa da 5.9d (pneumonia x 'No "
                   "finding', idade < 18 ou ausente); divisão por imagem (sem ID de paciente) "
                   "treino 85% / validação 15%, estratificada pelo rótulo, semente 42; mesmo "
                   "pré-processamento da 5.9d (janela por percentis 0,5-99,5)",
    "bracos": {
        "vindr": "EfficientNet-B0 ImageNet, protocolo 5.3 + augmentation 5.4c, treino = treino "
                 "do VinDr, validação = validação do VinDr; 3 sementes",
        "kermany_vindr": "igual, treino = treino do coorte_54c (Kermany desenvolvimento + A) + "
                         "treino do VinDr; validação = validação do VinDr; 3 sementes",
    },
    "ponto_operacao": "temperatura e limiar na validação do VinDr; limiar principal = maior "
                      "margem com sensibilidade >= 0,90 na validação; margem 0 secundária",
    "escolha": "maior AUC (conjunto das 3 sementes) na validação do VinDr; diferença < 0,005 -> "
               "kermany_vindr",
    "criterios_teste_vindr": "os da 5.9d no limiar principal: aprovado = AUC >= 0,90, "
                             "sensibilidade >= 0,85 e especificidade >= 0,70; parcial = AUC >= "
                             "0,80; reprovado = AUC < 0,80",
    "substituicao_na_ferramenta": "o escolhido substitui o coorte_54c se for aprovado no teste "
                                  "do VinDr E tiver AUC >= 0,95 na metade B do teste oficial do "
                                  "Kermany; senão, nada muda",
    "leituras": "teste do VinDr e metade B do Kermany lidos uma vez para os dois braços, depois de "
                "congelados pontos de operação e escolha",
    "ressalva": "o teste do VinDr já foi lido na 5.9d para outros modelos; o resultado é 'com "
                "adaptação local' e não substitui o da 5.9d; divisão por imagem (possível mesmo "
                "paciente em treino e validação, não no teste oficial, separado pelos autores)",
    "descritivo": "IC por bootstrap de imagens; faixas de idade; outros grupos; Grad-CAM do "
                  "escolhido x caixas (como na 5.9d); duplicatas pHash entre o treino e o teste do "
                  "VinDr",
    "duplicatas": "pHash 64 bits, distância de Hamming <= 4, entre o treino oficial e o teste do "
                  "VinDr e entre as partes treino e validação da divisão; as métricas do teste "
                  "também são relatadas sem as imagens do teste que têm duplicata no treino; se "
                  "mais de 5% das imagens do teste (população da tarefa) tiverem duplicata, essa "
                  "análise sem duplicatas passa a ser a principal",
}
DUP_MAX_FRAC = 0.05


def dup_analysis_is_primary(n_test_with_dup: int, n_test: int) -> bool:
    """Regra pré-registrada: duplicatas em mais de 5% do teste → análise sem elas é a principal."""
    return n_test_with_dup > DUP_MAX_FRAC * n_test


# ------------------------------------------------------------------ divisão e tabelas


def split_train(labels: pd.DataFrame) -> pd.DataFrame:
    """Divisão treino/validação do treino oficial, só com os rótulos (antes de ver imagens)."""
    L = labels.copy()
    L["part"] = "fora"
    task = L["y"].notna().to_numpy()
    idx = np.flatnonzero(task)
    k = round(1 / VAL_FRAC)
    _, v = next(StratifiedKFold(k, shuffle=True, random_state=SEED)
                .split(idx, L["y"].to_numpy()[idx]))
    L.loc[L.index[idx], "part"] = "treino"
    L.loc[L.index[idx[v]], "part"] = "validacao"
    return L


def vindr_parts(T: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Treino e validação do VinDr (tarefa, idade < 18 ou ausente) com cache_path, y e aspect."""
    T = pd.read_csv(TRAIN_TABLE) if T is None else T
    T = T[VD.in_population(T)]
    out = {}
    for k, name in (("train", "treino"), ("val", "validacao")):
        p = T[T["part"] == name]
        out[k] = pd.DataFrame({"cache_path": p["cache_percentil"].to_numpy(),
                               "y": p["y"].astype(int).to_numpy(),
                               "aspect": (p["cols"] / p["rows"]).to_numpy(),
                               "image_id": p["image_id"].to_numpy(), "origem": "vindr"})
    return out


def kermany_coorte_train() -> pd.DataFrame:
    K = A.ab_table()
    k = K[K[A.SPLIT_COL] == "train"]
    return pd.DataFrame({"cache_path": k["cache_path"].to_numpy(),
                         "y": k["y"].astype(int).to_numpy(),
                         "aspect": k["aspect"].to_numpy(), "image_id": k["relpath"].to_numpy(),
                         "origem": "kermany"})


def parts(arm: str) -> dict[str, pd.DataFrame]:
    if arm not in ARMS:
        raise ValueError(arm)
    V = vindr_parts()
    tr = V["train"] if arm == "vindr" else pd.concat([kermany_coorte_train(), V["train"]],
                                                     ignore_index=True)
    return {"train": tr.reset_index(drop=True), "val": V["val"]}


# ------------------------------------------------------------------ treino


def make_config(arm: str, seed: int, *, win: dict | None = None) -> TrainConfig:
    if arm not in ARMS:
        raise ValueError(arm)
    win = win or E.winner()
    return TrainConfig(arch=ARCH, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]), dataset=f"59e_{arm}", init="imagenet",
                       **R.C.arm_config["aleatoria"])


def grid() -> list[dict]:
    return [{"arm": a, "seed": s} for s in E.SEEDS for a in ARMS]


def run_dir(arm: str, seed: int) -> Path:
    return RUN_ROOT / f"{arm}_s{seed}"


def model_dirs() -> dict[str, list[Path]]:
    return {a: [run_dir(a, s) for s in E.SEEDS] for a in ARMS}


def run_arm(arm: str, seed: int, *, log: Callable[[str], None] | None = print) -> dict:
    cfg = make_config(arm, seed)
    set_seed(cfg.seed)
    model = build_model(cfg.arch, dropout=cfg.dropout)
    P = parts(arm)
    tr, va = P["train"], P["val"]
    aspect = D.AspectAug(cfg.aspect_aug, cfg.aspect_cap, cfg.aspect_fill)
    ds_tr = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast, train=True,
                          aspects=tr["aspect"], aspect_aug=aspect,
                          band_aug=D.BandAug(cfg.band_p, cfg.band_max))
    ds_va = D.XrayDataset(va["cache_path"], va["y"], contrast=cfg.contrast)
    ds_ev = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast)
    sub = stratified_subset(tr["y"].to_numpy(), 1000, seed=cfg.seed)
    tl = D.make_loader(ds_tr, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed,
                       num_workers=cfg.num_workers)
    vl = D.make_loader(ds_va, batch_size=64, num_workers=cfg.num_workers)
    el = D.make_loader(Subset(ds_ev, sub.tolist()), batch_size=64, num_workers=cfg.num_workers)
    cw = D.class_weights(tr["y"].to_numpy()) if cfg.class_weighted else None
    d = run_dir(arm, seed)
    s = fit(model, tl, vl, cfg, d, train_eval_loader=el, class_weight=cw, log=log)
    vp = pd.read_csv(d / "val_preds.csv")
    vp.insert(0, "image_id", va["image_id"].to_numpy())
    vp.to_csv(d / "val_preds.csv", index=False)
    (d / "post.json").write_text(json.dumps({"n_train": len(tr), "n_val": len(va),
                                             "origens": tr["origem"].value_counts().to_dict()}),
                                 encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return s


def run_all(*, force: bool = False, log: Callable[[str], None] | None = print) -> list[dict]:
    from tcc_diag.vision.ablation import is_done

    out = []
    for i, g in enumerate(grid(), 1):
        d, cfg = run_dir(**g), make_config(**g)
        tag = f"[{i}/{len(grid())}] {d.name}"
        if not force and is_done(d, cfg):
            if log:
                log(f"{tag}: já executada")
            out.append(g)
            continue
        if log:
            log(f"{tag}: treinando")
        r = run_arm(**g, log=log)
        if log:
            log(f"{tag}: melhor época {r['best']['epoch']}, AUC val {r['best']['val_auc']:.4f}, "
                f"{r['total_s'] / 60:.1f} min")
        out.append(g)
    return out


# ------------------------------------------------------------------ escolha


def choose(val_auc: dict[str, float], tie: float = TIE) -> str:
    """Maior AUC na validação do VinDr; diferença < tie → kermany_vindr."""
    d = val_auc["vindr"] - val_auc["kermany_vindr"]
    return "vindr" if d >= tie else "kermany_vindr"


def replaces_tool(verdict: str, auc_b: float) -> bool:
    return verdict == "aprovado" and auc_b >= KERMANY_B_MIN_AUC


# ------------------------------------------------------------------ duplicatas treino × teste


def phash(img: np.ndarray) -> int:
    """pHash (64 bits) de uma imagem uint8 2D, como inteiro."""
    import imagehash
    from PIL import Image

    return int(str(imagehash.phash(Image.fromarray(img))), 16)


def cross_pairs(h_a, h_b, max_dist: int = 4) -> pd.DataFrame:
    """Pares (i em a, j em b) com distância de Hamming do pHash ≤ max_dist."""
    a = np.asarray(h_a, dtype=np.uint64)
    b = np.asarray(h_b, dtype=np.uint64)
    out = []
    for j, hb in enumerate(b):
        x = np.bitwise_xor(a, hb)
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for i in np.flatnonzero(d <= max_dist):
            out.append((int(i), j, int(d[i])))
    return pd.DataFrame(out, columns=["i", "j", "dist"])
