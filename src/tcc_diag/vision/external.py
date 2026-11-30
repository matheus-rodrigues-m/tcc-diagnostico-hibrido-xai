"""Validação externa no RSNA (etapa 5.6): sem ajuste, com ajuste fino curto e Grad-CAM × caixas.

**Domínio.** RSNA Pneumonia Detection Challenge (Shih et al. 2019): adultos (idade mediana 49),
DICOM 1024 × 1024, outro país e outro sistema; o Kermany é pediátrico (1–5 anos). Tarefa principal:
opacidade × normal (D4.3); análise secundária: alvo oficial (opacidade × todo o resto).

**Confundidor de incidência (T12, T25).** AP tem 74% de opacidades na tarefa principal; PA, 16%. A
incidência sozinha dá AUC 0,795. Por isso:
- o ajuste fino usa só o subconjunto **equilibrado por incidência** (D4.9);
- além da AUC geral, relata-se a AUC **dentro de cada incidência**, que não pode vir da incidência.

**Três perguntas, nesta ordem (pré-registro em `13_criterios_rsna.json`, antes dos treinos):**
1. **Sem ajuste (zero-shot):** as 9 redes da 5.3 e os 12 modelos remediados (5.4b/5.4c) no teste
   do RSNA. Comparações: as 3 arquiteturas (T27; DeLong com Holm) e os 4 braços remediados contra a
   referência (D5.37; DeLong com Holm). Ponto de operação: o do Kermany (margem 0), tal como seria
   usado; secundário: limiar de Youden no `ft_val` equilibrado do RSNA.
2. **Ajuste fino curto:** mesmo protocolo da 5.3 (dois estágios, até 30 épocas, paciência 7) no
   `ft_train` equilibrado (3.582 imagens), validação no `ft_val` equilibrado (598).
   - 3 arquiteturas × 3 sementes partindo do checkpoint do Kermany (`init="kermany"`);
   - controle: EfficientNet-B0 × 3 sementes partindo só do ImageNet (`init="imagenet"`). Responde se
     o pré-treino pediátrico ajuda.
   O RSNA não tem identificador de paciente real (T11): o resultado do ajuste fino é um **limite
   superior otimista**.
3. **Grad-CAM × caixas** (positivos do teste): *pointing game*, energia na caixa e IoU do mapa
   binarizado (limiar 0,5 do máximo; Ennab et al. 2025, p. 7–8), comparados com dois mapas de
   referência: uniforme (acaso) e a **média das caixas do treino** (onde as opacidades costumam
   estar). As caixas são, em sua maioria, de leitura única (Shih et al. 2019, p. 4).

**Leitura única do teste do RSNA.** Os pontos de operação dos modelos ajustados (temperatura,
limiares) vêm do `ft_val` e são congelados antes de qualquer predição do teste; o manifesto
registra a ordem e os hashes.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import Subset

from tcc_diag.paths import METRICS_DIR, PROCESSED_DIR, RAW_DIR, TABLES_DIR
from tcc_diag.seed import set_seed
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import remediation as R
from tcc_diag.vision.models import build_model
from tcc_diag.vision.train import (
    RUNS_DIR,
    TrainConfig,
    fit,
    load_checkpoint,
    predict,
    stratified_subset,
)

REF = V.REF_ARCH
FT_DIR: Path = RUNS_DIR / "56_rsna"
OUT_DIR: Path = PROCESSED_DIR / "rsna_ext"
LABELS_CSV: Path = RAW_DIR / "rsna_pneumonia" / "stage_2_train_labels.csv"
CRITERIA_FILE: Path = METRICS_DIR / "13_criterios_rsna.json"
OP_FILE: Path = METRICS_DIR / "13_pontos_operacao.json"
TEST_MANIFEST: Path = METRICS_DIR / "13_teste_manifesto.json"
TEST_PREDS: Path = TABLES_DIR / "13_rsna_teste_predicoes.csv"
RSNA_SIZE = 1024
N_BOOT = 2000

CRITERIA = {
    "etapa": "5.6",
    "teste": "fold de teste do RSNA (8.007 imagens; 30% por classe × incidência), lido uma vez",
    "tarefa_principal": "opacidade × normal (4.459 imagens: 1.803 × 2.656); secundária: alvo "
                        "oficial (opacidade × todo o resto, 8.007)",
    "metrica_principal": "AUC (margem) do conjunto de 3 sementes, geral e dentro de AP e de PA, "
                         "com IC 95% por bootstrap de imagens (2.000; sem ID de paciente, T11)",
    "zero_shot": {
        "modelos": "9 redes da 5.3 + 12 remediadas (5.4b e 5.4c, 2 braços × 3 sementes cada)",
        "ponto_operacao": "o congelado no Kermany (margem 0); secundário: Youden no ft_val "
                          "equilibrado do RSNA",
        "comparacoes": ["3 arquiteturas (DeLong, Holm; T27)",
                        "4 braços remediados × referência (DeLong, Holm; D5.37)"],
    },
    "ajuste_fino": {
        "protocolo": "o da 5.3 (dois estágios, até 30 épocas, paciência 7, AUC de validação), "
                     "ft_train equilibrado por incidência (3.582), ft_val equilibrado (598)",
        "grade": "3 arquiteturas × 3 sementes a partir do Kermany; controle: EfficientNet-B0 × 3 "
                 "sementes a partir do ImageNet",
        "ponto_operacao": "temperatura no ft_val; limiar principal margem 0; secundário Youden",
        "comparacoes": ["3 arquiteturas (DeLong, Holm)", "Kermany × ImageNet na EfficientNet-B0 "
                        "(DeLong)", "zero-shot × ajuste fino na referência (descritivo)"],
        "ressalva": "sem ID de paciente (T11): limite superior otimista",
    },
    "gradcam_caixas": {
        "imagens": "opacidades do teste (com caixa)",
        "modelos": "referência zero-shot, referência ajustada a partir do Kermany e a partir do "
                   "ImageNet (3 sementes cada)",
        "metricas": ["pointing game (pico do mapa dentro de uma caixa)", "energia na caixa",
                     "IoU do mapa ≥ 0,5 × máximo com a união das caixas"],
        "referencias": ["mapa uniforme (acaso)", "média das caixas do ft_train"],
    },
    "auditoria": "margem por incidência nas normais do teste (T25); massa do mapa na faixa "
                 "superior por incidência (marcadores como 'AP PORTABLE', D4.4)",
    "sem_criterio_de_aprovacao": "validação externa só relatada (plano mestre §5): queda esperada",
}


# ------------------------------------------------------------------ tabelas e caixas


def rsna_parts() -> dict:
    """ft_train/ft_val equilibrados (tarefa principal) e o teste completo."""
    Rt = D.rsna_table()
    bal = Rt["ft_balanced"].astype(bool)
    out = {"train": Rt[(Rt["split"] == "ft_train") & bal],
           "val": Rt[(Rt["split"] == "ft_val") & bal],
           "test": Rt[Rt["split"] == "test"]}
    for k in ("train", "val"):
        out[k] = out[k].assign(y=out[k]["y"].astype(int)).reset_index(drop=True)
    out["test"] = out["test"].reset_index(drop=True)
    return out


def boxes() -> pd.DataFrame:
    """Caixas das opacidades (coordenadas da imagem de 1024 px)."""
    lab = pd.read_csv(LABELS_CSV).dropna(subset=["x"])
    return lab[["patientId", "x", "y", "width", "height"]].reset_index(drop=True)


def box_mask(bx: pd.DataFrame, size: int = G.INPUT) -> np.ndarray:
    """União das caixas de uma imagem, na grade size × size da entrada da rede."""
    m = np.zeros((size, size), bool)
    f = size / RSNA_SIZE
    for x, y, w, h in bx[["x", "y", "width", "height"]].to_numpy():
        c0, r0 = int(np.floor(x * f)), int(np.floor(y * f))
        c1, r1 = int(np.ceil((x + w) * f)), int(np.ceil((y + h) * f))
        m[max(r0, 0):min(r1, size), max(c0, 0):min(c1, size)] = True
    return m


def masks_for(ids, bx: pd.DataFrame | None = None, size: int = G.INPUT) -> np.ndarray:
    bx = boxes() if bx is None else bx
    by = dict(tuple(bx.groupby("patientId")))
    empty = bx.iloc[:0]
    return np.stack([box_mask(by.get(i, empty), size) for i in ids])


# ------------------------------------------------------------------ medidas de localização


def pointing_game(mass: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """1 se o pico do mapa cai dentro da união das caixas (empates: o primeiro pico)."""
    flat = mass.reshape(len(mass), -1)
    peak = flat.argmax(1)
    return masks.reshape(len(masks), -1)[np.arange(len(peak)), peak].astype(float)


def box_energy(mass: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Fração da massa do mapa dentro das caixas (mapa uniforme = fração da área)."""
    m = mass / mass.reshape(len(mass), -1).sum(1)[:, None, None]
    return (m * masks).reshape(len(m), -1).sum(1)


def box_iou(mass: np.ndarray, masks: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """IoU entre o mapa binarizado (≥ thr × máximo; Ennab 2025, p. 8) e a união das caixas."""
    u = G.to_unit(mass) >= thr
    inter = (u & masks).reshape(len(u), -1).sum(1)
    union = (u | masks).reshape(len(u), -1).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


# ------------------------------------------------------------------ ajuste fino


def ft_grid() -> list[dict]:
    g = [{"arch": a, "init": "kermany", "seed": s} for s in E.SEEDS for a in E.ARCHS]
    return g + [{"arch": REF, "init": "imagenet", "seed": s} for s in E.SEEDS]


def ft_config(arch: str, init: str, seed: int, *, win: dict | None = None) -> TrainConfig:
    if init not in ("kermany", "imagenet"):
        raise ValueError(init)
    win = win or E.winner()
    return TrainConfig(arch=arch, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]), dataset="rsna", init=init)


def ft_dir(arch: str, init: str, seed: int) -> Path:
    return FT_DIR / f"{init}_{arch}_s{seed}"


def ft_key(arch: str, init: str) -> str:
    return f"rsna_{init}_{arch}"


def initial_model(cfg: TrainConfig) -> torch.nn.Module:
    if cfg.init == "kermany":
        model, ckpt = load_checkpoint(E.run_dir(cfg.arch, cfg.seed) / "best.pt", "cpu")
        if ckpt["config"]["arch"] != cfg.arch or ckpt["config"]["seed"] != cfg.seed:
            raise RuntimeError("checkpoint do Kermany não corresponde à configuração")
        return model
    return build_model(cfg.arch, dropout=cfg.dropout)


def run_finetune(cfg: TrainConfig, out_dir: Path, *, train_eval_n: int = 1000,
                 log: Callable[[str], None] | None = print) -> dict:
    set_seed(cfg.seed)
    model = initial_model(cfg)
    parts = rsna_parts()
    tr, va = parts["train"], parts["val"]
    ds_tr = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast, train=True)
    ds_va = D.XrayDataset(va["cache_path"], va["y"], contrast=cfg.contrast)
    ds_ev = D.XrayDataset(tr["cache_path"], tr["y"], contrast=cfg.contrast)
    sub = stratified_subset(tr["y"].to_numpy(), train_eval_n, seed=cfg.seed)
    loaders = {
        "train": D.make_loader(ds_tr, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed,
                               num_workers=cfg.num_workers),
        "val": D.make_loader(ds_va, batch_size=64, num_workers=cfg.num_workers),
        "eval": D.make_loader(Subset(ds_ev, sub.tolist()), batch_size=64,
                              num_workers=cfg.num_workers)}
    cw = D.class_weights(tr["y"].to_numpy()) if cfg.class_weighted else None
    summary = fit(model, loaders["train"], loaders["val"], cfg, out_dir,
                  train_eval_loader=loaders["eval"], class_weight=cw, log=log)
    vp = pd.read_csv(Path(out_dir) / "val_preds.csv")
    vp.insert(0, "patientId", va["patientId"].to_numpy())
    vp["view"] = va["view"].to_numpy()
    vp.to_csv(Path(out_dir) / "val_preds.csv", index=False)
    (Path(out_dir) / "post.json").write_text(json.dumps({"init": cfg.init}), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return summary


def run_all_ft(*, force: bool = False, log: Callable[[str], None] | None = print) -> list[dict]:
    from tcc_diag.vision.ablation import is_done

    win = E.winner()
    done = []
    for i, g in enumerate(ft_grid(), 1):
        cfg = ft_config(**g, win=win)
        d = ft_dir(**g)
        tag = f"[{i}/{len(ft_grid())}] {d.name}"
        if not force and is_done(d, cfg):
            if log:
                log(f"{tag}: já executada")
            done.append(g)
            continue
        if log:
            log(f"{tag}: treinando")
        s = run_finetune(cfg, d, log=log)
        if log:
            log(f"{tag}: melhor época {s['best']['epoch']}, AUC ft_val {s['best']['val_auc']:.4f}, "
                f"{s['total_s'] / 60:.1f} min")
        done.append(g)
    return done


# ------------------------------------------------------------------ modelos avaliados


def zero_shot_models() -> dict:
    """nome → pasta: 9 redes da 5.3 e 12 remediadas."""
    out = {V.model_key(g["arch"], g["seed"]): E.run_dir(**g) for g in E.grid()}
    for st in (R.B, R.C):
        tag = st.prefix[-1]  # "b" ou "c"
        for g in R.grid(st):
            out[f"rem{tag}_{g['arm']}_s{g['seed']}"] = R.run_dir(st, **g)
    return out


def ft_models() -> dict:
    return {f"{ft_key(g['arch'], g['init'])}_s{g['seed']}": ft_dir(**g) for g in ft_grid()}


def ftval_margins() -> dict:
    """Margens no ft_val equilibrado (mesma ordem em todos): zero-shot (`rsna_ftval_preds.csv` da
    avaliação posterior das etapas 5.2–5.4c) e ajustados (`val_preds.csv`)."""
    va = rsna_parts()["val"]
    out = {"y": va["y"].to_numpy(), "view": va["view"].to_numpy()}
    for name, d in zero_shot_models().items():
        r = pd.read_csv(d / "rsna_ftval_preds.csv")
        if not (r["patientId"].to_numpy() == va["patientId"].to_numpy()).all():
            raise RuntimeError(f"{name}: ft_val em outra ordem")
        out[name] = r["margin"].to_numpy()
    for name, d in ft_models().items():
        r = pd.read_csv(d / "val_preds.csv")
        if not (r["patientId"].to_numpy() == va["patientId"].to_numpy()).all():
            raise RuntimeError(f"{name}: ft_val em outra ordem")
        out[name] = r["margin"].to_numpy()
    return out


def ensemble_names() -> dict:
    """conjunto → colunas das sementes."""
    ens = {f"ens_{a}": [V.model_key(a, s) for s in E.SEEDS] for a in E.ARCHS}
    for tag in ("b", "c"):
        for arm in R.B.arms:
            ens[f"ens_rem{tag}_{arm}"] = [f"rem{tag}_{arm}_s{s}" for s in E.SEEDS]
    for g in {(g["arch"], g["init"]) for g in ft_grid()}:
        k = ft_key(*g)
        ens[f"ens_{k}"] = [f"{k}_s{s}" for s in E.SEEDS]
    return dict(sorted(ens.items()))


# ------------------------------------------------------------------ congelamento e leitura


def operating_points(fv: dict) -> dict:
    """Pontos de operação no ft_val equilibrado para conjuntos e sementes (temperatura e Youden).
    Os zero-shot também recebem a temperatura e o limiar do Kermany (arquivo da 5.4)."""
    y = fv["y"]
    ops = {}
    for ens, cols in ensemble_names().items():
        for c in cols:
            ops[c] = V.operating_point(fv[c], y)
        ops[ens] = V.operating_point(np.mean([fv[c] for c in cols], axis=0), y)
    return ops


def freeze_operating_points(force: bool = False) -> dict:
    fv = ftval_margins()
    content = {"ftval_sha256": V.array_sha256(fv["y"], *[fv[k] for k in sorted(fv)
                                                          if k not in ("y", "view")]),
               "criterios_sha256": V.file_sha256(CRITERIA_FILE),
               "modelos": operating_points(fv)}
    return V.freeze_document(OP_FILE, json.loads(json.dumps(content)), force=force)


def predict_rsna_test(log: Callable[[str], None] | None = print) -> pd.DataFrame:
    te = rsna_parts()["test"]
    ds = D.XrayDataset(te["cache_path"], np.zeros(len(te), int), contrast="raw")
    loader = D.make_loader(ds, batch_size=64, num_workers=4)
    out = te[["patientId", "view", "class", "y", "y_official", "n_boxes", "age", "sex"]].copy()
    for name, d in {**zero_shot_models(), **ft_models()}.items():
        model, _ = load_checkpoint(d / "best.pt", "cuda")
        logits, _ = predict(model, loader, torch.device("cuda"), amp=True)
        out[name] = logits[:, 1] - logits[:, 0]
        if log:
            log(f"teste RSNA: {name}")
        del model
        torch.cuda.empty_cache()
    return out


def read_test(*, force: bool = False, log: Callable[[str], None] | None = print) -> dict:
    """Congela os pontos de operação e só então prediz o teste (uma vez)."""
    frozen = freeze_operating_points()
    if log:
        log(f"pontos de operação congelados em {frozen['criado_em']}")
    if TEST_MANIFEST.exists() and not force:
        return json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))
    started = datetime.now().isoformat(timespec="seconds")
    table = predict_rsna_test(log)
    TEST_PREDS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TEST_PREDS, index=False, float_format="%.6f")
    manifest = {"criterios_sha256": V.file_sha256(CRITERIA_FILE),
                "pontos_operacao_sha256": V.file_sha256(OP_FILE),
                "pontos_operacao_criado_em": frozen["criado_em"],
                "teste_iniciado_em": started,
                "teste_concluido_em": datetime.now().isoformat(timespec="seconds"),
                "n_imagens": len(table), "predicoes": TEST_PREDS.name,
                "predicoes_sha256": V.file_sha256(TEST_PREDS)}
    TEST_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------ Grad-CAM no RSNA


GRADCAM_SETS = {"zero_shot": lambda s: E.run_dir(REF, s),
                "ft_kermany": lambda s: ft_dir(REF, "kermany", s),
                "ft_imagenet": lambda s: ft_dir(REF, "imagenet", s)}


def run_gradcam(log: Callable[[str], None] | None = print) -> Path:
    """Mapas (massas 7 × 7 por semente) da referência nas opacidades e nas normais do teste."""
    te = rsna_parts()["test"]
    te = te[te["y"].notna()].reset_index(drop=True)
    x = torch.stack([D.XrayDataset(te["cache_path"], np.zeros(len(te), int))[i][0]
                     for i in range(len(te))])
    out = {"patientId": te["patientId"].to_numpy(), "y": te["y"].to_numpy().astype(int),
           "view": te["view"].to_numpy()}
    for name, path_of in GRADCAM_SETS.items():
        for s in E.SEEDS:
            model, _ = load_checkpoint(path_of(s) / "best.pt", "cuda")
            cam, mg = G.gradcam(model, REF, x)
            out[f"{name}_{REF}_s{s}_massa"] = G.to_mass(cam).astype(np.float32)
            out[f"{name}_margem_s{s}"] = mg
            if log:
                log(f"Grad-CAM {name} s{s}: {len(x)} imagens")
            del model
            torch.cuda.empty_cache()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "gradcam_teste.npz"
    np.savez_compressed(path, **out)
    return path


def box_prior(size: int = G.INPUT) -> np.ndarray:
    """Média das máscaras de caixa das opacidades do ft_train (onde as opacidades costumam
    estar)."""
    tr = D.rsna_table()
    tr = tr[(tr["split"] == "ft_train") & (tr["target"] == 1)]
    return masks_for(tr["patientId"], size=size).mean(0)


# ------------------------------------------------------------------ estatística


def boot_index(n: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Reamostras de imagens (n_boot, n). Sem ID de paciente no RSNA (T11): bootstrap por imagem."""
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def auc_with_ci(y, s, idx: np.ndarray) -> dict:
    """AUC (margem) e IC 95% percentil com as reamostras `idx` (as mesmas para todos os modelos,
    para que as diferenças sejam pareadas)."""
    from tcc_diag.vision.ablation import auc_rows

    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    boots = auc_rows(y[idx], s[idx])
    return {"auc": float(roc_auc_score(y, s)), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "boots": boots}
