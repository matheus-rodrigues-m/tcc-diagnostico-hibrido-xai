"""Avaliação clínica no teste oficial do Kermany (etapa 5.4).

**Avaliação única e pré-registrada.** Tudo o que depende de dados é decidido **só na validação**
e congelado num arquivo com data e hora (`11_pontos_operacao.json`) **antes** da primeira leitura
do teste. O arquivo inclui:
- a temperatura e os limiares de cada modelo;
- o protocolo de análise: modelo principal, limiar principal, comparações e bootstrap.

Depois, `predict_test` gera as predições do teste uma única vez, e o manifesto registra o hash
do arquivo congelado e o horário. Kuhn & Johnson (2013, p. 425): o limiar não pode vir do teste
nem do treino, porque Ewald (2006) mostrou que limiares derivados *post hoc* exageram o
desempenho no teste.

**Calibração: temperature scaling** (Guo et al. 2017). Um único número T divide a margem
(logit₁ − logit₀), e p = σ(margem / T). T é ajustado na validação por máxima verossimilhança.
- Não muda a ordem das imagens: AUC e decisões no limiar de margem 0 ficam iguais.
- Só corrige o excesso de confiança visto na 5.3 (perda de validação subindo com a AUC parada).

**Limiares** (na margem; o equivalente na probabilidade calibrada é σ(limiar / T)):
- **principal: margem 0**, ou seja, p = 0,5. Com os pesos de classe do treino, a margem 0 é a
  fronteira de quem trata as duas classes como igualmente prováveis. Mesmo critério do módulo
  tabular (limiar 0,5 na probabilidade calibrada), onde Youden não trouxe ganho (etapa 2.4);
- **secundário: Youden J** na validação (Kuhn & Johnson 2013, p. 424), relatado à parte. Na
  validação, ele já se mostrou instável entre sementes (margem de −2,3 a +1,9).

**Intervalos de confiança:** bootstrap por **grupo de paciente**, com 2.000 reamostragens e
percentis. O teste tem 624 imagens de 427 pacientes, e imagens do mesmo paciente não são
independentes; reamostrar imagens subestimaria a incerteza.

**Comparações:**
- **DeLong** para AUCs pareadas (DeLong et al. 1988; `stats.delong_test`), com correção de Holm
  para as 3 comparações entre arquiteturas;
- **McNemar exato** para as decisões pareadas no limiar principal.
Os dois testes supõem imagens independentes, então a diferença de AUC também é relatada com
bootstrap por paciente.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from tcc_diag.metrics import binary_metrics
from tcc_diag.paths import KERMANY_RAW_DIR, METRICS_DIR, TABLES_DIR
from tcc_diag.vision import data as D
from tcc_diag.vision.io import read_kermany
from tcc_diag.vision.preprocess import resize_square
from tcc_diag.vision.train import TrainConfig, kermany_datasets, load_checkpoint, predict

REF_ARCH = "efficientnet_b0"
OP_FILE: Path = METRICS_DIR / "11_pontos_operacao.json"
TEST_MANIFEST: Path = METRICS_DIR / "11_teste_manifesto.json"
TEST_PREDS: Path = TABLES_DIR / "11_teste_predicoes.csv"
INVENTORY: Path = D.KERMANY_INVENTORY
N_BOOT = 2000

PROTOCOL = {
    "modelo_principal": "ens_efficientnet_b0",
    "modelo_principal_descricao": "média das margens das 3 sementes da EfficientNet-B0 "
                                  "(arquitetura de referência, D5.17), com a temperatura "
                                  "ajustada sobre a margem média",
    "limiar_principal": "margem 0 (p calibrada = 0,5)",
    "limiar_secundario": "Youden J na validação de cada modelo",
    "metricas": ["auc", "pr_auc", "accuracy", "sensitivity", "specificity", "ppv", "npv",
                 "f1", "mcc", "brier", "ece"],
    "ic": f"bootstrap por grupo de paciente, {N_BOOT} reamostragens, percentis 2,5–97,5",
    "comparacoes": "DeLong (Holm) e McNemar exato entre os ensembles das 3 arquiteturas; "
                   "ensemble × sementes isoladas só descritivo",
    "diagnosticos": "especificidade validação × teste; tercis de tamanho original; teste "
                    "deduplicado (618); sensibilidade por subtipo; desacordo entre sementes",
    "metas_plano": {"auc": 0.95, "sensitivity": 0.95, "accuracy": 0.90, "specificity": 0.80},
}


# ------------------------------------------------------------------ calibração e limiar


def _sigmoid(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -z))


def nll(margin, y, T: float = 1.0) -> float:
    """Log-loss média de p = σ(margem / T), calculada de forma estável."""
    z = np.asarray(margin, np.float64) / T
    y = np.asarray(y)
    return float(np.mean(np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z))))


def fit_temperature(margin, y, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """T que minimiza a log-loss (busca em log T, limitada)."""
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    r = minimize_scalar(lambda lt: nll(margin, y, float(np.exp(lt))), bounds=(lo, hi),
                        method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


def calibrated_proba(margin, T: float) -> np.ndarray:
    return _sigmoid(np.asarray(margin, np.float64) / T)


def youden_threshold(margin, y) -> float:
    """Limiar de margem que maximiza J = sensibilidade + especificidade − 1 (regra: margem ≥ t
    → pneumonia). Em caso de empate, fica o maior limiar (o mais conservador)."""
    fpr, tpr, thr = roc_curve(y, margin)
    j = tpr - fpr
    ok = np.isfinite(thr) & np.isclose(j, j.max())
    return float(thr[ok].max())


def ece(y, p, n_bins: int = 10) -> float:
    """Erro de calibração esperado (faixas de largura igual; Guo et al. 2017)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum(np.mean(b == k) * abs(p[b == k].mean() - y[b == k].mean())
                     for k in range(n_bins) if np.any(b == k)))


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(
        n=("y", "size"), previsto=("p", "mean"), observado=("y", "mean"))
    return df.reset_index()


def operating_point(margin, y) -> dict:
    """Temperatura e limiares de um modelo, só a partir da validação."""
    T = fit_temperature(margin, y)
    return {"T": T, "thr_principal": 0.0, "thr_youden": youden_threshold(margin, y),
            "val_nll_antes": nll(margin, y), "val_nll_depois": nll(margin, y, T),
            "val_ece_antes": ece(y, calibrated_proba(margin, 1.0)),
            "val_ece_depois": ece(y, calibrated_proba(margin, T))}


def val_ensemble(dirs, keep: tuple[str, ...] = ()) -> pd.DataFrame:
    """Validação salva das sementes (`val_preds.csv` de cada execução) → colunas `keep`, `y` e a
    margem média do conjunto. Base da temperatura e dos limiares congelados das etapas 5.9b, 5.9c
    e 5.9e (antes copiada nos scripts; etapa 6.3)."""
    vs = [pd.read_csv(Path(d) / "val_preds.csv") for d in dirs]
    if not vs:
        raise ValueError("nenhuma execução")
    for v in vs[1:]:
        if not np.array_equal(v["y"].to_numpy(), vs[0]["y"].to_numpy()):
            raise RuntimeError("as sementes não usam a mesma validação (ordem ou rótulos)")
    out = vs[0][[*keep, "y"]].copy()
    out["margin"] = np.mean([v["margin"].to_numpy() for v in vs], axis=0)
    return out


def ensemble_margins(margins: dict, archs, seeds) -> dict:
    """{"ens_<arch>": média das margens das sementes}."""
    return {f"ens_{a}": np.mean([margins[(a, s)] for s in seeds], axis=0) for a in archs}


def model_key(arch: str, seed: int) -> str:
    return f"{arch}_s{seed}"


# ------------------------------------------------------------------ métricas


def metrics_at(y, margin, *, T: float, thr: float = 0.0) -> dict:
    """Métricas no limiar de margem `thr`, com probabilidades calibradas por T.

    AUC e PR-AUC são calculadas sobre a margem: em float64, σ ainda satura acima de ~37."""
    y = np.asarray(y).astype(int)
    m = np.asarray(margin, np.float64)
    p = calibrated_proba(m, T)
    pred = (m >= thr).astype(int)
    out = binary_metrics(y, pred.astype(float), threshold=0.5)  # classes pelo limiar de margem
    for k in ("brier", "log_loss"):
        out.pop(k)
    out["auc"] = float(roc_auc_score(y, m))
    out["pr_auc"] = float(average_precision_score(y, m))
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece"] = ece(y, p)
    out["log_loss"] = nll(m, y, T)
    out.update(tp=int(np.sum((pred == 1) & (y == 1))), fp=int(np.sum((pred == 1) & (y == 0))),
               tn=int(np.sum((pred == 0) & (y == 0))), fn=int(np.sum((pred == 0) & (y == 1))))
    return out


def group_bootstrap_indices(groups, n_boot: int = N_BOOT, seed: int = 0) -> list[np.ndarray]:
    """Reamostra grupos (pacientes) com reposição; devolve os índices das imagens."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def bootstrap_ci(stat: Callable[[np.ndarray], float], boots: list[np.ndarray],
                 alpha: float = 0.05) -> tuple[float, float]:
    vals = np.array([stat(ix) for ix in boots], dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    """McNemar exato (binomial) sobre os pares discordantes: b = só A acerta, c = só B acerta."""
    y = np.asarray(y)
    ok_a, ok_b = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    b, c = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"so_a_acerta": b, "so_b_acerta": c, "p": p}


def holm(pvals) -> np.ndarray:
    """Correção de Holm (1979) para comparações múltiplas."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ------------------------------------------------------------------ congelamento e teste


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    return h.hexdigest()


def compute_operating_points(margins: dict, archs, seeds) -> dict:
    """Pontos de operação dos 9 modelos e dos 3 ensembles (só validação)."""
    y = margins["y"]
    models = {model_key(a, s): margins[(a, s)] for a in archs for s in seeds}
    models.update(ensemble_margins(margins, archs, seeds))
    return {k: operating_point(m, y) for k, m in models.items()}


def freeze_operating_points(margins: dict, archs, seeds, path: Path = OP_FILE,
                            force: bool = False, protocol: dict | None = None) -> dict:
    """Grava o arquivo congelado. Recusa sobrescrever um arquivo diferente sem `force`."""
    protocol = PROTOCOL if protocol is None else protocol
    ops = compute_operating_points(margins, archs, seeds)
    keys = sorted(k for k in margins if k != "y")
    payload = {"criado_em": datetime.now().isoformat(timespec="seconds"),
               "val_sha256": array_sha256(margins["y"], *[margins[k] for k in keys]),
               "protocolo": protocol, "modelos": ops}
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        same = (old["val_sha256"] == payload["val_sha256"] and old["protocolo"] == protocol
                and _close(old["modelos"], ops))
        if same:
            return old
        if not force:
            raise RuntimeError(f"{path.name} já existe com outro conteúdo; use force=True")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _close(a: dict, b: dict, tol: float = 1e-9) -> bool:
    if a.keys() != b.keys():
        return False
    return all(abs(a[k][f] - b[k][f]) <= tol * max(1.0, abs(b[k][f]))
               for k in a for f in b[k])


def freeze_document(path: Path, content: dict, force: bool = False) -> dict:
    """Pré-registro genérico: grava `content` com data e hora; se o arquivo já existe com o
    mesmo conteúdo, devolve o antigo (data original); se difere, recusa sem `force`."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "criado_em"} == content:
            return old
        if not force:
            raise RuntimeError(f"{path.name} já existe com outro conteúdo; use force=True")
    payload = {"criado_em": datetime.now().isoformat(timespec="seconds"), **content}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def counterfactual_params(table: pd.DataFrame | None = None) -> tuple[float, float]:
    """(fator de resolução, proporção-alvo) das intervenções: medianas do treino (etapa 5.4).
    Fator = √(área mediana das pneumonias / área mediana das normais)."""
    K = D.kermany_table(with_size=True) if table is None else table
    tr = K[K["split"] == "train"]
    area = tr["width"] * tr["height"]
    factor = float(np.sqrt(area[tr["y"] == 1].median() / area[tr["y"] == 0].median()))
    return factor, float(tr.loc[tr["y"] == 1, "aspect"].median())


def kermany_test_table() -> pd.DataFrame:
    """Teste oficial (624) com grupo de paciente, subtipo, deduplicação e tamanho original."""
    K = D.kermany_table()
    T = K[K["split"] == "test"].reset_index(drop=True)
    inv = pd.read_csv(INVENTORY, usecols=["relpath", "width", "height"])
    T = T.merge(inv, on="relpath", how="left", validate="one_to_one")
    T["area_mpx"] = T["width"] * T["height"] / 1e6
    return T


# ------------------------------------------------------------------ intervenções contrafactuais


def jpeg_roundtrip(img: np.ndarray, quality: int = 75) -> np.ndarray:
    """Recomprime em JPEG (tabelas padrão do IJG). Com qualidade 75, a média da tabela de
    luminância é 29,03, a mesma das pneumonias do treino e de todo o teste (etapa 4.1)."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img, np.uint8)).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def downscale(img: np.ndarray, factor: float) -> np.ndarray:
    """Reduz a resolução (mesma proporção) por interpolação de área."""
    h, w = img.shape
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return cv2.resize(np.ascontiguousarray(img, np.uint8), size, interpolation=cv2.INTER_AREA)


def crop_to_aspect(img: np.ndarray, aspect: float) -> np.ndarray:
    """Recorte central da altura até largura/altura = `aspect` (sem efeito se já for mais larga).
    No quadrado de 256 px, o conteúdo fica esticado na vertical, como numa imagem mais larga."""
    h, w = img.shape
    new_h = round(w / aspect)
    if new_h >= h:
        return img.copy()
    top = (h - new_h) // 2
    return img[top:top + new_h].copy()


def crop_width_to_aspect(img: np.ndarray, aspect: float) -> np.ndarray:
    """Recorte central da largura até largura/altura = `aspect` (o tórax fica mais largo no
    quadrado de 256 px): a direção oposta de `crop_to_aspect`."""
    h, w = img.shape
    new_w = round(h * aspect)
    if new_w >= w:
        return img.copy()
    left = (w - new_w) // 2
    return img[:, left:left + new_w].copy()


def crop_keep_geometry(img: np.ndarray, aspect: float) -> np.ndarray:
    """Controle: remove as mesmas faixas de cima e de baixo que `crop_to_aspect`, mas as
    substitui por preto, mantendo a altura. A geometria do tórax não muda; só se perde conteúdo."""
    h, w = img.shape
    c = crop_to_aspect(img, aspect)
    if c.shape[0] == h:
        return img.copy()
    top = (h - c.shape[0]) // 2
    out = np.zeros_like(img)
    out[top:top + c.shape[0]] = c
    return out


def band_variant(img: np.ndarray, aspect: float, *, fill: str = "black",
                 where: str = "vertical") -> np.ndarray:
    """Diagnóstico do controle `faixas` (etapa 5.4b): remove a mesma área que `crop_to_aspect`
    sem mudar a geometria, variando o preenchimento e o lado.

    - `fill`: "black" (0, como `crop_keep_geometry`), "mean" (média da imagem) ou "edge"
      (repete a última linha/coluna mantida);
    - `where`: "vertical" (faixas em cima e embaixo) ou "lateral" (a mesma área em faixas à
      esquerda e à direita)."""
    h, w = img.shape
    removed = h - crop_to_aspect(img, aspect).shape[0]
    if removed <= 0:
        return img.copy()
    out = img.copy()
    if where == "vertical":
        a, b = removed // 2, removed - removed // 2
        sl = [np.s_[:a, :], np.s_[h - b:, :]]
        edge = [np.repeat(img[a:a + 1], a, 0), np.repeat(img[h - b - 1:h - b], b, 0)]
    elif where == "lateral":
        cols = round(removed * w / h)
        a, b = cols // 2, cols - cols // 2
        sl = [np.s_[:, :a], np.s_[:, w - b:]]
        edge = [np.repeat(img[:, a:a + 1], a, 1), np.repeat(img[:, w - b - 1:w - b], b, 1)]
    else:
        raise ValueError(where)
    for region, e in zip(sl, edge, strict=True):
        if fill == "black":
            out[region] = 0
        elif fill == "mean":
            out[region] = np.uint8(round(float(img.mean())))
        elif fill == "edge":
            out[region] = e
        else:
            raise ValueError(fill)
    return out


def flat_border_runs(img: np.ndarray, tol: float = 3.0) -> dict:
    """Número de linhas/colunas lisas (desvio padrão < `tol` níveis de cinza) contíguas a partir
    de cada borda: faixas de colimação, preenchimento ou moldura (etapa 5.4b)."""
    g = np.asarray(img, dtype=np.float32)

    def run(flat: np.ndarray) -> int:
        nz = np.flatnonzero(~flat)
        return int(len(flat) if nz.size == 0 else nz[0])

    rows, cols = g.std(axis=1) < tol, g.std(axis=0) < tol
    return {"top": run(rows), "bottom": run(rows[::-1]), "left": run(cols),
            "right": run(cols[::-1])}


def counterfactual_variants(factor: float, aspect: float, quality: int = 75,
                            narrow_aspect: float = 1.0) -> dict:
    """Intervenções aplicadas à imagem original, antes do pipeline do cache.

    - `jpegQ`: compressão das pneumonias do treino e de todo o teste;
    - `resolucao`: resolução típica das pneumonias (mesma proporção);
    - `proporcao`: recorte vertical até a proporção típica das pneumonias (tórax esticado na
      vertical no quadrado);
    - `faixas`: controle de `proporcao` (mesmo conteúdo removido, geometria preservada);
    - `proporcao_inversa`: recorte lateral até `narrow_aspect` (tórax alargado no quadrado);
    - `combinada`: resolução + proporção + compressão.
    """
    return {
        "original": lambda g: g,
        f"jpeg{quality}": lambda g: jpeg_roundtrip(g, quality),
        "resolucao": lambda g: downscale(g, factor),
        "proporcao": lambda g: crop_to_aspect(g, aspect),
        "faixas": lambda g: crop_keep_geometry(g, aspect),
        "proporcao_inversa": lambda g: crop_width_to_aspect(g, narrow_aspect),
        "combinada": lambda g: jpeg_roundtrip(crop_to_aspect(downscale(g, factor), aspect),
                                              quality),
    }


def cache_tensor(gray: np.ndarray) -> torch.Tensor:
    """Mesmo caminho de uma imagem de avaliação: 256 px por área → transformação de avaliação
    (delegado a `prepare`, o caminho único da etapa 6.1; contraste `raw`, o vencedor da 5.2)."""
    from tcc_diag.vision.prepare import to_tensor

    return to_tensor(resize_square(gray), "raw")


@torch.inference_mode()
def margins_from_tensors(model: torch.nn.Module, x: torch.Tensor, device: torch.device,
                         amp: bool = True, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        with torch.autocast(device.type, dtype=torch.float16,
                            enabled=amp and device.type == "cuda"):
            lg = model(x[i:i + batch].to(device)).float().cpu().numpy()
        out.append(lg[:, 1] - lg[:, 0])
    return np.concatenate(out)


def run_counterfactual(table: pd.DataFrame, run_dirs: dict, variants: dict,
                       device: torch.device | str = "cuda") -> pd.DataFrame:
    """Margens de cada modelo em cada variante. `table`: relpath, y; `run_dirs`: nome → pasta."""
    device = torch.device(device)
    grays = [read_kermany(KERMANY_RAW_DIR / p) for p in table["relpath"]]
    tensors = {v: torch.stack([cache_tensor(f(g)) for g in grays]) for v, f in variants.items()}
    rows = []
    for v in variants:
        rows.append(pd.DataFrame({"relpath": table["relpath"].to_numpy(),
                                  "y": table["y"].to_numpy(), "variante": v}))
    out = pd.concat(rows, ignore_index=True)
    for name, d in run_dirs.items():
        model, _ = load_checkpoint(Path(d) / "best.pt", device)
        out[name] = np.concatenate([margins_from_tensors(model, tensors[v], device)
                                    for v in variants])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def predict_test(d: Path, cfg: TrainConfig, device: torch.device | str = "cuda") -> pd.DataFrame:
    """Margens do teste no melhor checkpoint de uma execução (grava `test_preds.csv`)."""
    device = torch.device(device)
    model, _ = load_checkpoint(d / "best.pt", device)
    ds = kermany_datasets(cfg)["test"]
    loader = D.make_loader(ds, batch_size=64, num_workers=cfg.num_workers)
    logits, y = predict(model, loader, device, cfg.amp)
    T = kermany_test_table()
    if not np.array_equal(T["y"].to_numpy(), y):
        raise RuntimeError("ordem do teste diferente da tabela de divisões")
    out = pd.DataFrame({"relpath": T["relpath"], "y": y, "margin": logits[:, 1] - logits[:, 0]})
    out.to_csv(d / "test_preds.csv", index=False)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out
