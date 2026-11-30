"""Etapa 5.4b: remediação do atalho geométrico (T29) com *augmentation* de proporção.

**Problema (etapa 5.4, D5.24).** O cache estica cada radiografia para 256×256, então a proporção
original fica codificada na forma aparente do tórax. No treino, as pneumonias são mais largas
(mediana 1,49 contra 1,22), e a rede usa isso: recortar as normais da validação até a proporção
das pneumonias derruba a especificidade de 0,99 para 0,55. As normais do teste são mais largas
que as do treino e viram falsos-positivos.

**Correção.** Treinar com a forma aparente desacoplada do rótulo (`data.stretch_aspect`). Dois
braços, na ordem de simplicidade:
1. `aleatoria`: estiramento aleatório, log s ~ U(−log 1,6, log 1,6), igual para todas as
   imagens. É o *augmentation* genérico, que não usa a proporção original;
2. `reamostra`: cada imagem ganha a forma aparente de uma proporção a′ sorteada de uma classe
   escolhida com probabilidade 1/2. A proporção aparente passa a ter a mesma distribuição nas
   duas classes: o atalho deixa de existir no treino (Goodfellow et al. 2016, §7.4: o
   *augmentation* ensina a invariância a transformações que não mudam a classe).
Todo o resto é o protocolo da 5.3 (EfficientNet-B0, rede inteira, sem realce), com as mesmas
3 sementes.

**Critérios de aceitação (pré-registrados em `11b_criterios.json` antes dos treinos).** Valem
para o conjunto das 3 sementes de cada braço (média das margens; limiar margem 0) e usam só a
validação do Kermany e a validação equilibrada do RSNA (`ft_val`). Ver `CRITERIA`.
- C1 e C2 medem a invariância **intervencional**: as mesmas intervenções da 5.4, aplicadas à
  imagem original. Ressalva: o braço `reamostra` treina com uma transformação da mesma família
  (forma aparente); C1 e C2 são, em parte, esperados por construção. Por isso o controle
  `faixas` e a correlação natural (margem × proporção original dentro de cada classe) são
  relatados ao lado, e a implementação difere (estiramento com área preservada no cache × recorte
  da imagem original).
- C3 e C4: o desempenho na validação não pode piorar (não inferioridade).
- C5: a transferência para outro hospital (RSNA) não pode piorar. O RSNA não testa a proporção
  (todas as imagens são 1024×1024), mas detecta uma perda de generalidade.

**Escolha.** Entre os braços aprovados, a regra de 1 EP da etapa 5.2 sobre a AUC de validação,
com a ordem de simplicidade acima. Nenhum aprovado: fica o modelo da 5.3, e o atalho é relatado
como limitação.

**Releitura do teste do Kermany (não independente).** Só o braço escolhido é lido, uma vez, com
temperatura e limiar ajustados na validação e congelados antes (`11b_pontos_operacao.json`). A
leitura **não é independente**: a correção foi motivada pela primeira leitura do teste (5.4). O
número é relatado ao lado do original, nunca no lugar dele.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from tcc_diag.paths import METRICS_DIR, TABLES_DIR
from tcc_diag.vision import ablation as A
from tcc_diag.vision import data as D
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import experiment as E
from tcc_diag.vision.train import RUNS_DIR, TrainConfig, run_kermany

ARCH = V.REF_ARCH
ARMS: tuple[str, ...] = ("aleatoria", "reamostra")  # do mais simples para o mais complexo
ARM_LABEL = {"base": "sem correção (5.3)", "aleatoria": "estiramento aleatório",
             "reamostra": "proporção reamostrada"}
SEEDS: tuple[int, ...] = E.SEEDS
CAP = 1.6
REM_DIR: Path = RUNS_DIR / "54b_proporcao"
CRITERIA_FILE: Path = METRICS_DIR / "11b_criterios.json"
ACCEPT_FILE: Path = METRICS_DIR / "11b_aceitacao.json"
OP_FILE: Path = METRICS_DIR / "11b_pontos_operacao.json"
TEST_MANIFEST: Path = METRICS_DIR / "11b_teste_manifesto.json"
TEST_PREDS: Path = TABLES_DIR / "11b_teste_predicoes.csv"
CF_FILE: Path = TABLES_DIR / "11b_contrafactual_validacao.csv"
BASE_CF_FILE: Path = TABLES_DIR / "11_contrafactual_validacao.csv"
CF_VARIANTS: tuple[str, ...] = ("original", "jpeg75", "resolucao", "proporcao", "faixas",
                                "proporcao_inversa", "combinada")

CRITERIA = {
    "etapa": "5.4b",
    "modelo_avaliado": "conjunto das 3 sementes de cada braço (média das margens), limiar "
                       "margem 0",
    "bracos": list(ARMS),
    "cap": CAP,
    "criterios": {
        "C1": {"descricao": "especificidade na validação com as normais recortadas até a "
                            "proporção das pneumonias (variante `proporcao`)", "min": 0.90},
        "C2": {"descricao": "sensibilidade na validação com as pneumonias recortadas até a "
                            "proporção 1,0 (variante `proporcao_inversa`)", "min": 0.95},
        "C3": {"descricao": "queda máxima da AUC de validação em relação ao conjunto da 5.3",
               "max_queda": 0.005},
        "C4": {"descricao": "sensibilidade e especificidade de validação (imagens originais)",
               "min": 0.95},
        "C5": {"descricao": "queda máxima da AUC no RSNA ft_val equilibrado em relação ao "
                            "conjunto da 5.3", "max_queda": 0.02},
    },
    "descritivo": ["controle `faixas`, `jpeg75`, `resolucao` e `combinada`",
                   "Spearman margem × proporção original dentro de cada classe da validação, "
                   "com IC por bootstrap de pacientes",
                   "AUC no RSNA por incidência (AP, PA)"],
    "escolha": "entre os braços aprovados, regra de 1 EP da AUC de validação (bootstrap "
               "estratificado, 2000) com a ordem aleatoria < reamostra",
    "nenhum_aprovado": "mantém-se o modelo da 5.3; o atalho fica como limitação",
    "teste": "só o braço escolhido é lido no teste oficial do Kermany, uma vez, com temperatura "
             "e limiar congelados na validação; releitura NÃO independente",
}


def test_protocol(arm: str) -> dict:
    """Protocolo da releitura do teste para o braço escolhido (congelado com os pontos)."""
    return {
        "etapa": "5.4b",
        "modelo_principal": f"ens_{ARCH}_{arm}",
        "limiar_principal": "margem 0 (p calibrada = 0,5)",
        "limiar_secundario": "Youden J na validação",
        "comparacao": "× ens_efficientnet_b0 da 5.4 nas mesmas 624 imagens: diferenças de AUC, "
                      "sensibilidade e especificidade com bootstrap por paciente (2000); "
                      "McNemar exato; DeLong",
        "diagnostico": "especificidade por tercil de proporção das normais do teste (cortes "
                       "da 5.4)",
        "rotulo": "releitura não independente: a correção foi motivada pela primeira leitura",
        "metas_plano": V.PROTOCOL["metas_plano"],
    }


# ------------------------------------------------------------------ grade de treinos


def make_config(arm: str, seed: int, *, win: dict | None = None) -> TrainConfig:
    if arm not in ARMS:
        raise ValueError(f"braço desconhecido: {arm!r}")
    win = win or E.winner()
    return TrainConfig(arch=ARCH, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]), aspect_aug=arm, aspect_cap=CAP)


def grid() -> list[dict]:
    return [{"arm": a, "seed": s} for s in SEEDS for a in ARMS]


def run_dir(arm: str, seed: int, root: Path = REM_DIR) -> Path:
    return Path(root) / f"{arm}_s{seed}"


def run_all(*, root: Path = REM_DIR, force: bool = False,
            log: Callable[[str], None] | None = print) -> list[dict]:
    win = E.winner()
    out = []
    for i, g in enumerate(grid(), 1):
        cfg = make_config(**g, win=win)
        d = run_dir(**g, root=root)
        tag = f"[{i}/{len(grid())}] {d.name}"
        if not force and A.is_done(d, cfg):
            if log:
                log(f"{tag}: já executada")
            out.append(g)
            continue
        if log:
            log(f"{tag}: treinando")
        model, summary = run_kermany(cfg, d, log=log)
        del model
        torch.cuda.empty_cache()
        post = A.post_evaluate(d, cfg)
        if log:
            log(f"{tag}: melhor época {summary['best']['epoch']}, AUC val "
                f"{summary['best']['val_auc']:.4f}, RSNA {post['rsna_auc']:.3f}, "
                f"{summary['total_s'] / 60:.1f} min")
        out.append(g)
    return out


# ------------------------------------------------------------------ coleta


def _runs() -> dict:
    """nome → pasta, para a referência da 5.3 e os 6 treinos da 5.4b."""
    runs = {f"base_s{s}": E.run_dir(ARCH, s) for s in SEEDS}
    runs.update({f"{g['arm']}_s{g['seed']}": run_dir(**g) for g in grid()})
    return runs


def arm_columns(arm: str) -> list[str]:
    return [f"{arm}_s{s}" for s in SEEDS]


def collect() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(uma linha por execução, históricos, margens de validação {nome: array, "y": rótulos})."""
    rows, hists, margins = [], [], {}
    for name, d in _runs().items():
        arm, seed = name.rsplit("_s", 1)
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        post = json.loads((d / "post.json").read_text(encoding="utf-8"))
        vp = pd.read_csv(d / "val_preds.csv")
        y = vp["y"].to_numpy()
        if "y" in margins and not np.array_equal(margins["y"], y):
            raise RuntimeError("as execuções não usam a mesma validação")
        margins["y"] = y
        margins[name] = vp["margin"].to_numpy()
        h = pd.read_csv(d / "history.csv").assign(arm=arm, seed=int(seed))
        b = run["best"]
        hb = h[h["epoch"] == b["epoch"]].iloc[0]
        rows.append({"arm": arm, "seed": int(seed), "epochs_run": run["epochs_run"],
                     "best_epoch": b["epoch"], "val_auc": float(roc_auc_score(y, vp["margin"])),
                     "val_loss": b["val_loss"], "val_sensitivity": b["val_sensitivity"],
                     "val_specificity": b["val_specificity"],
                     "trainsub_auc": hb["trainsub_auc"], "trainsub_loss": hb["trainsub_loss"],
                     "train_img_s": float(h["train_img_s"].median()),
                     "total_min": run["total_s"] / 60, **post})
        hists.append(h)
    return pd.DataFrame(rows), pd.concat(hists, ignore_index=True), margins


def ensemble(values: dict, arm: str) -> np.ndarray:
    return np.mean([values[c] for c in arm_columns(arm)], axis=0)


def rsna_margins() -> dict:
    """Margens no RSNA ft_val equilibrado: {nome: array, "y": rótulos, "view": incidência}."""
    out = {}
    for name, d in _runs().items():
        r = pd.read_csv(d / "rsna_ftval_preds.csv")
        if "y" in out and not np.array_equal(out["y"], r["y"].to_numpy()):
            raise RuntimeError("RSNA em ordem diferente entre execuções")
        out["y"], out["view"], out[name] = r["y"].to_numpy(), r["view"].to_numpy(), \
            r["margin"].to_numpy()
    return out


def val_table() -> pd.DataFrame:
    K = D.kermany_table(with_size=True)
    return K[K["split"] == "val"].reset_index(drop=True)


# ------------------------------------------------------------------ intervenções na validação


def counterfactual(*, force: bool = False, device: str = "cuda") -> pd.DataFrame:
    """Margens das 7 variantes na validação: referência (do CSV da 5.4) + 6 treinos novos."""
    vt = val_table()
    base = pd.read_csv(BASE_CF_FILE)
    ren = {V.model_key(ARCH, s): f"base_s{s}" for s in SEEDS}
    base = base[["relpath", "y", "variante", *ren]].rename(columns=ren)
    if CF_FILE.exists() and not force:
        cf = pd.read_csv(CF_FILE)
    else:
        factor, aspect = V.counterfactual_params()
        variants = V.counterfactual_variants(factor, aspect)
        assert tuple(variants) == CF_VARIANTS
        dirs = {f"{g['arm']}_s{g['seed']}": run_dir(**g) for g in grid()}
        cf = V.run_counterfactual(vt[["relpath", "y"]], dirs, variants, device=device)
        CF_FILE.parent.mkdir(parents=True, exist_ok=True)
        cf.to_csv(CF_FILE, index=False, float_format="%.6f")
    if not (cf[["relpath", "variante"]].to_numpy() == base[["relpath", "variante"]].to_numpy()
            ).all():
        raise RuntimeError("ordem das variantes difere da 5.4")
    return pd.concat([base, cf.drop(columns=["relpath", "y", "variante"])], axis=1)


def cf_summary(cf: pd.DataFrame, arms=("base", *ARMS)) -> pd.DataFrame:
    """Por variante e braço (conjunto das 3 sementes): margem mediana e acerto por classe."""
    rows = []
    for v in CF_VARIANTS:
        part = cf[cf["variante"] == v]
        y = part["y"].to_numpy()
        for a in arms:
            m = part[arm_columns(a)].mean(axis=1).to_numpy()
            rows.append({"variante": v, "braco": a,
                         "margem_normais": float(np.median(m[y == 0])),
                         "especificidade": float(np.mean(m[y == 0] < 0)),
                         "margem_pneumonias": float(np.median(m[y == 1])),
                         "sensibilidade": float(np.mean(m[y == 1] >= 0))})
    return pd.DataFrame(rows)


def natural_correlation(margins: dict, arms=("base", *ARMS), n_boot: int = V.N_BOOT,
                        seed: int = 0) -> pd.DataFrame:
    """Spearman entre a margem (conjunto) e a proporção original, dentro de cada classe da
    validação, com IC 95% por bootstrap de pacientes."""
    vt = val_table()
    y, asp, groups = vt["y"].to_numpy(), vt["aspect"].to_numpy(), vt["group"].to_numpy()
    rows = []
    for c, lab in ((0, "normais"), (1, "pneumonias")):
        idx = np.flatnonzero(y == c)
        boots = V.group_bootstrap_indices(groups[idx], n_boot=n_boot, seed=seed)
        for a in arms:
            m, x = ensemble(margins, a)[idx], asp[idx]
            rho = float(spearmanr(m, x).statistic)
            lo, hi = V.bootstrap_ci(lambda ix, m=m, x=x: spearmanr(m[ix], x[ix]).statistic,
                                    boots)
            rows.append({"classe": lab, "braco": a, "n": len(idx), "spearman": rho,
                         "ic_lo": lo, "ic_hi": hi})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ aceitação e escolha


def assess(margins: dict, cfs: pd.DataFrame, rsna: dict, criteria: dict = CRITERIA) -> pd.DataFrame:
    """Uma linha por braço (inclui a referência, para comparação) com cada critério."""
    c = criteria["criterios"]
    y = margins["y"]
    base_auc = float(roc_auc_score(y, ensemble(margins, "base")))
    base_rsna = float(roc_auc_score(rsna["y"], ensemble(rsna, "base")))
    rows = []
    for a in ("base", *ARMS):
        m = ensemble(margins, a)
        s = cfs.set_index(["variante", "braco"])
        auc = float(roc_auc_score(y, m))
        sens, spec = float(np.mean(m[y == 1] >= 0)), float(np.mean(m[y == 0] < 0))
        r_auc = float(roc_auc_score(rsna["y"], ensemble(rsna, a)))
        row = {"braco": a, "esp_proporcao": s.loc[("proporcao", a), "especificidade"],
               "sens_proporcao_inversa": s.loc[("proporcao_inversa", a), "sensibilidade"],
               "auc_val": auc, "sens_val": sens, "esp_val": spec, "auc_rsna": r_auc}
        row["C1"] = row["esp_proporcao"] >= c["C1"]["min"]
        row["C2"] = row["sens_proporcao_inversa"] >= c["C2"]["min"]
        row["C3"] = auc >= base_auc - c["C3"]["max_queda"]
        row["C4"] = min(sens, spec) >= c["C4"]["min"]
        row["C5"] = r_auc >= base_rsna - c["C5"]["max_queda"]
        row["aprovado"] = all(row[k] for k in ("C1", "C2", "C3", "C4", "C5"))
        rows.append(row)
    return pd.DataFrame(rows)


def choose(margins: dict, table: pd.DataFrame, n_boot: int = 2000,
           seed: int = 0) -> tuple[str | None, pd.DataFrame | None]:
    """Braço escolhido (ou None) e a tabela da regra de 1 EP entre os aprovados."""
    ok = [a for a in ARMS if bool(table.set_index("braco").loc[a, "aprovado"])]
    if not ok:
        return None, None
    groups = {a: [margins[c] for c in arm_columns(a)] for a in ok}
    res = A.one_se_rule(groups, margins["y"], order=ok, n_boot=n_boot, seed=seed)
    return str(res.loc[res["chosen"], "key"].iloc[0]), res.rename(columns={"key": "braco"})


def write_acceptance(table: pd.DataFrame, chosen: str | None, rule: pd.DataFrame | None,
                     path: Path = ACCEPT_FILE) -> dict:
    criteria = json.loads(CRITERIA_FILE.read_text(encoding="utf-8"))
    payload = {"criterios_criado_em": criteria["criado_em"],
               "avaliado_em": datetime.now().isoformat(timespec="seconds"),
               "tabela": json.loads(table.to_json(orient="records")),
               "regra_1ep": None if rule is None else json.loads(rule.to_json(orient="records")),
               "escolhido": chosen}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["escolhido"] != chosen:
            raise RuntimeError("a escolha registrada difere da recalculada")
        return old
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# ------------------------------------------------------------------ releitura do teste


def op_margins(margins: dict, arm: str) -> tuple[dict, str]:
    """Margens no formato de `evaluation.freeze_operating_points` (chave (arquitetura, semente))."""
    tag = f"{ARCH}_{arm}"
    out = {(tag, s): margins[f"{arm}_s{s}"] for s in SEEDS}
    out["y"] = margins["y"]
    return out, tag


def read_test(arm: str, margins: dict, *, force: bool = False,
              log: Callable[[str], None] | None = print) -> dict:
    """Congela os pontos de operação do braço escolhido e só então lê o teste (uma vez)."""
    om, tag = op_margins(margins, arm)
    frozen = V.freeze_operating_points(om, (tag,), SEEDS, path=OP_FILE,
                                       protocol=test_protocol(arm))
    if log:
        log(f"pontos de operação congelados em {frozen['criado_em']}")
    if TEST_MANIFEST.exists() and not force:
        if log:
            log("manifesto da releitura já existe: predições mantidas")
        return json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))
    started = datetime.now().isoformat(timespec="seconds")
    T = V.kermany_test_table()
    table = T[["relpath", "patient_key", "group", "label", "subtype", "test_dedup_keep",
               "width", "height", "y"]].copy()
    win = E.winner()
    for s in SEEDS:
        out = V.predict_test(run_dir(arm, s), make_config(arm, s, win=win))
        table[V.model_key(tag, s)] = out["margin"].to_numpy()
        if log:
            log(f"teste: {arm}_s{s}")
    TEST_PREDS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TEST_PREDS, index=False, float_format="%.6f")
    manifest = {"pontos_operacao": OP_FILE.name,
                "pontos_operacao_sha256": V.file_sha256(OP_FILE),
                "pontos_operacao_criado_em": frozen["criado_em"],
                "criterios_sha256": V.file_sha256(CRITERIA_FILE),
                "aceitacao_sha256": V.file_sha256(ACCEPT_FILE),
                "teste_iniciado_em": started,
                "teste_concluido_em": datetime.now().isoformat(timespec="seconds"),
                "n_imagens": len(table), "modelos": [V.model_key(tag, s) for s in SEEDS],
                "predicoes": TEST_PREDS.name, "predicoes_sha256": V.file_sha256(TEST_PREDS)}
    TEST_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    return manifest


# ------------------------------------------------------------------ diagnóstico das faixas

BAND_FILE: Path = TABLES_DIR / "11b_faixas_diagnostico.csv"
BAND_VARIANTS: tuple[str, ...] = ("faixas_preto", "faixas_media", "faixas_borda",
                                  "laterais_preto")


def band_diagnostic(*, force: bool = False, device: str = "cuda") -> pd.DataFrame:
    """Margens dos 9 modelos (referência + 6 novos) com as variantes de `band_variant` na
    validação: separa o efeito de perder conteúdo do efeito das faixas pretas. Feito depois
    da aceitação, como diagnóstico (não muda a decisão)."""
    if BAND_FILE.exists() and not force:
        return pd.read_csv(BAND_FILE)
    _, aspect = V.counterfactual_params()
    variants = {
        "faixas_preto": lambda g: V.band_variant(g, aspect, fill="black"),
        "faixas_media": lambda g: V.band_variant(g, aspect, fill="mean"),
        "faixas_borda": lambda g: V.band_variant(g, aspect, fill="edge"),
        "laterais_preto": lambda g: V.band_variant(g, aspect, fill="black", where="lateral"),
    }
    out = V.run_counterfactual(val_table()[["relpath", "y"]], _runs(), variants, device=device)
    BAND_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(BAND_FILE, index=False, float_format="%.6f")
    return out


def band_summary(bd: pd.DataFrame, arms=("base", *ARMS)) -> pd.DataFrame:
    rows = []
    for v in BAND_VARIANTS:
        part = bd[bd["variante"] == v]
        y = part["y"].to_numpy()
        for a in arms:
            m = part[arm_columns(a)].mean(axis=1).to_numpy()
            rows.append({"variante": v, "braco": a, "especificidade": float(np.mean(m[y == 0] < 0)),
                         "margem_normais": float(np.median(m[y == 0])),
                         "sensibilidade": float(np.mean(m[y == 1] >= 0))})
    return pd.DataFrame(rows)
