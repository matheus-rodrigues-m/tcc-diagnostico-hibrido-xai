"""Etapas 5.4b e 5.4c: remediação dos atalhos de enquadramento com *augmentation*.

**Problema (etapa 5.4, D5.24).** O cache estica cada radiografia para 256×256, então a proporção
original fica codificada na forma aparente do tórax (atalho geométrico, T29). No treino, as
pneumonias são mais largas (mediana 1,49 contra 1,22), e a rede usa isso: recortar as normais da
validação até a proporção das pneumonias derruba a especificidade de 0,99 para 0,55.

**Etapa 5.4b (`B`).** Estiramento anisotrópico com área preservada e preenchimento preto
(`data.stretch_aspect`), em dois braços, na ordem de simplicidade:
1. `aleatoria`: log s ~ U(−log 1,6, log 1,6), igual para todas as imagens;
2. `reamostra`: a forma aparente é sorteada com a mesma distribuição nas duas classes (classe com
   p = 1/2, depois a proporção a′ de uma imagem dessa classe; s = a / a′). Goodfellow et al.
   2016, §7.4: o *augmentation* ensina a invariância a transformações que não mudam a classe.
Resultado: nenhum braço aprovado (C1 = 0,870 e 0,881 < 0,90). O diagnóstico mostrou o atalho das
bordas lisas (T30), reforçado pelas faixas pretas do preenchimento.

**Etapa 5.4c (`C`).** Os mesmos dois braços, com duas mudanças (D5.34):
- estiramento **sem preenchimento** (`data.stretch_aspect_cover`: recorte em vez de faixas);
- **faixas lisas aleatórias** nas bordas (`data.flat_bands`; p = 0,5, largura até 20%, tom
  aleatório), independentes da classe.
Critérios: os mesmos C1–C5 e um C6 novo (as quatro variantes de faixas da 5.4b).

**Critérios de aceitação (pré-registrados antes dos treinos).** Valem para o conjunto das 3
sementes de cada braço (média das margens; limiar margem 0) e usam só a validação do Kermany e a
validação equilibrada do RSNA (`ft_val`).
- C1, C2 (e C6 na 5.4c) medem a invariância **intervencional**. Ressalva: o treino usa
  transformações da mesma família das intervenções; esses critérios verificam se a invariância
  foi **aprendida** (checagem de manipulação), e não se o modelo generaliza. A generalização é
  medida pelo RSNA (C5) e pela correlação natural (descritiva).
- C3 e C4: não inferioridade na validação.
- C5: a transferência para outro hospital (RSNA) não pode piorar.

**Escolha.** Entre os braços aprovados, a regra de 1 EP da etapa 5.2 sobre a AUC de validação,
com a ordem de simplicidade acima. Nenhum aprovado: fica o modelo da 5.3.

**Releitura do teste do Kermany (não independente).** Só o braço escolhido é lido, uma vez, com
temperatura e limiar ajustados na validação e congelados antes. A leitura **não é independente**:
a correção foi motivada pela primeira leitura do teste (5.4).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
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
SEEDS: tuple[int, ...] = E.SEEDS
CAP = 1.6
BASE_CF_FILE: Path = TABLES_DIR / "11_contrafactual_validacao.csv"
CF_VARIANTS: tuple[str, ...] = ("original", "jpeg75", "resolucao", "proporcao", "faixas",
                                "proporcao_inversa", "combinada")
BAND_VARIANTS: tuple[str, ...] = ("faixas_preto", "faixas_media", "faixas_borda",
                                  "laterais_preto")

_C1_C5 = {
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
}


@dataclass(frozen=True)
class Stage:
    """Configuração de uma etapa de remediação (pastas, arquivos, braços e critérios)."""

    etapa: str
    prefix: str  # prefixo dos arquivos de relatório ("11b", "11c")
    run_root: Path
    arms: tuple[str, ...]
    arm_label: dict
    arm_config: dict  # braço → campos de TrainConfig
    criteria: dict = field(hash=False)

    @property
    def criteria_file(self) -> Path:
        return METRICS_DIR / f"{self.prefix}_criterios.json"

    @property
    def accept_file(self) -> Path:
        return METRICS_DIR / f"{self.prefix}_aceitacao.json"

    @property
    def op_file(self) -> Path:
        return METRICS_DIR / f"{self.prefix}_pontos_operacao.json"

    @property
    def test_manifest(self) -> Path:
        return METRICS_DIR / f"{self.prefix}_teste_manifesto.json"

    @property
    def test_preds(self) -> Path:
        return TABLES_DIR / f"{self.prefix}_teste_predicoes.csv"

    @property
    def cf_file(self) -> Path:
        return TABLES_DIR / f"{self.prefix}_contrafactual_validacao.csv"

    @property
    def band_file(self) -> Path:
        return TABLES_DIR / f"{self.prefix}_faixas_diagnostico.csv"

    @property
    def gates(self) -> tuple[str, ...]:
        return tuple(self.criteria["criterios"])

    def label(self, arm: str) -> str:
        return {"base": "sem correção (5.3)", **self.arm_label}[arm]


B = Stage(
    etapa="5.4b", prefix="11b", run_root=RUNS_DIR / "54b_proporcao",
    arms=("aleatoria", "reamostra"),
    arm_label={"aleatoria": "estiramento aleatório", "reamostra": "proporção reamostrada"},
    arm_config={a: {"aspect_aug": a, "aspect_cap": CAP} for a in ("aleatoria", "reamostra")},
    criteria={
        "etapa": "5.4b",
        "modelo_avaliado": "conjunto das 3 sementes de cada braço (média das margens), limiar "
                           "margem 0",
        "bracos": ["aleatoria", "reamostra"],
        "cap": CAP,
        "criterios": _C1_C5,
        "descritivo": ["controle `faixas`, `jpeg75`, `resolucao` e `combinada`",
                       "Spearman margem × proporção original dentro de cada classe da "
                       "validação, com IC por bootstrap de pacientes",
                       "AUC no RSNA por incidência (AP, PA)"],
        "escolha": "entre os braços aprovados, regra de 1 EP da AUC de validação (bootstrap "
                   "estratificado, 2000) com a ordem aleatoria < reamostra",
        "nenhum_aprovado": "mantém-se o modelo da 5.3; o atalho fica como limitação",
        "teste": "só o braço escolhido é lido no teste oficial do Kermany, uma vez, com "
                 "temperatura e limiar congelados na validação; releitura NÃO independente",
    },
)

BAND_P, BAND_MAX = 0.5, 0.2
C = Stage(
    etapa="5.4c", prefix="11c", run_root=RUNS_DIR / "54c_proporcao_faixas",
    arms=("aleatoria", "reamostra"),
    arm_label={"aleatoria": "aleatório sem preenchimento + faixas",
               "reamostra": "reamostrada sem preenchimento + faixas"},
    arm_config={a: {"aspect_aug": a, "aspect_cap": CAP, "aspect_fill": "cobre",
                    "band_p": BAND_P, "band_max": BAND_MAX} for a in ("aleatoria", "reamostra")},
    criteria={
        "etapa": "5.4c",
        "modelo_avaliado": "conjunto das 3 sementes de cada braço (média das margens), limiar "
                           "margem 0",
        "bracos": ["aleatoria", "reamostra"],
        "augmentation": {"estiramento": "sem preenchimento (recorte central), s ∈ [1/1,6; 1,6]",
                         "faixas_lisas": {"p": BAND_P, "largura": [0.02, BAND_MAX],
                                          "tom": "U(0, 1)", "configuracoes": 6}},
        "criterios": {**_C1_C5,
                      "C6": {"descricao": "especificidade na validação com cada variante de "
                                          "faixas da 5.4b (preto, cinza, borda repetida, "
                                          "laterais)", "min": 0.90}},
        "ressalva": "C1, C2 e C6 usam transformações da família do treino: verificam se a "
                    "invariância foi aprendida; a generalização é medida pelo RSNA (C5) e pela "
                    "correlação natural (descritiva)",
        "descritivo": ["controles `jpeg75`, `resolucao` e `combinada`",
                       "Spearman margem × proporção original dentro de cada classe da "
                       "validação, com IC por bootstrap de pacientes",
                       "AUC no RSNA por incidência (AP, PA)",
                       "comparação com os braços da 5.4b"],
        "escolha": "entre os braços aprovados, regra de 1 EP da AUC de validação (bootstrap "
                   "estratificado, 2000) com a ordem aleatoria < reamostra",
        "nenhum_aprovado": "mantém-se o modelo da 5.3; T29 e T30 ficam como limitações; sem "
                           "nova tentativa",
        "teste": "só o braço escolhido é lido no teste oficial do Kermany, uma vez, com "
                 "temperatura e limiar congelados na validação; releitura NÃO independente",
    },
)
STAGES = {"5.4b": B, "5.4c": C}


def test_protocol(st: Stage, arm: str) -> dict:
    """Protocolo da releitura do teste para o braço escolhido (congelado com os pontos)."""
    return {
        "etapa": st.etapa,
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


def make_config(st: Stage, arm: str, seed: int, *, win: dict | None = None) -> TrainConfig:
    if arm not in st.arms:
        raise ValueError(f"braço desconhecido: {arm!r}")
    win = win or E.winner()
    return TrainConfig(arch=ARCH, contrast=win["contrast"], seed=seed,
                       finetune=bool(win["finetune"]), **st.arm_config[arm])


def grid(st: Stage) -> list[dict]:
    return [{"arm": a, "seed": s} for s in SEEDS for a in st.arms]


def run_dir(st: Stage, arm: str, seed: int) -> Path:
    return Path(st.run_root) / f"{arm}_s{seed}"


def run_all(st: Stage, *, force: bool = False,
            log: Callable[[str], None] | None = print) -> list[dict]:
    win = E.winner()
    out = []
    for i, g in enumerate(grid(st), 1):
        cfg = make_config(st, **g, win=win)
        d = run_dir(st, **g)
        tag = f"[{i}/{len(grid(st))}] {d.name}"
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


def _runs(st: Stage) -> dict:
    """nome → pasta, para a referência da 5.3 e os treinos da etapa."""
    runs = {f"base_s{s}": E.run_dir(ARCH, s) for s in SEEDS}
    runs.update({f"{g['arm']}_s{g['seed']}": run_dir(st, **g) for g in grid(st)})
    return runs


def arm_columns(arm: str) -> list[str]:
    return [f"{arm}_s{s}" for s in SEEDS]


def collect(st: Stage) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(uma linha por execução, históricos, margens de validação {nome: array, "y": rótulos})."""
    rows, hists, margins = [], [], {}
    for name, d in _runs(st).items():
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


def rsna_margins(st: Stage) -> dict:
    """Margens no RSNA ft_val equilibrado: {nome: array, "y": rótulos, "view": incidência}."""
    out = {}
    for name, d in _runs(st).items():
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


def counterfactual(st: Stage, *, force: bool = False, device: str = "cuda") -> pd.DataFrame:
    """Margens das 7 variantes na validação: referência (do CSV da 5.4) + treinos da etapa."""
    vt = val_table()
    base = pd.read_csv(BASE_CF_FILE)
    ren = {V.model_key(ARCH, s): f"base_s{s}" for s in SEEDS}
    base = base[["relpath", "y", "variante", *ren]].rename(columns=ren)
    if st.cf_file.exists() and not force:
        cf = pd.read_csv(st.cf_file)
    else:
        factor, aspect = V.counterfactual_params()
        variants = V.counterfactual_variants(factor, aspect)
        assert tuple(variants) == CF_VARIANTS
        dirs = {f"{g['arm']}_s{g['seed']}": run_dir(st, **g) for g in grid(st)}
        cf = V.run_counterfactual(vt[["relpath", "y"]], dirs, variants, device=device)
        st.cf_file.parent.mkdir(parents=True, exist_ok=True)
        cf.to_csv(st.cf_file, index=False, float_format="%.6f")
    if not (cf[["relpath", "variante"]].to_numpy() == base[["relpath", "variante"]].to_numpy()
            ).all():
        raise RuntimeError("ordem das variantes difere da 5.4")
    return pd.concat([base, cf.drop(columns=["relpath", "y", "variante"])], axis=1)


def variant_summary(df: pd.DataFrame, variants, arms) -> pd.DataFrame:
    rows = []
    for v in variants:
        part = df[df["variante"] == v]
        y = part["y"].to_numpy()
        for a in arms:
            m = part[arm_columns(a)].mean(axis=1).to_numpy()
            rows.append({"variante": v, "braco": a,
                         "margem_normais": float(np.median(m[y == 0])),
                         "especificidade": float(np.mean(m[y == 0] < 0)),
                         "margem_pneumonias": float(np.median(m[y == 1])),
                         "sensibilidade": float(np.mean(m[y == 1] >= 0))})
    return pd.DataFrame(rows)


def cf_summary(st: Stage, cf: pd.DataFrame) -> pd.DataFrame:
    """Por variante e braço (conjunto das 3 sementes): margem mediana e acerto por classe."""
    return variant_summary(cf, CF_VARIANTS, ("base", *st.arms))


def band_diagnostic(st: Stage, *, force: bool = False, device: str = "cuda") -> pd.DataFrame:
    """Margens (referência + treinos da etapa) com as variantes de `evaluation.band_variant` na
    validação: separa o efeito de perder conteúdo do efeito das regiões lisas. Na 5.4b, foi um
    diagnóstico pós-aceitação; na 5.4c, alimenta o critério C6."""
    if st.band_file.exists() and not force:
        return pd.read_csv(st.band_file)
    _, aspect = V.counterfactual_params()
    variants = {
        "faixas_preto": lambda g: V.band_variant(g, aspect, fill="black"),
        "faixas_media": lambda g: V.band_variant(g, aspect, fill="mean"),
        "faixas_borda": lambda g: V.band_variant(g, aspect, fill="edge"),
        "laterais_preto": lambda g: V.band_variant(g, aspect, fill="black", where="lateral"),
    }
    out = V.run_counterfactual(val_table()[["relpath", "y"]], _runs(st), variants, device=device)
    st.band_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(st.band_file, index=False, float_format="%.6f")
    return out


def band_summary(st: Stage, bd: pd.DataFrame) -> pd.DataFrame:
    return variant_summary(bd, BAND_VARIANTS, ("base", *st.arms))


def natural_correlation(st: Stage, margins: dict, n_boot: int = V.N_BOOT,
                        seed: int = 0) -> pd.DataFrame:
    """Spearman entre a margem (conjunto) e a proporção original, dentro de cada classe da
    validação, com IC 95% por bootstrap de pacientes."""
    vt = val_table()
    y, asp, groups = vt["y"].to_numpy(), vt["aspect"].to_numpy(), vt["group"].to_numpy()
    rows = []
    for c, lab in ((0, "normais"), (1, "pneumonias")):
        idx = np.flatnonzero(y == c)
        boots = V.group_bootstrap_indices(groups[idx], n_boot=n_boot, seed=seed)
        for a in ("base", *st.arms):
            m, x = ensemble(margins, a)[idx], asp[idx]
            rho = float(spearmanr(m, x).statistic)
            lo, hi = V.bootstrap_ci(lambda ix, m=m, x=x: spearmanr(m[ix], x[ix]).statistic,
                                    boots)
            rows.append({"classe": lab, "braco": a, "n": len(idx), "spearman": rho,
                         "ic_lo": lo, "ic_hi": hi})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ aceitação e escolha


def assess(st: Stage, margins: dict, cfs: pd.DataFrame, rsna: dict,
           bands: pd.DataFrame | None = None) -> pd.DataFrame:
    """Uma linha por braço (inclui a referência, para comparação) com cada critério.
    `bands` (saída de `band_summary`) é obrigatório se a etapa tem o critério C6."""
    c = st.criteria["criterios"]
    y = margins["y"]
    base_auc = float(roc_auc_score(y, ensemble(margins, "base")))
    base_rsna = float(roc_auc_score(rsna["y"], ensemble(rsna, "base")))
    s = cfs.set_index(["variante", "braco"])
    if "C6" in c and bands is None:
        raise ValueError("C6 requer o resumo das variantes de faixas")
    rows = []
    for a in ("base", *st.arms):
        m = ensemble(margins, a)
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
        if "C6" in c:
            b = bands[bands["braco"] == a].set_index("variante")["especificidade"]
            row["esp_faixas_min"] = float(b.loc[list(BAND_VARIANTS)].min())
            row["C6"] = row["esp_faixas_min"] >= c["C6"]["min"]
        row["aprovado"] = all(row[k] for k in st.gates)
        rows.append(row)
    return pd.DataFrame(rows)


def choose(st: Stage, margins: dict, table: pd.DataFrame, n_boot: int = 2000,
           seed: int = 0) -> tuple[str | None, pd.DataFrame | None]:
    """Braço escolhido (ou None) e a tabela da regra de 1 EP entre os aprovados."""
    ok = [a for a in st.arms if bool(table.set_index("braco").loc[a, "aprovado"])]
    if not ok:
        return None, None
    groups = {a: [margins[c] for c in arm_columns(a)] for a in ok}
    res = A.one_se_rule(groups, margins["y"], order=ok, n_boot=n_boot, seed=seed)
    return str(res.loc[res["chosen"], "key"].iloc[0]), res.rename(columns={"key": "braco"})


def write_acceptance(st: Stage, table: pd.DataFrame, chosen: str | None,
                     rule: pd.DataFrame | None) -> dict:
    criteria = json.loads(st.criteria_file.read_text(encoding="utf-8"))
    payload = {"criterios_criado_em": criteria["criado_em"],
               "avaliado_em": datetime.now().isoformat(timespec="seconds"),
               "tabela": json.loads(table.to_json(orient="records")),
               "regra_1ep": None if rule is None else json.loads(rule.to_json(orient="records")),
               "escolhido": chosen}
    path = st.accept_file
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


def read_test(st: Stage, arm: str, margins: dict, *, force: bool = False,
              log: Callable[[str], None] | None = print) -> dict:
    """Congela os pontos de operação do braço escolhido e só então lê o teste (uma vez)."""
    om, tag = op_margins(margins, arm)
    frozen = V.freeze_operating_points(om, (tag,), SEEDS, path=st.op_file,
                                       protocol=test_protocol(st, arm))
    if log:
        log(f"pontos de operação congelados em {frozen['criado_em']}")
    if st.test_manifest.exists() and not force:
        if log:
            log("manifesto da releitura já existe: predições mantidas")
        return json.loads(st.test_manifest.read_text(encoding="utf-8"))
    started = datetime.now().isoformat(timespec="seconds")
    T = V.kermany_test_table()
    table = T[["relpath", "patient_key", "group", "label", "subtype", "test_dedup_keep",
               "width", "height", "y"]].copy()
    win = E.winner()
    for s in SEEDS:
        out = V.predict_test(run_dir(st, arm, s), make_config(st, arm, s, win=win))
        table[V.model_key(tag, s)] = out["margin"].to_numpy()
        if log:
            log(f"teste: {arm}_s{s}")
    st.test_preds.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(st.test_preds, index=False, float_format="%.6f")
    manifest = {"pontos_operacao": st.op_file.name,
                "pontos_operacao_sha256": V.file_sha256(st.op_file),
                "pontos_operacao_criado_em": frozen["criado_em"],
                "criterios_sha256": V.file_sha256(st.criteria_file),
                "aceitacao_sha256": V.file_sha256(st.accept_file),
                "teste_iniciado_em": started,
                "teste_concluido_em": datetime.now().isoformat(timespec="seconds"),
                "n_imagens": len(table), "modelos": [V.model_key(tag, s) for s in SEEDS],
                "predicoes": st.test_preds.name,
                "predicoes_sha256": V.file_sha256(st.test_preds)}
    st.test_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                encoding="utf-8")
    return manifest
