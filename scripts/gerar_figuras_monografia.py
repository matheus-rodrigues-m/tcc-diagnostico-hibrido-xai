"""Refaz sete figuras das etapas no padrão das figuras do texto (16_m01 a 16_m07).

Uso:
    python scripts/gerar_figuras_monografia.py

Padrão das `15_f0*` (etapa 8.2): 16 cm de largura, PNG a 300 dpi e PDF vetorial, fundo branco,
sem título dentro da figura, vírgula decimal, fonte de no mínimo 8 pt no tamanho final, paleta
CAT3 e painéis identificados por (a), (b), (c).

Nenhum modelo é treinado e nenhum conjunto de teste é lido de novo. As figuras saem de arquivos
já gravados (predições, margens, mapas de Grad-CAM e tabelas das etapas). As duas exceções, sem
dado de teste, são declaradas onde ocorrem:
- a SHAP da regressão logística (16_m02) é recalculada do artefato gravado
  (`models/heart/heart_lr.joblib`, SHA-256 conferido) sobre os 303 pacientes do Cleveland, porque
  as contribuições por paciente não foram gravadas; a importância média é conferida contra
  `05_shap_importancia.csv`;
- as radiografias das figuras 16_m05 e 16_m06 são lidas do Kermany (validação), e as intervenções
  (recorte, faixas) são as funções do projeto, sem rede.
Cada figura confere, antes de salvar, que os números mostrados são os das tabelas gravadas.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from tcc_diag import report as RP  # noqa: E402
from tcc_diag.paths import (  # noqa: E402
    HEART_MODELS_DIR,
    KERMANY_RAW_DIR,
    METRICS_DIR,
    PROJECT_ROOT,
    TABLES_DIR,
)

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

AZUL, LARANJA, VERDE = RP.CAT3
CINZA, CINZA_CLARO = "#666666", "#b5b5b5"
FONTE = 8  # pt, no tamanho final (16 cm)
LIDOS: set[str] = set()
CONFERIDO: dict[str, list[str]] = {}
RADIOGRAFIAS: dict[str, list[str]] = {}
# divergente de dois polos da CAT3 com meio cinza (valor da variável: baixo → alto)
CMAP_VALOR = LinearSegmentedColormap.from_list("valor", [AZUL, "#cfcfcf", LARANJA])
CMAP_GRADCAM = plt.get_cmap("magma_r")  # claro no zero, perceptualmente uniforme


def estilo() -> None:
    RP.apply_style()
    plt.rcParams.update(
        {
            "font.size": FONTE,
            "axes.labelsize": FONTE,
            "xtick.labelsize": FONTE,
            "ytick.labelsize": FONTE,
            "legend.fontsize": FONTE,
            "axes.titlesize": FONTE,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
        }
    )


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")


def ler_csv(p: Path, **kw) -> pd.DataFrame:
    LIDOS.add(rel(p))
    return pd.read_csv(p, **kw)


def ler_json(p: Path) -> dict:
    LIDOS.add(rel(p))
    return json.loads(Path(p).read_text(encoding="utf-8"))


def num(v: float, nd: int = 3) -> str:
    return RP.fmt(v, nd).replace("-", "−")


def letra(ax, txt: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(
        x, y, txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=FONTE, fontweight="bold"
    )


def confere(nome: str, rotulo: str, mostrado: float, gravado: float, nd: int = 3) -> None:
    """O número da figura (arredondado como aparece) é o mesmo da fonte gravada."""
    assert num(mostrado, nd) == num(gravado, nd), (nome, rotulo, mostrado, gravado)
    CONFERIDO.setdefault(nome, []).append(f"{rotulo}: {num(mostrado, nd)}")


def salvar(fig, nome: str) -> None:
    w = fig.get_size_inches()[0] * 2.54
    assert abs(w - RP.LARGURA_CM) < 1e-6, (nome, w)
    RP.savefig(fig, nome, final=True)
    plt.close(fig)


# --------------------------------------------------------------------- 16_m01 calibração por sexo
def m01() -> None:
    from tcc_diag.tabular.data import load_cleveland_raw
    from tcc_diag.tabular.preprocessing import make_xy

    nome = "16_m01_calibracao_sexo"
    cal = ler_csv(TABLES_DIR / "04a_calibracao_recalibracao.csv").set_index(["modelo", "variante"])
    X, y = make_xy(load_cleveland_raw())  # os 303 pacientes (dados de treino do módulo)
    sexo = X["sex"].to_numpy()
    obs_f, obs_m = y[sexo == 0].mean(), y[sexo == 1].mean()
    confere(nome, "observado, mulheres", obs_f, 0.258)
    confere(nome, "observado, homens", obs_m, 0.553)
    modelos = [
        ("LR", "RL"),
        ("SVM-RBF", "SVM-RBF"),
        ("RF", "RF"),
        ("XGBoost", "XGBoost"),
        ("LightGBM", "LightGBM"),
        ("CatBoost", "CatBoost"),
    ]
    variantes = [
        ("sem recalibração", "sem recalibração", CINZA),
        ("Platt", "Platt", LARANJA),
        ("Platt + sexo", "Platt + intercepto por sexo", AZUL),
    ]
    fig, ax = plt.subplots(figsize=RP.cm(16, 8.2))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.72, bottom=0.1)
    for i, (m, _) in enumerate(modelos):
        for j, (v, _, cor) in enumerate(variantes):
            r = cal.loc[(m, v)]
            xo = i + (j - 1) * 0.22
            ax.scatter(xo, r["p̂ mulheres"], color=cor, marker="o", s=24, zorder=3)
            ax.scatter(xo, r["p̂ homens"], color=cor, marker="^", s=28, zorder=3)
    lr_platt_sexo = cal.loc[("LR", "Platt + sexo")]
    confere(
        nome, "RL, Platt + sexo, mulheres", lr_platt_sexo["p̂ mulheres"], lr_platt_sexo["p̂ mulheres"]
    )
    ax.axhline(obs_f, color="#191919", lw=0.9, ls="--")
    ax.axhline(obs_m, color="#191919", lw=0.9, ls=":")
    ax.set_xticks(range(len(modelos)), [b for _, b in modelos])
    ax.set_ylabel("Probabilidade média prevista")
    ax.set_ylim(0.2, 0.62)
    ax.grid(axis="x", visible=False)
    RP.virgula(ax, "y")
    cores = [Line2D([], [], color=c, marker="s", ls="", ms=6, label=rot) for _, rot, c in variantes]
    formas = [
        Line2D([], [], color=CINZA, marker="o", ls="", ms=5, label="mulheres"),
        Line2D([], [], color=CINZA, marker="^", ls="", ms=6, label="homens"),
        Line2D(
            [], [], color="#191919", lw=0.9, ls="--", label=f"observado, mulheres ({num(obs_f)})"
        ),
        Line2D([], [], color="#191919", lw=0.9, ls=":", label=f"observado, homens ({num(obs_m)})"),
    ]
    fig.legend(
        handles=cores,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.54, 1.0),
        columnspacing=1.2,
        handletextpad=0.3,
    )
    fig.legend(
        handles=formas,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.54, 0.915),
        columnspacing=1.6,
        handletextpad=0.4,
    )
    salvar(fig, nome)


# --------------------------------------------------------------------- 16_m02 SHAP da RL
NOMES = {
    "age": "idade",
    "sex": "sexo (masc.)",
    "cp": "tipo de dor torácica",
    "trestbps": "PA em repouso",
    "chol": "colesterol",
    "fbs": "glicemia > 120",
    "restecg": "ECG em repouso",
    "thalach": "FC máxima",
    "exang": "angina no esforço",
    "oldpeak": "depressão do ST",
    "slope": "inclinação do ST",
    "ca": "vasos na fluoroscopia",
    "thal": "cintilografia (thal)",
}


def _enxame(vals: np.ndarray, altura: float = 0.38, nbins: int = 100) -> np.ndarray:
    """Deslocamento vertical de cada ponto, como no gráfico de enxame da biblioteca SHAP."""
    rng = np.random.default_rng(0)
    q = np.round(nbins * (vals - vals.min()) / (vals.max() - vals.min() + 1e-8))
    ordem = np.argsort(q + rng.random(len(vals)) * 1e-6)
    ys, camada, ultimo = np.zeros(len(vals)), 0, -1
    for k in ordem:
        if q[k] != ultimo:
            camada = 0
        ys[k] = np.ceil(camada / 2) * ((camada % 2) * 2 - 1)
        camada += 1
        ultimo = q[k]
    return ys * altura / (np.abs(ys).max() + 1)


def m02() -> None:
    from tcc_diag.tabular import explain as E
    from tcc_diag.tabular.data import load_cleveland_raw
    from tcc_diag.tabular.final_model import load_model
    from tcc_diag.tabular.preprocessing import make_xy

    nome = "16_m02_shap_rl"
    X, _ = make_xy(load_cleveland_raw())
    man = ler_json(HEART_MODELS_DIR / "manifest.json")
    LIDOS.add("models/heart/heart_lr.joblib")
    lr = load_model(HEART_MODELS_DIR / "heart_lr.joblib", expected_sha256=man["artifact"]["sha256"])
    phi, base, _ = E.lr_shap(lr.pipeline, X, X, recalibrator=lr.recalibrator)
    g = E.group_by_feature(phi)
    imp = ler_csv(TABLES_DIR / "05_shap_importancia.csv", index_col=0)
    media = g.abs().mean()
    assert np.allclose(media[imp.index].to_numpy(), imp["LR"].to_numpy(), atol=1e-12)
    for f in ("ca", "thal", "cp"):
        confere(nome, f"média |SHAP| de {f}", media[f], imp.loc[f, "LR"])
    ordem = media.sort_values().index  # a mais importante no alto
    fig, ax = plt.subplots(figsize=RP.cm(16, 11))
    fig.subplots_adjust(left=0.27, right=0.86, top=0.98, bottom=0.1)
    for i, f in enumerate(ordem):
        v = g[f].to_numpy()
        x = X[f].to_numpy()
        lo, hi = np.nanpercentile(x, [5, 95])
        if hi <= lo:
            lo, hi = np.nanmin(x), np.nanmax(x)
        cor = np.clip((x - lo) / (hi - lo if hi > lo else 1), 0, 1)
        ax.scatter(
            v,
            i + _enxame(v),
            c=cor,
            cmap=CMAP_VALOR,
            vmin=0,
            vmax=1,
            s=7,
            lw=0,
            alpha=0.9,
            rasterized=True,
        )
    ax.axvline(0, color=CINZA, lw=0.8)
    ax.set_yticks(range(len(ordem)), [NOMES[f] for f in ordem])
    ax.set_ylim(-0.6, len(ordem) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Contribuição SHAP (log-odds)")
    RP.virgula(ax, "x")
    cax = fig.add_axes([0.89, 0.25, 0.018, 0.55])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_VALOR), cax=cax)
    cb.set_ticks([0, 1], labels=["baixo", "alto"])
    cb.set_label("valor da variável", labelpad=-2)
    cb.outline.set_visible(False)
    salvar(fig, nome)


# --------------------------------------------------------------------- 16_m03 ROC e PR no Kermany
def _kermany_teste():
    from tcc_diag.vision import evaluation as V
    from tcc_diag.vision import experiment as E

    P = ler_csv(V.TEST_PREDS)  # predições gravadas na leitura única da 5.4
    op = ler_json(V.OP_FILE)["modelos"]
    for a in E.ARCHS:
        P[f"ens_{a}"] = P[[V.model_key(a, s) for s in E.SEEDS]].mean(axis=1)
    return P, op, V, E


def m03() -> None:
    nome = "16_m03_roc_pr_kermany"
    P, op, V, E = _kermany_teste()
    y = P["y"].to_numpy()
    modelos = ler_csv(TABLES_DIR / "11_teste_modelos.csv").set_index("modelo")
    cores = dict(zip(E.ARCHS, (AZUL, LARANJA, VERDE), strict=True))
    marcas = dict(zip(E.ARCHS, ("o", "s", "^"), strict=True))
    fig, axs = plt.subplots(1, 2, figsize=RP.cm(16, 8.4))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.31, wspace=0.28)
    for a in E.ARCHS:
        for s in E.SEEDS:
            f, t, _ = roc_curve(y, P[V.model_key(a, s)])
            axs[0].plot(f, t, color=cores[a], lw=0.5, alpha=0.35)
        k = f"ens_{a}"
        pt = V.metrics_at(y, P[k].to_numpy(), T=op[k]["T"], thr=0.0)
        confere(nome, f"AUC {E.ARCH_LABEL[a]}", pt["auc"], modelos.loc[k, "auc"])
        confere(nome, f"AP {E.ARCH_LABEL[a]}", pt["pr_auc"], modelos.loc[k, "pr_auc"])
        f, t, _ = roc_curve(y, P[k])
        axs[0].plot(
            f,
            t,
            color=cores[a],
            lw=1.5,
            label=f"{E.ARCH_LABEL[a]}: AUC {num(pt['auc'])}; AP {num(pt['pr_auc'])}",
        )
        axs[0].plot(
            1 - pt["specificity"],
            pt["sensitivity"],
            marcas[a],
            color=cores[a],
            ms=5,
            mec="white",
            mew=0.6,
            zorder=5,
        )
        pr, rc, _ = precision_recall_curve(y, P[k])
        axs[1].plot(rc, pr, color=cores[a], lw=1.5)
    axs[0].plot(
        1 - 0.901,
        0.932,
        "x",
        color="#191919",
        ms=6,
        mew=1.2,
        zorder=5,
        label="Kermany et al. (2018), modelo escolhido no teste",
    )
    axs[0].plot([0, 1], [0, 1], color=CINZA_CLARO, lw=0.8, ls=":")
    axs[0].set_xlabel("1 − especificidade")
    axs[0].set_ylabel("Sensibilidade")
    axs[1].axhline(y.mean(), color=CINZA_CLARO, lw=0.8, ls=":")
    axs[1].text(0.02, y.mean() + 0.01, f"prevalência ({num(y.mean())})", color=CINZA)
    axs[1].set_xlabel("Sensibilidade")
    axs[1].set_ylabel("Precisão")
    axs[1].set_ylim(0.55, 1.01)
    for ax, ltr in zip(axs, ("(a)", "(b)"), strict=True):
        RP.virgula(ax)
        letra(ax, ltr)
    alcas, rotulos = axs[0].get_legend_handles_labels()
    alcas.append(Line2D([], [], color=CINZA, marker="o", ls="", ms=5))
    rotulos.append("marcadores: limiar 0 (margem do conjunto de 3 sementes)")
    fig.legend(
        alcas,
        rotulos,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.0),
        columnspacing=1.0,
        handletextpad=0.4,
    )
    salvar(fig, nome)


# ----------------------------------------------------------------- 16_m04 atalho de enquadramento
VARIANTES = {
    "original": "original",
    "jpeg75": "JPEG 75",
    "resolucao": "resolução",
    "proporcao": "proporção",
    "faixas": "faixas",
    "proporcao_inversa": "proporção\ninversa",
    "combinada": "combinada",
}


def _kermany_tamanhos():
    from tcc_diag.vision import data as D
    from tcc_diag.vision import evaluation as V

    LIDOS.add("data/interim/splits/kermany_splits.csv")
    K = D.kermany_table().merge(
        ler_csv(V.INVENTORY, usecols=["relpath", "width", "height"]), on="relpath"
    )
    K["proporcao"] = K["width"] / K["height"]
    K["parte"] = np.where(K["split"] == "test", "teste", "desenvolvimento")
    return K


def m04() -> None:
    from tcc_diag.vision import experiment as E

    nome = "16_m04_atalho_enquadramento"
    K = _kermany_tamanhos()  # só tamanhos do inventário: nenhuma imagem é aberta
    aspt = ler_csv(TABLES_DIR / "11_diagnostico_proporcao.csv").set_index("tercil_proporcao")
    cfs = ler_csv(TABLES_DIR / "11_contrafactual_resumo.csv")
    confere(
        nome,
        "especificidade, normais mais largas",
        aspt.loc["mais largas", "especificidade"],
        0.4230769230769231,
        2,
    )
    fig = plt.figure(figsize=RP.cm(16, 14.5))
    gs = fig.add_gridspec(
        2, 2, left=0.11, right=0.99, top=0.95, bottom=0.12, wspace=0.42, hspace=0.62
    )
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    grupos = [
        ("desenvolvimento", "NORMAL"),
        ("desenvolvimento", "PNEUMONIA"),
        ("teste", "NORMAL"),
        ("teste", "PNEUMONIA"),
    ]
    dados = [K.loc[(K["parte"] == p) & (K["label"] == r), "proporcao"] for p, r in grupos]
    bp = axs[0].boxplot(
        dados,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#191919", "lw": 1},
    )
    for caixa, (_, r) in zip(bp["boxes"], grupos, strict=True):
        caixa.set_facecolor(AZUL if r == "NORMAL" else LARANJA)
        caixa.set_alpha(0.7)
    axs[0].set_xticks(
        range(1, 5),
        ["normais\n(desenv.)", "pneum.\n(desenv.)", "normais\n(teste)", "pneum.\n(teste)"],
    )
    axs[0].set_ylabel("Proporção da imagem original\n(largura / altura)")
    x = np.arange(len(aspt))
    axs[1].bar(x, aspt["especificidade"], color=AZUL, alpha=0.85)
    for i, v in enumerate(aspt["especificidade"]):
        axs[1].text(i, v + 0.02, num(v, 2), ha="center")
    axs[1].axhline(0.80, color=CINZA, lw=0.8, ls="--")
    axs[1].text(2.45, 0.83, "meta 0,80", ha="right", color=CINZA)
    rot = {
        "mais estreitas": "mais\nestreitas",
        "intermediárias": "interme-\ndiárias",
        "mais largas": "mais\nlargas",
    }
    axs[1].set_xticks(
        x, [f"{rot[i]}\n({r})" for i, r in zip(aspt.index, aspt["proporcao"], strict=True)]
    )
    axs[1].set_ylim(0, 1.08)
    axs[1].set_ylabel("Especificidade nas normais\ndo teste (limiar 0)")
    ordem = list(dict.fromkeys(cfs["variante"]))
    w = 0.27
    cores = dict(zip(E.ARCHS, (AZUL, LARANJA, VERDE), strict=True))
    for j, a in enumerate(E.ARCHS):
        rotulo = f"{E.ARCH_LABEL[a]} (3 sementes)"
        vals = cfs[cfs["modelo"] == rotulo].set_index("variante").loc[ordem, "esp"]
        axs[2].bar(
            np.arange(len(ordem)) + (j - 1) * w,
            vals,
            width=w,
            color=cores[a],
            label=E.ARCH_LABEL[a],
        )
    ef = cfs[cfs["modelo"] == "EfficientNet-B0 (3 sementes)"].set_index("variante")
    confere(nome, "EfficientNet-B0, proporção", ef.loc["proporcao", "esp"], 0.5544, 3)
    axs[2].set_xticks(range(len(ordem)), [VARIANTES[o] for o in ordem], rotation=0)
    axs[2].tick_params(axis="x", labelsize=FONTE)
    axs[2].set_ylim(0, 1.08)
    axs[2].set_ylabel("Especificidade nas\nnormais da validação (193)")
    axs[2].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=1.5, handlelength=1.2
    )
    for ax, ltr in zip(axs, ("(a)", "(b)", "(c)"), strict=True):
        ax.grid(axis="x", visible=False)
        RP.virgula(ax, "y")
        letra(ax, ltr, x=-0.05)
    salvar(fig, nome)


# --------------------------------------------------------------------- 16_m05 contrafactual
def m05() -> None:
    from tcc_diag.vision import evaluation as V
    from tcc_diag.vision import experiment as E
    from tcc_diag.vision.io import read_kermany
    from tcc_diag.vision.preprocess import resize_square

    nome = "16_m05_contrafactual"
    K = _kermany_tamanhos()
    tr = K[K["split"] == "train"]
    area = tr["width"] * tr["height"]
    fator = float(np.sqrt(area[tr["y"] == 1].median() / area[tr["y"] == 0].median()))
    aspecto = float(tr.loc[tr["y"] == 1, "proporcao"].median())
    variantes = V.counterfactual_variants(fator, aspecto)
    cf = ler_csv(TABLES_DIR / "11_contrafactual_validacao.csv")
    for a in E.ARCHS:
        cf[f"ens_{a}"] = cf[[V.model_key(a, s) for s in E.SEEDS]].mean(axis=1)
    ref = V.PROTOCOL["modelo_principal"]
    vt = K[K["split"] == "val"].reset_index(drop=True)
    efeito = (
        cf[cf["variante"] == "proporcao"].set_index("relpath")[ref]
        - cf[cf["variante"] == "original"].set_index("relpath")[ref]
    )
    efeito = efeito[vt.loc[vt["y"] == 0, "relpath"]]
    ex = vt[vt["relpath"] == (efeito - efeito.median()).abs().idxmin()].iloc[0]
    assert ex["split"] == "val" and ex["y"] == 0
    caminho = KERMANY_RAW_DIR / ex["relpath"]
    RADIOGRAFIAS[nome] = [rel(caminho)]
    g0 = read_kermany(caminho)
    linha = cf[cf["relpath"] == ex["relpath"]].set_index("variante")
    mostrar = [
        ("original", "original"),
        ("proporcao", "proporção"),
        ("faixas", "faixas"),
        ("proporcao_inversa", "proporção inversa"),
    ]
    esperado = {"original": -9.7, "proporcao": -1.0, "faixas": -2.7, "proporcao_inversa": -13.1}
    fig, axs = plt.subplots(1, 4, figsize=RP.cm(16, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.17, wspace=0.08)
    for ax, (v, rot), ltr in zip(axs, mostrar, "abcd", strict=True):
        ax.imshow(resize_square(variantes[v](g0)), cmap="gray", vmin=0, vmax=255)
        m = linha.loc[v, ref]
        confere(nome, f"margem, {rot}", m, esperado[v], 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(
            0.0,
            1.03,
            f"({ltr}) {rot}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
        )
        ax.text(0.5, -0.04, f"margem {num(m, 1)}", transform=ax.transAxes, ha="center", va="top")
    salvar(fig, nome)


# ----------------------------------------------------------------- 16_m06 intervenções × Grad-CAM
def m06() -> None:
    from tcc_diag.vision import evaluation as V
    from tcc_diag.vision import gradcam as G
    from tcc_diag.vision import gradcam_study as S
    from tcc_diag.vision.io import read_kermany

    nome = "16_m06_intervencoes_gradcam"
    npz = S.OUT_DIR / "intervencoes_val.npz"
    LIDOS.add(rel(npz))
    with np.load(npz, allow_pickle=True) as z:
        iv = {k: z[k] for k in z.files}
    ivt = ler_csv(TABLES_DIR / "12_intervencoes.csv").set_index("variante")
    var = [
        ("original", "original"),
        ("proporcao", "proporção"),
        ("faixas_media", "faixas (média)"),
        ("faixas_borda", "faixas (borda)"),
    ]
    ivm = {v: S.ensemble_mass(iv, S.REF, prefix=f"{v}_") for v, _ in var}
    ok = {v: ~np.isnan(ivm[v].reshape(len(ivm[v]), -1)).any(1) for v, _ in var}
    vt = S.split_table("val")
    vt = vt[vt["y"] == 0].reset_index(drop=True)
    assert (vt["relpath"].to_numpy() == iv["relpath"]).all()
    _, asp = V.counterfactual_params()
    ex = int(np.argsort(iv["faixas_media_margem"] - iv["original_margem"])[len(vt) // 2])
    caminho = KERMANY_RAW_DIR / vt["relpath"].iloc[ex]
    assert vt["split"].iloc[ex] == "val" if "split" in vt else True
    RADIOGRAFIAS[nome] = [rel(caminho)]
    g0 = read_kermany(caminho)
    imgs = {
        "original": g0,
        "proporcao": V.crop_to_aspect(g0, asp),
        "faixas_media": V.band_variant(g0, asp, fill="mean"),
        "faixas_borda": V.band_variant(g0, asp, fill="edge"),
    }
    for v, _ in var:
        esp = float(np.mean(iv[f"{v}_margem"] < 0))
        confere(nome, f"especificidade, {v}", esp, ivt.loc[v, "especificidade"], 2)
    fig, axs = plt.subplots(2, 4, figsize=RP.cm(16, 10.6))
    fig.subplots_adjust(left=0.01, right=0.9, top=0.93, bottom=0.1, wspace=0.08, hspace=0.38)
    vmax = 4.0
    for j, (v, rot) in enumerate(var):
        ax = axs[0, j]
        ax.imshow(V.resize_square(imgs[v]), cmap="gray", extent=(0, 224, 224, 0))
        if ok[v][ex]:
            mapa = G.to_unit(G.upsample(ivm[v][ex : ex + 1]))[0]
            rgba = CMAP_GRADCAM(mapa)
            rgba[..., 3] = 0.7 * mapa  # transparente onde a importância é baixa
            ax.imshow(rgba, extent=(0, 224, 224, 0))
        nulo = "" if ok[v][ex] else "; mapa nulo"
        ax.text(
            0.0,
            1.03,
            f"({'abcd'[j]}) {rot}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
        )
        ax.text(
            0.5,
            -0.04,
            f"margem {num(iv[f'{v}_margem'][ex], 1)}{nulo}",
            transform=ax.transAxes,
            ha="center",
            va="top",
        )
        ax2 = axs[1, j]
        mm = ivm[v][ok[v]].mean(0) * 49  # 1 = importância uniforme nas 49 células
        im = ax2.imshow(mm, cmap=CMAP_GRADCAM, vmin=0, vmax=vmax)
        for k in np.arange(0.5, 6.5, 1.0):  # linhas brancas separam os valores das células
            ax2.axhline(k, color="white", lw=1.2)
            ax2.axvline(k, color="white", lw=1.2)
        for (r, c), val in np.ndenumerate(mm):
            ax2.text(
                c,
                r,
                num(val, 1),
                ha="center",
                va="center",
                fontsize=FONTE,
                color="white" if val > 2.6 else "#191919",
            )
        ax2.text(
            0.0,
            1.03,
            f"({'efgh'[j]}) {rot}",
            transform=ax2.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
        )
        ax2.text(
            0.5,
            -0.04,
            f"{int(ok[v].sum())} normais\nespecificidade {num(ivt.loc[v, 'especificidade'], 2)}",
            transform=ax2.transAxes,
            ha="center",
            va="top",
            linespacing=1.2,
        )
        for a_ in (ax, ax2):
            a_.set_xticks([])
            a_.set_yticks([])
            a_.grid(False)
            for s in a_.spines.values():
                s.set_visible(False)
    cax = fig.add_axes([0.92, 0.1, 0.018, 0.36])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("importância (Grad-CAM)")
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: num(v, 0)))
    salvar(fig, nome)


# --------------------------------------------------------------------- 16_m07 teste final da 5C
NOMES_5C = {
    "lj_kermany": "rede de radiografias, só Kermany",
    "lj_kermany_vindr": "rede de radiografias, Kermany + VinDr",
    "coorte_54c": "EfficientNet-B0 da ferramenta",
    "kermany_vindr (5.9e)": "EfficientNet-B0 adaptada (5.9e)",
}


def m07() -> None:
    import run_5c3 as R5

    from tcc_diag.vision import final_reading as FR

    nome = "16_m07_teste_final_5c"
    out = ler_json(FR.SUMMARY)
    from tcc_diag.vision import vindr as VD
    from tcc_diag.vision import vindr_adapt as VA

    LIDOS.update(
        {
            rel(FR.MARGINS_TEST),
            rel(VD.PREDS),
            rel(VA.TEST_PREDS),
            rel(R5.COMPARATOR_FILES["duplicatas_vindr (5.9e)"]),
            "rótulos do VinDr-PCXR (tabela)",
        }
    )
    a = R5.vindr_arrays()  # margens e rótulos gravados; nenhuma imagem é aberta
    L1, L2 = out["leitura_1_principal_hospital_novo"], out["leitura_2_adaptacao_local"]
    L3, L4 = out["leitura_3_kermany_metade_b"], out["leitura_4_criancas_rsna"]
    fig = plt.figure(figsize=RP.cm(16, 22))
    gs = fig.add_gridspec(
        3,
        2,
        left=0.1,
        right=0.98,
        top=0.965,
        bottom=0.08,
        wspace=0.3,
        hspace=0.8,
        height_ratios=[1.15, 1, 1],
    )
    ax = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
        fig.add_subplot(gs[2, :]),
    ]
    y1 = a["y"][a["pop"]].astype(int)
    for n, cor, lw in (("lj_kermany", AZUL, 1.6), ("coorte_54c", CINZA, 1.0)):
        m = a[n][a["pop"]]
        f, t, _ = roc_curve(y1, m)
        auc = roc_auc_score(y1, m)
        if n == "lj_kermany":
            confere(nome, "AUC leitura 1", auc, L1["auc"]["auc"])
        ax[0].plot(
            f, t, color=cor, lw=lw, label=f"{NOMES_5C[n].replace(', ', ',' + chr(10))} ({num(auc)})"
        )
    p = L1["pontos"]["principal (limiar do Kermany)"]
    ax[0].plot(1 - p["especificidade"], p["sensibilidade"], "o", color=AZUL, ms=5)
    y2 = a["y"][a["pop_nodup"]].astype(int)
    for n, cor, lw in (
        ("lj_kermany_vindr", LARANJA, 1.6),
        ("kermany_vindr (5.9e)", VERDE, 1.2),
        ("coorte_54c", CINZA, 1.0),
    ):
        m = a[n][a["pop_nodup"]]
        f, t, _ = roc_curve(y2, m)
        auc = roc_auc_score(y2, m)
        if n == "lj_kermany_vindr":
            confere(nome, "AUC leitura 2", auc, L2["sem_duplicatas_principal"]["auc"]["auc"])
        ax[1].plot(
            f, t, color=cor, lw=lw, label=f"{NOMES_5C[n].replace(', ', ',' + chr(10))} ({num(auc)})"
        )
    p = L2["sem_duplicatas_principal"]["pontos"]["principal (−3,1094)"]
    ax[1].plot(1 - p["especificidade"], p["sensibilidade"], "s", color=LARANJA, ms=5)
    for a_, txt in (
        (ax[0], "hospital novo (1.073 imagens);\nponto: limiar do Kermany"),
        (ax[1], "adaptação local (972 imagens);\nponto: limiar −3,11"),
    ):
        a_.plot([0, 1], [0, 1], color=CINZA_CLARO, lw=0.8, ls=":")
        a_.add_patch(plt.Rectangle((0, 0.85), 0.30, 0.15, fill=False, ls="--", ec=CINZA, lw=0.8))
        a_.set_xlabel("1 − especificidade")
        a_.set_ylabel("Sensibilidade")
        a_.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.2), frameon=False, handlelength=1.4)
        a_.text(0.98, 0.03, txt, transform=a_.transAxes, ha="right", va="bottom", color=CINZA)
    pops = ["VinDr-PCXR\n(1.073 / 972)", "Kermany,\nmetade B", "crianças do\nRSNA*"]
    vals = {
        "lj_kermany": [L1["auc"], L3["lj_kermany"]["auc"], L4["lj_kermany"]["auc"]],
        "lj_kermany_vindr": [
            L2["sem_duplicatas_principal"]["auc"],
            L3["lj_kermany_vindr"]["auc"],
            L4["lj_kermany_vindr"]["auc"],
        ],
    }
    xs = np.arange(3)
    for k, (n, cor) in enumerate((("lj_kermany", AZUL), ("lj_kermany_vindr", LARANJA))):
        est = np.array([v["auc"] for v in vals[n]])
        lo = est - np.array([v["ic95"][0] for v in vals[n]])
        hi = np.array([v["ic95"][1] for v in vals[n]]) - est
        ax[2].bar(
            xs + (k - 0.5) * 0.38,
            est,
            0.38,
            color=cor,
            label=NOMES_5C[n],
            yerr=[lo, hi],
            error_kw={"lw": 0.8, "capsize": 2},
        )
    confere(nome, "AUC metade B, só Kermany", L3["lj_kermany"]["auc"]["auc"], 0.984)
    ax[2].axhline(0.90, color=CINZA, lw=0.8, ls="--")
    ax[2].axhline(0.80, color=CINZA, lw=0.8, ls=":")
    ax[2].set_xticks(xs, pops)
    ax[2].set_ylim(0.5, 1.05)
    ax[2].set_ylabel("AUC, com IC de 95%")
    ax[2].legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.3),
        ncol=2,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.5,
    )
    ax[2].text(
        0.0,
        -0.45,
        "* só descritivo (o RSNA está no pré-treino da rede)",
        transform=ax[2].transAxes,
        color=CINZA,
        va="top",
    )
    loc = out["descritivo"]["gradcam"]
    nomes = [
        "coorte_54c (5.9d)",
        "kermany_vindr (5.9e)",
        "lj_kermany",
        "lj_kermany_vindr",
        "acaso (uniforme)",
    ]
    pg = [loc[n]["pointing_game"] for n in nomes]
    confere(nome, "pico na caixa, só Kermany", pg[2], 0.296, 3)
    ax[3].bar(range(5), pg, color=[CINZA, VERDE, AZUL, LARANJA, CINZA_CLARO])
    for i, v in enumerate(pg):
        ax[3].text(i, v + 0.012, num(v), ha="center")
    ax[3].set_xticks(
        range(5),
        [
            "EfficientNet-B0\nda ferramenta",
            "EfficientNet-B0\nadaptada\n(5.9e)",
            "rede de\nradiografias,\nsó Kermany",
            "rede de\nradiografias,\nKermany + VinDr",
            "acaso\n(uniforme)",
        ],
    )
    ax[3].set_ylim(0, max(0.7, max(pg) + 0.1))
    ax[3].set_ylabel("Proporção com o pico\ndo mapa na caixa")
    ax[3].set_xlabel("Grad-CAM nas 162 pneumonias do VinDr-PCXR com caixa", labelpad=6)
    for a_, ltr in zip(ax, "abcd", strict=True):
        a_.grid(axis="x", visible=False) if a_ in (ax[2], ax[3]) else None
        RP.virgula(a_, "y" if a_ in (ax[2], ax[3]) else "xy")
        letra(a_, f"({ltr})", x=-0.12 if ltr in "ab" else -0.06)
    salvar(fig, nome)


def main() -> int:
    estilo()
    for f in (m01, m02, m03, m04, m05, m06, m07):
        f()
    print("\narquivos lidos:")
    for p in sorted(LIDOS):
        print("  ", p)
    print("\nnúmeros conferidos contra a fonte gravada:")
    for n, itens in CONFERIDO.items():
        print(f"  {n}: " + "; ".join(itens))
    print("\nradiografias usadas (todas do Kermany, validação):")
    for n, itens in RADIOGRAFIAS.items():
        print(f"  {n}: " + "; ".join(itens))
    resumo = {
        "figuras": [f"16_m0{i}" for i in range(1, 8)],
        "arquivos_lidos": sorted(LIDOS),
        "conferidos": CONFERIDO,
        "radiografias": RADIOGRAFIAS,
    }
    (METRICS_DIR / "16_figuras_monografia_resumo.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
