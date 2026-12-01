"""Calibração, recalibração e limiares sem vazamento (etapa 2.4).

Regra central (Kuhn & Johnson 2013, p. 425): o limiar de decisão deve ser derivado de dados
**independentes** dos usados para avaliá-lo. Derivá-lo nas predições de treino dá viés otimista,
e derivá-lo no teste destrói a avaliação (Ewald 2006). O mesmo vale para a recalibração.

Solução: em cada fold externo, o modelo com os hiperparâmetros escolhidos pela busca gera
predições fora-da-amostra **internas** (CV 5-fold só no treino externo, com as mesmas partições da
busca). Limiares e recalibradores são ajustados nessas predições e aplicados, congelados, ao fold
externo.

Ressalva: os hiperparâmetros foram escolhidos olhando essas mesmas partições internas, então as
predições internas são levemente otimistas. Isso afeta o limiar, mas nunca a avaliação, que
continua no fold externo intocado.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)

from tcc_diag.tabular.nested_cv import SEED, ModelSpec, Split, inner_seed

EPS = 1e-6


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _expit(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


# ---------------------------------------------------------------- predições internas


def _inner_oof_one(spec, X, y, split: Split, params: dict, seed: int, n_splits: int):
    X_tr, y_tr = X.iloc[split.train], y.iloc[split.train]
    cv = StratifiedKFold(
        n_splits, shuffle=True, random_state=inner_seed(seed, split.repeat, split.fold)
    )
    p = cross_val_predict(spec.build(params), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    return pd.DataFrame({
        "repeat": split.repeat, "fold": split.fold, "row": split.train,
        "y": y_tr.to_numpy(), "proba": p,
    })  # fmt: skip


def inner_oof_predictions(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[Split],
    folds: pd.DataFrame,
    *,
    seed: int = SEED,
    n_splits: int = 5,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Predições fora-da-amostra internas (no treino externo) com os hiperparâmetros de cada fold.

    Args:
        folds: tabela `tab_folds_<modelo>` da CV aninhada (fornece os hiperparâmetros por fold).

    Returns:
        Uma linha por (repeat, fold, paciente do treino externo): y e probabilidade interna.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    params = folds.set_index(["repeat", "fold"])["params"]
    out = Parallel(n_jobs=n_jobs)(
        delayed(_inner_oof_one)(
            spec, X, y, s, json.loads(params.loc[(s.repeat, s.fold)]), seed, n_splits
        )
        for s in splits
    )
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- limiares


def youden_threshold(y, p) -> float:
    """Limiar que maximiza J = sensibilidade + especificidade − 1 (Youden 1950; Kuhn p. 424)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    cands = np.unique(p)
    best_t, best_j = 0.5, -np.inf
    for t in cands:
        pred = p >= t
        j = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1
        if j > best_j:
            best_t, best_j = float(t), j
    return best_t


def sensitivity_threshold(y, p, target: float) -> float:
    """Maior limiar t com sensibilidade(p ≥ t) ≥ target (maximiza a especificidade sob a meta)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos = np.sort(p[y == 1])
    k = int(np.floor((1 - target) * len(pos)))  # nº máximo de positivos que podem ficar abaixo
    return float(pos[k]) if len(pos) else 0.5


def specificity_threshold(y, p, target: float) -> float:
    """Menor limiar t com especificidade(p < t) ≥ target (maximiza a sensibilidade sob a meta)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    neg = np.sort(p[y == 0])
    k = int(np.ceil(target * len(neg))) - 1  # índice do negativo que precisa ficar abaixo de t
    return float(np.nextafter(neg[k], np.inf)) if len(neg) else 0.5


# ---------------------------------------------------------------- calibração


def calibration_slope_intercept(y, p) -> dict[str, float]:
    """Inclinação de calibração e calibração-na-média (*calibration-in-the-large*).

    - inclinação: coeficiente de logit(p) em logit P(y=1) = a + b·logit(p). b < 1 = predições
      extremas demais (sobreajuste); b > 1 = predições tímidas demais.
    - CITL: intercepto com logit(p) como *offset* (b fixo em 1). < 0 = risco superestimado.

    Referência externa: Van Calster et al. 2019, BMC Medicine 17:230 (hierarquia de calibração).
    """
    y = np.asarray(y, dtype=float)
    lp = _logit(p)
    fam = sm.families.Binomial()
    slope = sm.GLM(y, sm.add_constant(lp), family=fam).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=fam, offset=lp).fit().params[0]
    return {"slope": float(slope), "citl": float(citl), "mean_pred": float(np.mean(p)),
            "observed": float(y.mean())}  # fmt: skip


class LogisticRecalibrator:
    """Recalibração logística (Platt 2000; Kuhn p. 250): logit p' = a + b·logit(p) [+ c·grupo].

    Com `group` (ex.: sexo), o recalibrador também corrige a calibração-na-média por grupo.
    """

    def fit(self, p, y, group=None) -> LogisticRecalibrator:
        Z = self._design(p, group)
        self.with_group_ = group is not None
        self.coef_ = sm.GLM(np.asarray(y, float), Z, family=sm.families.Binomial()).fit().params
        return self

    def transform(self, p, group=None) -> np.ndarray:
        if self.with_group_ and group is None:
            raise ValueError("recalibrador ajustado com grupo: informe `group`")
        return _expit(self._design(p, group if self.with_group_ else None) @ self.coef_)

    @staticmethod
    def _design(p, group) -> np.ndarray:
        cols = [np.ones(len(p)), _logit(p)]
        if group is not None:
            cols.append(np.asarray(group, dtype=float))
        return np.column_stack(cols)


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Gráfico de calibração por quantis de p (Kuhn p. 249): média prevista × observada por bin."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, float)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    g = d.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    z = 1.96
    ph, n = g["obs"], g["n"]
    center = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    g["lo"], g["hi"] = center - half, center + half  # IC de Wilson
    return g.reset_index()


# ---------------------------------------------------------------- viés-variância


def bias_variance_squared(
    build, X: pd.DataFrame, y: pd.Series, *, n_splits: int = 5, n_repeats: int = 20,
    seed: int = SEED, n_jobs: int = -1,
) -> dict[str, float | np.ndarray]:  # fmt: skip
    """Decomposição viés² + variância do erro quadrático das probabilidades (Brier).

    Em CV repetida, cada paciente i recebe `n_repeats` predições fora-da-amostra, de modelos
    treinados em conjuntos de treino diferentes. Para cada i, vale a identidade exata
        média_j (p_ij − y_i)² = (p̄_i − y_i)² + var_j(p_ij),
    que se mantém na média sobre os pacientes:
        erro esperado = "viés²" + variância.
    Como y é 0/1, o termo "viés²" inclui o ruído irredutível (erro de Bayes); a variância mede
    quanto o modelo muda quando os dados de treino mudam (Hastie et al. 2009, §7.3).
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    def one(tr, te):
        m = build().fit(X.iloc[tr], y.iloc[tr])
        return te, m.predict_proba(X.iloc[te])[:, 1]

    out = Parallel(n_jobs=n_jobs)(delayed(one)(tr, te) for tr, te in rskf.split(X, y))
    P = np.full((n_repeats, len(X)), np.nan)
    for k, (te, p) in enumerate(out):
        P[k // n_splits, te] = p
    yv = y.to_numpy().astype(float)
    mean_p = P.mean(axis=0)
    bias2_i = (mean_p - yv) ** 2
    var_i = P.var(axis=0)
    loss_i = ((P - yv) ** 2).mean(axis=0)
    return {"loss": float(loss_i.mean()), "bias2": float(bias2_i.mean()),
            "variance": float(var_i.mean()), "var_i": var_i, "predictions": P}  # fmt: skip


# ---------------------------------------------------------------- recalibração + limiares aninhados


def nested_calibrated_predictions(
    inner: pd.DataFrame, oof: pd.DataFrame, splits, sex: np.ndarray,
    *, target_sens_low: float = 0.95, target_spec_high: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Recalibração Platt + sexo e limiares das três faixas, aninhados (etapas 2.4 e 2.5b).

    Em cada fold externo: recalibrador e limiares são ajustados nas predições INTERNAS e
    aplicados, congelados, ao fold externo (Kuhn & Johnson, p. 425).

    Args:
        inner: saída de `inner_oof_predictions` (repeat, fold, row, y, proba).
        oof: predições externas da CV aninhada (`tab_oof_<modelo>`: repeat, fold, row, y, proba).
        sex: vetor 0/1 do sexo de cada paciente (posição = `row`).

    Returns:
        (probabilidades por paciente e fold: y, sexo, sem recalibração, Platt + sexo;
         limiares por fold: t_baixo, t_alto).
    """
    probs, thr = [], []
    for s in splits:
        ii = inner[(inner["repeat"] == s.repeat) & (inner["fold"] == s.fold)]
        oo = oof[(oof["repeat"] == s.repeat) & (oof["fold"] == s.fold)].sort_values("row")
        pi, yi, gi = ii["proba"].to_numpy(), ii["y"].to_numpy(), sex[ii["row"]]
        po, go = oo["proba"].to_numpy(), sex[oo["row"]]
        rec = LogisticRecalibrator().fit(pi, yi, group=gi)
        pin = rec.transform(pi, group=gi)
        t_lo = sensitivity_threshold(yi, pin, target_sens_low)
        t_hi = specificity_threshold(yi, pin, target_spec_high)
        thr.append({"repeat": s.repeat, "fold": s.fold,
                    "t_baixo": min(t_lo, t_hi), "t_alto": max(t_lo, t_hi)})  # fmt: skip
        probs.append(pd.DataFrame({
            "repeat": s.repeat, "fold": s.fold, "row": oo["row"].to_numpy(),
            "y": oo["y"].to_numpy(), "sex": go, "raw": po, "cal": rec.transform(po, group=go),
        }))  # fmt: skip
    return pd.concat(probs, ignore_index=True), pd.DataFrame(thr)


def median_params(folds: pd.DataFrame) -> dict:
    """Hiperparâmetros "típicos" dos folds externos da CV aninhada (coluna `params`, JSON):
    mediana dos numéricos (inteiros continuam inteiros) e moda dos booleanos/categóricos.
    Estava copiada em 4 notebooks (04a, 04e, 05, 05b); movida para cá na etapa 6.1."""
    P = pd.DataFrame([json.loads(s) for s in folds["params"]])
    out: dict = {}
    for c in P.columns:
        v = P[c]
        if pd.api.types.is_bool_dtype(v) or not pd.api.types.is_numeric_dtype(v):
            out[c] = v.mode().iloc[0]
        elif all(float(x).is_integer() for x in v):
            out[c] = int(round(v.median()))
        else:
            out[c] = float(v.median())
    return out
