"""Explicações LIME dos modelos tabulares e a sua avaliação (Etapa 3.4).

O LIME (Ribeiro et al. 2016, Eq. 1 e Algoritmo 1, p. 3–4) explica uma predição ajustando um modelo
linear ponderado a amostras perturbadas. Na implementação tabular da biblioteca `lime`:

- as amostras são sorteadas da distribuição de TREINO de cada variável, independentemente umas das
  outras, e não ao redor do paciente (Molnar, `lime.qmd`, l. 226–232);
- com `discretize_continuous=True` (padrão), cada variável contínua vira quartis; a representação
  interpretável é binária: 1 se a amostra cai no mesmo quartil (ou na mesma categoria) do
  paciente, 0 caso contrário. O peso de uma variável é, portanto, o efeito de "ter o valor deste
  paciente" na probabilidade;
- a vizinhança é definida por um kernel exponencial, de largura padrão 0,75·√p (p = número de
  variáveis; Molnar l. 381–390). A escolha da largura "é um problema não resolvido" (l. 614–617);
- o ajuste é uma regressão Ridge (alpha = 1) ponderada; `score` é o R² ponderado dessa regressão
  nas amostras, a fidelidade local (Ribeiro p. 4; Molnar l. 601).

Este módulo só embrulha a biblioteca, para que todas as análises usem a mesma configuração, e
define as medidas de estabilidade e de concordância com o SHAP.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from tcc_diag.tabular.preprocessing import FEATURES

# Variáveis discretas tratadas como categorias pelo LIME (amostradas pela frequência observada).
# `ca` (0–3 vasos) entra aqui: os seus quartis seriam degenerados (25% = 50% = 0).
LIME_CATEGORICAL: tuple[str, ...] = ("sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal")
DEFAULT_WIDTH_FACTOR = 0.75  # padrão da biblioteca: largura = 0,75·√p
DEFAULT_NUM_SAMPLES = 5000  # padrão da biblioteca (Ribeiro p. 4 usa N = 5000)
TOP_K = 5


@dataclass(frozen=True)
class LimeConfig:
    width_factor: float = DEFAULT_WIDTH_FACTOR
    num_samples: int = DEFAULT_NUM_SAMPLES
    discretize: bool = True

    @property
    def name(self) -> str:
        d = "" if self.discretize else ", contínuo"
        return f"largura {self.width_factor:g}·√p, N={self.num_samples}{d}"


def fill_for_lime(X: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """O LIME não aceita NaN. Preenche com a moda da referência, que é o mesmo valor usado pelo
    imputador do pipeline da LR (`most_frequent` em `ca` e `thal`); a predição não muda."""
    return X[list(FEATURES)].fillna(reference[list(FEATURES)].mode().iloc[0]).astype(float)


def _seed(seed: int, row: int) -> int:
    """Uma sequência aleatória por (seed, paciente). A mesma seed é reutilizada entre larguras
    de kernel (números aleatórios comuns): a diferença entre larguras não é ruído de amostragem."""
    return int(np.random.SeedSequence([seed, row]).generate_state(1)[0])


def make_explainer(background: pd.DataFrame, config: LimeConfig, random_state: int):
    from lime.lime_tabular import LimeTabularExplainer

    cat_idx = [list(FEATURES).index(c) for c in LIME_CATEGORICAL]
    return LimeTabularExplainer(
        fill_for_lime(background, background).to_numpy(),
        mode="classification",
        feature_names=list(FEATURES),
        categorical_features=cat_idx,
        discretize_continuous=config.discretize,
        discretizer="quartile",
        kernel_width=config.width_factor * np.sqrt(len(FEATURES)),
        random_state=random_state,
    )


def proba_function(model):
    """Converte `model.predict_proba` (DataFrame → P(doença)) no formato do LIME (2 colunas)."""

    def f(Z: np.ndarray) -> np.ndarray:
        p = np.asarray(model.predict_proba(pd.DataFrame(Z, columns=list(FEATURES))), dtype=float)
        return np.column_stack([1 - p, p])

    return f


def explain(model, background: pd.DataFrame, x: pd.Series, config: LimeConfig, *, seed: int,
            row: int) -> dict:
    """Uma explicação LIME de P(doença) para o paciente `x` (13 variáveis clínicas)."""
    ex = make_explainer(background, config, _seed(seed, row))
    xv = fill_for_lime(x.to_frame().T, background).to_numpy()[0]
    e = ex.explain_instance(xv, proba_function(model), num_features=len(FEATURES),
                            num_samples=config.num_samples, labels=(1,))
    w = dict(e.as_map()[1])
    out = {f: float(w.get(i, 0.0)) for i, f in enumerate(FEATURES)}
    out.update(score=float(e.score), local_pred=float(np.ravel(e.local_pred)[0]),
               intercept=float(e.intercept[1]))
    return out


def run_grid(model, X: pd.DataFrame, configs, seeds, *, n_jobs: int = 1) -> pd.DataFrame:
    """Explica todos os pacientes de `X` em todas as configurações e seeds. Formato longo: uma
    linha por (configuração, seed, paciente), com os 13 pesos, o R² local e a predição local."""
    configs = list(configs)
    pred = pd.Series(np.asarray(model.predict_proba(X), dtype=float), index=X.index)

    def one_row(row):
        recs = []
        for (ci, cfg), s in itertools.product(enumerate(configs), seeds):
            r = explain(model, X, X.loc[row], cfg, seed=s, row=int(row))
            recs.append({"config": ci, **asdict(cfg), "seed": s, "row": int(row),
                         "pred": float(pred[row]), **r})
        return recs

    out = Parallel(n_jobs=n_jobs)(delayed(one_row)(r) for r in X.index)
    return pd.DataFrame([r for rs in out for r in rs])


def effective_sample_size(background: pd.DataFrame, x: pd.Series, config: LimeConfig, *,
                          seed: int, row: int) -> float:
    """Tamanho efetivo da amostra (Kish) dos pesos do kernel: (Σw)² / Σw². Vale N quando o kernel
    é plano (todas as amostras pesam igual, explicação global) e cai quando ele é local.
    Reproduz o sorteio e as distâncias de `LimeTabularExplainer.explain_instance` (lime 0.2)."""
    import sklearn.metrics

    ex = make_explainer(background, config, _seed(seed, row))
    xv = fill_for_lime(x.to_frame().T, background).to_numpy()[0]
    data, _ = ex._LimeTabularExplainer__data_inverse(xv, config.num_samples)  # API privada
    scaled = (data - ex.scaler.mean_) / ex.scaler.scale_
    d = sklearn.metrics.pairwise_distances(scaled, scaled[0].reshape(1, -1)).ravel()
    width = config.width_factor * np.sqrt(len(FEATURES))
    w = np.sqrt(np.exp(-(d**2) / width**2))  # o mesmo kernel da biblioteca
    return float(w.sum() ** 2 / (w**2).sum())


# ----------------------------------------------------------------------------- medidas


def topk(w: np.ndarray, k: int = TOP_K) -> frozenset:
    """Índices das k variáveis de maior |peso| (desempate pela ordem das variáveis)."""
    return frozenset(np.argsort(-np.abs(np.asarray(w)), kind="stable")[:k].tolist())


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b)


def seed_stability(W: np.ndarray, k: int = TOP_K) -> dict:
    """Estabilidade entre seeds para um paciente. `W`: seeds × variáveis.
    - jaccard: média do Jaccard do top-k entre todos os pares de seeds;
    - same_top1: fração dos pares com a mesma variável principal;
    - sign_flip: 1 se alguma variável do top-3 (pela média) troca de sinal entre seeds."""
    W = np.asarray(W, dtype=float)
    sets = [topk(w, k) for w in W]
    tops = [int(np.argmax(np.abs(w))) for w in W]
    pairs = list(itertools.combinations(range(len(W)), 2))
    top3 = list(topk(W.mean(axis=0), 3))
    sub = np.sign(W[:, top3])
    return {"jaccard": float(np.mean([jaccard(sets[i], sets[j]) for i, j in pairs])),
            "same_top1": float(np.mean([tops[i] == tops[j] for i, j in pairs])),
            "sign_flip": int(bool(((sub > 0).any(axis=0) & (sub < 0).any(axis=0)).any()))}


def agreement(a: np.ndarray, b: np.ndarray, k: int = 3) -> dict:
    """Concordância entre duas explicações do mesmo paciente (ex.: LIME × SHAP):
    τ-b de Kendall entre as magnitudes, Jaccard do top-k e concordância de sinal no top-k de `b`."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    tb = list(topk(b, k))
    return {"kendall_tau": float(stats.kendalltau(np.abs(a), np.abs(b)).statistic),
            "jaccard_top3": jaccard(topk(a, k), topk(b, k)),
            "same_top1": int(np.argmax(np.abs(a)) == np.argmax(np.abs(b))),
            "sign_agree_top3": float(np.mean(np.sign(a[tb]) == np.sign(b[tb])))}


# ----------------------------------------------------------------------------- cache


def module_signature() -> str:
    """Hash do código deste módulo: qualquer mudança invalida a grade salva."""
    src = inspect.getsource(inspect.getmodule(module_signature))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def run_grid_cached(path: Path, model, X: pd.DataFrame, configs, seeds, *, params: dict,
                    n_jobs: int = 1, force: bool = False) -> tuple[pd.DataFrame, bool]:
    """`run_grid` com cache em parquet, validado pela assinatura do módulo e pelos parâmetros."""
    path = Path(path)
    meta_p = path.with_suffix(".json")
    expected = {"module_signature": module_signature(),
                "configs": [asdict(c) for c in configs], "seeds": list(seeds), **params}
    if not force and path.is_file() and meta_p.is_file():
        if json.loads(meta_p.read_text(encoding="utf-8")) == expected:
            return pd.read_parquet(path), True
    df = run_grid(model, X, configs, seeds, n_jobs=n_jobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    meta_p.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return df, False
