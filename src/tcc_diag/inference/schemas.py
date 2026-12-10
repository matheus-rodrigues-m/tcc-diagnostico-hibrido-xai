"""Esquemas de entrada e saída dos serviços (etapa 7.1), com Pydantic.

Dois níveis de checagem nos dados clínicos (Sculley et al. 2015, p. 7: *action limits*):
- **limite rígido** (`HARD_RANGES`): valor fisiologicamente implausível ou fora do que o
  formulário admite → `InvalidInputError` (a estimativa não é feita);
- **faixa do treino** (`TRAIN_RANGES`, mínimo e máximo do Cleveland): valor plausível, mas nunca
  visto pelo modelo → a estimativa sai com aviso de extrapolação.
As categóricas só aceitam os códigos do `heart-disease.names` (`CATEGORICAL_DOMAINS`).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tcc_diag.inference.errors import InvalidInputError
from tcc_diag.tabular.data import COLUMNS, TARGET
from tcc_diag.tabular.labels import FEATURE_LABELS

# limites rígidos: fora deles, o valor é erro de digitação ou de unidade
HARD_RANGES: dict[str, tuple[float, float]] = {
    "age": (18, 100), "trestbps": (60, 260), "chol": (80, 700), "thalach": (40, 240),
    "oldpeak": (0.0, 10.0),
}
# mínimo e máximo do Cleveland (303 pacientes; conferido em tests/test_inference_heart.py)
TRAIN_RANGES: dict[str, tuple[float, float]] = {
    "age": (29, 77), "trestbps": (94, 200), "chol": (126, 564), "thalach": (71, 202),
    "oldpeak": (0.0, 6.2),
}

# ordem das variáveis do modelo; igual a `preprocessing.FEATURES` (conferido nos testes), mas sem
# importar o scikit-learn: a API local precisa subir rápido para mostrar "carregando" (7.6)
FEATURES: list[str] = [c for c in COLUMNS if c != TARGET]

_FROZEN = ConfigDict(extra="forbid", frozen=True)


class HeartInput(BaseModel):
    """Paciente do módulo cardíaco, nos códigos do UCI (a interface mostra os nomes, D3.19).
    `ca` e `thal` são opcionais: sem algum deles, o serviço usa o modelo reduzido (2.5b)."""

    model_config = _FROZEN

    age: int = Field(ge=HARD_RANGES["age"][0], le=HARD_RANGES["age"][1])
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: float = Field(ge=HARD_RANGES["trestbps"][0], le=HARD_RANGES["trestbps"][1])
    chol: float = Field(ge=HARD_RANGES["chol"][0], le=HARD_RANGES["chol"][1])
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(ge=HARD_RANGES["thalach"][0], le=HARD_RANGES["thalach"][1])
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=HARD_RANGES["oldpeak"][0], le=HARD_RANGES["oldpeak"][1])
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3] | None = None
    thal: Literal[3, 6, 7] | None = None

    def to_frame(self) -> pd.DataFrame:
        row = {f: (np.nan if getattr(self, f) is None else float(getattr(self, f)))
               for f in FEATURES}
        return pd.DataFrame([row], columns=FEATURES)


class XrayInput(BaseModel):
    """Dados obrigatórios para o raio-X: a idade decide o módulo (D5.67)."""

    model_config = _FROZEN

    age: float = Field(ge=0, le=120, description="idade em anos (frações para lactentes)")


def _message(err: dict) -> tuple[str, str]:
    field = str(err["loc"][0]) if err["loc"] else "?"
    label = FEATURE_LABELS.get(field, "idade" if field == "age" else field)
    t = err["type"]
    if t == "missing" or err.get("input", 0) is None:  # ausente ou deixado em branco
        return field, f"{label}: campo obrigatório"
    if t == "extra_forbidden":
        return field, f"{field}: campo desconhecido"
    if t in ("greater_than_equal", "less_than_equal"):
        lo, hi = HARD_RANGES.get(field, (0, 120))
        return field, f"{label}: valor fora do intervalo aceito ({lo}–{hi})"
    if t == "literal_error":
        return field, f"{label}: categoria inválida"
    return field, f"{label}: valor inválido"


def validate(schema: type[BaseModel], data: Any) -> BaseModel:
    """Valida `data` (dicionário ou o próprio modelo) e converte erros do Pydantic em
    `InvalidInputError` com mensagens em português."""
    if isinstance(data, schema):
        return data
    try:
        return schema.model_validate(data)
    except ValidationError as e:
        msgs = [_message(err) for err in e.errors()]
        raise InvalidInputError("; ".join(m for _, m in msgs),
                                fields=[f for f, _ in msgs]) from None


# ------------------------------------------------------------------ saídas


class Contribution(BaseModel):
    """Contribuição SHAP de uma variável clínica (dummies somadas), na escala de log-odds da
    probabilidade mostrada (recalibrada)."""

    model_config = _FROZEN

    feature: str
    label: str
    value: str
    logodds: float
    direction: Literal["aumenta", "diminui"]


class HeartResult(BaseModel):
    model_config = _FROZEN

    model: Literal["completo", "reduzido"]
    probability: float
    zone: Literal["baixo risco", "indeterminado", "alto risco"]
    zone_text: str
    t_low: float
    t_high: float
    top3: list[Contribution]
    contributions: list[Contribution]
    base_logodds: float
    warnings: list[str]
    explanation_caption: str
    notes: dict[str, str]
    disclaimer: str
    artifact_sha256: str


class GradCamResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    mass: list[list[float]] | None  # 7 × 7, soma 1; None = nenhuma evidência
    null_seeds: int
    legend: str


class DomainResult(BaseModel):
    """Domínio de aplicabilidade (7.8b): a radiografia se parece com as do treino do módulo?"""

    model_config = ConfigDict(frozen=True)

    inside: bool
    score: float        # Mahalanobis normalizada, média das 3 redes (1 = mediana da validação)
    threshold: float    # percentil 95 da validação
    percentile: float   # fração da validação com escore menor ou igual (0–1)
    decides: bool       # True: fora do domínio torna o resultado inconclusivo (critérios aprovados)


class XrayResult(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    module: Literal["pediatrico", "adulto"]
    # D7.29; "nao_usar" (D7.34): hospital cujo perfil reprovou o módulo, sem leitura nenhuma
    status: Literal["positivo", "negativo", "inconclusivo", "nao_usar"]
    positive: bool | None  # leitura da rede (margem ≥ limiar), mesmo se inconclusivo
    output_text: str
    network_text: str   # leitura da rede em palavras (secundária quando inconclusivo)
    probability: float | None
    margin: float | None
    seed_margins: list[float]
    agreement: bool | None
    gradcam: GradCamResult
    domain: DomainResult | None
    threshold: float | None = None              # limiar de margem usado (0 = o do treino)
    module_threshold: float | None = None       # limiar do módulo: julga a concordância (D7.39)
    probability_threshold: float | None = None  # probabilidade no limiar (escala da tela)
    site: dict | None = None                    # hospital escolhido e o uso do perfil (7.8c.2)
    warnings: list[str]
    notes: list[str]
    image_info: dict
    disclaimer: str
    image_256: Any = Field(default=None, exclude=True, repr=False)  # para a sobreposição
