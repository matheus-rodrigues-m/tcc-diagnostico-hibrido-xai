"""Serviço do módulo cardíaco (etapa 7.1).

Entrada validada (`HeartInput`) → escolha do modelo → probabilidade calibrada e faixa de risco →
explicação SHAP exata → avisos. Usa os mesmos objetos da avaliação (`HeartRiskModel`, Fase 2) e o
mesmo cálculo do SHAP da Fase 3 (`explain.lr_shap_from_reference`), sem cópias (Sculley et al.
2015, p. 5).

Regras (já decididas):
- `ca` **e** `thal` informados → modelo completo; senão → reduzido, com aviso (2.5b, D3.12);
- três faixas: baixo risco / indeterminado / alto risco (zona equívoca, Kuhn p. 254);
- explicação = 3 maiores contribuições, com valor e sinal, sem eleger um fator principal (D3.8);
  o LIME não aparece aqui (D3.14); contribuições rotuladas como descrição do modelo (D3.17).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tcc_diag import model_index as MI
from tcc_diag.inference import texts as TX
from tcc_diag.inference.errors import InvalidInputError, ModelUnavailableError
from tcc_diag.inference.schemas import (
    TRAIN_RANGES,
    Contribution,
    HeartInput,
    HeartResult,
    validate,
)
from tcc_diag.paths import HEART_MODELS_DIR
from tcc_diag.tabular.explain import (
    FEATURE_LABELS,
    format_value,
    group_by_feature,
    lr_shap_from_reference,
)
from tcc_diag.tabular.final_model import HeartRiskModel, load_model

MODELS = {"completo": ("manifest.json", "shap_referencia.json"),
          "reduzido": ("manifest_reduzido.json", "shap_referencia_reduzido.json")}
ADDITIVITY_TOL = 1e-9


def _logit(p: float) -> float:
    return float(np.log(p) - np.log1p(-p))


class HeartRiskService:
    def __init__(self, models: dict[str, tuple[HeartRiskModel, dict, dict]]):
        self.models = models

    @classmethod
    def load(cls, directory: Path = HEART_MODELS_DIR) -> HeartRiskService:
        """Carrega os dois modelos conferindo o SHA-256 contra os manifestos e a referência do
        SHAP contra o artefato."""
        out = {}
        for name, (man_file, ref_file) in MODELS.items():
            try:
                man = json.loads((directory / man_file).read_text(encoding="utf-8"))
                art = directory / man["artifact"]["file"]
                model = load_model(art, expected_sha256=man["artifact"]["sha256"])
                ref = json.loads((directory / ref_file).read_text(encoding="utf-8"))
            except FileNotFoundError as e:
                raise ModelUnavailableError(
                    f"modelo cardíaco {name} indisponível: {Path(e.filename).name} ausente "
                    f"(execute scripts/train_heart_final.py)") from e
            except (ValueError, TypeError) as e:
                raise ModelUnavailableError(f"modelo cardíaco {name} recusado: {e}") from e
            if ref.get("artifact_sha256") != man["artifact"]["sha256"]:
                raise ModelUnavailableError(f"referência do SHAP de {name} é de outro artefato")
            out[name] = (model, ref, man)
        return cls(out)

    @classmethod
    def from_index(cls) -> HeartRiskService:
        """Confere o índice `models/manifest.json` (D6.6) antes de carregar."""
        problems = [p for p in MI.check_index() if p.startswith("cardiaco")]
        if problems:
            raise ModelUnavailableError("; ".join(problems))
        return cls.load()

    @staticmethod
    def choose(inp: HeartInput) -> str:
        return "completo" if inp.ca is not None and inp.thal is not None else "reduzido"

    def predict(self, data: HeartInput | dict) -> HeartResult:
        inp = validate(HeartInput, data)
        name = self.choose(inp)
        model, ref, man = self.models[name]
        X = inp.to_frame()
        try:
            p = float(model.predict_proba(X)[0])
            zone = str(model.predict_zone(X)[0])
        except ValueError as e:  # `_check` do modelo (não deveria passar pelo esquema)
            raise InvalidInputError(str(e)) from e
        phi, base, margin = lr_shap_from_reference(model.pipeline, X[list(model.features)], ref,
                                                   recalibrator=model.recalibrator)
        g = group_by_feature(phi).iloc[0]
        # aditividade: base + Σφ = logit da probabilidade mostrada (Lundberg & Lee 2017)
        if abs(base + g.sum() - _logit(p)) > ADDITIVITY_TOL * max(1.0, abs(margin[0])):
            raise RuntimeError("SHAP não reproduz a probabilidade (aditividade violada)")
        contribs = [Contribution(feature=f, label=FEATURE_LABELS[f],
                                 value=format_value(f, X.at[0, f]), logodds=float(v),
                                 direction="aumenta" if v > 0 else "diminui")
                    for f, v in g.reindex(g.abs().sort_values(ascending=False).index).items()]
        warnings = []
        if name == "reduzido":
            warnings.append(TX.HEART_WARNINGS["reduzido"])
        for f, (lo, hi) in TRAIN_RANGES.items():
            v = float(X.at[0, f])
            if not lo <= v <= hi:
                warnings.append(TX.HEART_WARNINGS["fora_do_treino"].format(
                    nome=FEATURE_LABELS[f], valor=format_value(f, v),
                    lo=format_value(f, lo), hi=format_value(f, hi)))
        if zone == "baixo risco":
            warnings.append(TX.HEART_WARNINGS["baixo_risco"])
        return HeartResult(
            model=name, probability=p, zone=zone, zone_text=TX.HEART_ZONES[zone],
            t_low=float(model.t_low), t_high=float(model.t_high), top3=contribs[:3],
            contributions=contribs, base_logodds=float(base), warnings=warnings,
            explanation_caption=TX.HEART_WARNINGS["contribuicoes"], notes=dict(TX.HEART_NOTES),
            disclaimer=TX.DISCLAIMER, artifact_sha256=man["artifact"]["sha256"])
