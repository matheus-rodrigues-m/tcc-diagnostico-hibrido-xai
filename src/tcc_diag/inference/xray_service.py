"""Serviço do raio-X (etapa 7.1).

Arquivo + idade → módulo pela idade (D5.67) → caminho único de preparo (`vision.prepare`, 6.1) →
conjunto de 3 redes com o ponto de operação congelado (`vision.artifact`, 6.2) → Grad-CAM →
avisos. A margem e a probabilidade são as do artefato (float32, D6.4); o Grad-CAM devolve as
mesmas margens, o que é conferido a cada chamada.

Avisos (decididos nas Fases 5 e 7):
- sempre, por módulo: população validada do pediátrico (D5.73) ou saída "opacidade" do adulto
  (D5.68);
- idade fora da faixa validada do pediátrico (1 a 5 anos) e idade divergente do DICOM;
- desacordo entre as 3 redes (D5.27);
- proporção ou bordas lisas fora da faixa das normais do treino do módulo (D5.38, D7.2).
Grad-CAM (D5.43, D5.69): média das massas das redes com mapa não nulo; se as três forem nulas,
"nenhuma evidência localizada". Legenda fixa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tcc_diag.inference import schemas as SC
from tcc_diag.inference import texts as TX
from tcc_diag.inference.errors import InvalidImageError, ModelUnavailableError
from tcc_diag.inference.schemas import DomainResult, GradCamResult, XrayInput, XrayResult
from tcc_diag.paths import XRAY_MODELS_DIR
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import domain as DM
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import prepare as PR

ADULT_AGE = 18
RADIOGRAPHY = {"CR", "DX", "DR", "RG", "OT", "SC"}  # OT/SC: genéricos, comuns em exportações
CHEST = {"CHEST", "THORAX", "TORAX", "TÓRAX", "LUNG", "PULMAO", "PULMÃO"}
PEDIATRIC_VALIDATED = (1.0, 6.0)  # 1 a 5 anos completos (perfil do Kermany)
# Direção conhecida dos atalhos do Kermany (intervenções das etapas 5.4 e 5.4b; T29, T30):
# True = empurra para "pneumonia". No pediátrico, geometria fora da faixa vira nota de qualidade
# da imagem, com a direção do atalho no texto: na validação o aviso disparou em 22% das pneumonias
# e não marcou casos de maior erro (0,7% × 2,5% sem aviso), então não fica entre os alertas
# (D7.8). No adulto, que nunca viu imagem não quadrada e cuja direção não foi estudada, é alerta.
SHORTCUT_PUSHES_POSITIVE = {"alta": True, "baixa": False, "top": True, "bottom": True,
                            "left": False, "right": False}
MARGIN_TOL = 0.05  # Grad-CAM × artefato; float32 varia até 0,03 entre CPU e GPU (7.1)


def route(age: float) -> str:
    """< 18 anos → pediátrico; ≥ 18 → adulto (D5.67)."""
    return "pediatrico" if age < ADULT_AGE else "adulto"


def fmt_age(age: float) -> str:
    if age < 1:
        return f"{round(age * 12)} meses"
    v = f"{age:.1f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{v} ano" + ("" if v == "1" else "s")


def combine_cams(cams: np.ndarray) -> tuple[np.ndarray | None, int]:
    """Massa média (7 × 7, soma 1) das redes com mapa não nulo e o número de mapas nulos. Mapa nulo
    (todo zero após a ReLU) = nenhuma evidência da classe positiva (mesma regra da 5.5)."""
    cams = np.asarray(cams, np.float64)
    null = cams.reshape(len(cams), -1).max(axis=1) <= 0
    if null.all():
        return None, int(null.sum())
    return G.to_mass(cams[~null]).mean(axis=0), int(null.sum())


def fmt_comparison(percentile: float) -> str:
    """Trecho do aviso de domínio: "todas as radiografias" ou "97,3% das radiografias"."""
    if percentile >= 0.9995:
        return "todas as radiografias"
    return f"{percentile * 100:.1f}".replace(".", ",") + "% das radiografias"


class XRayService:
    def __init__(self, modules: dict[str, AR.XrayModule],
                 domains: dict[str, tuple[DM.DomainDetector, dict]]):
        self.modules = modules
        self.domains = domains

    @classmethod
    def load(cls, device: str | torch.device = "auto",
             root: Path = XRAY_MODELS_DIR) -> XRayService:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        out, dom = {}, {}
        for name in AR.MODULES:
            try:
                out[name] = AR.XrayModule.load(name, device, root=root)
                d = AR.module_dir(name, root)
                dom[name] = (DM.DomainDetector.load(d), DM.read_meta(d))
            except (AR.ArtifactError, DM.DomainError) as e:
                raise ModelUnavailableError(f"módulo de raio-X {name} indisponível: {e}") from e
        return cls(out, dom)

    def domain(self, name: str, x: torch.Tensor) -> DomainResult:
        det, meta = self.domains[name]
        mod = self.modules[name]
        s = float(det.score(det.extract(mod.models, x.unsqueeze(0), mod.device))[0])
        return DomainResult(inside=not bool(det.outside(s)), score=s, threshold=det.threshold,
                            percentile=det.percentile(s), decides=meta["uso"] == "decide")

    def predict(self, source: bytes | Path | str, age: float | dict | XrayInput) -> XrayResult:
        inp = SC.validate(XrayInput, {"age": age} if isinstance(age, (int, float)) else age)
        name = route(inp.age)
        mod = self.modules[name]
        try:
            x, small, info = PR.prepare(source, mod.contrast)
        except PR.InvalidImageError as e:
            raise InvalidImageError(str(e)) from e

        cams, margins = [], []
        for m in mod.models:
            cam, mg = G.gradcam(m, mod.arch, x.unsqueeze(0).to(mod.device))
            cams.append(cam[0])
            margins.append(float(mg[0]))
        check = mod.seed_margins(x)[0]
        if np.abs(check - np.asarray(margins)).max() > MARGIN_TOL:
            raise RuntimeError("Grad-CAM e artefato discordam na margem")
        pred = mod.decide(np.asarray(margins)[None, :])[0]
        mass, n_null = combine_cams(np.stack(cams))

        dom = self.domain(name, x)
        # D7.29: com detector aprovado, fora do domínio → inconclusivo nos dois sentidos.
        # D7.30 (regra pré-registrada da 7.8b, detector reprovado): o detector só aparece nos
        # detalhes, sem alerta; no pediátrico, todo negativo vira inconclusivo. Desde a D7.32 os
        # detectores instalados (segunda rodada, blocos 3 e 4) foram aprovados e decidem; esta
        # regra fica como salvaguarda para um detector com uso "descritivo".
        out_of_domain = dom.decides and not dom.inside
        negative_blocked = name == "pediatrico" and not dom.decides and not pred.positive
        warnings = [TX.XRAY_WARNINGS["populacao_pediatrico" if name == "pediatrico"
                                     else "saida_adulto"]]
        if out_of_domain:
            warnings.insert(0, TX.XRAY_WARNINGS["fora_do_dominio"].format(
                comparacao=fmt_comparison(dom.percentile)))
        lo, hi = PEDIATRIC_VALIDATED
        if name == "pediatrico" and not lo <= inp.age < hi:
            warnings.append(TX.XRAY_WARNINGS["idade_fora_pediatrico"].format(
                idade=fmt_age(inp.age)))
        dicom_age = info.dicom.get("age") if info.dicom else None
        if dicom_age is not None and dicom_age == dicom_age and abs(dicom_age - inp.age) >= 1:
            warnings.append(TX.XRAY_WARNINGS["idade_dicom"].format(
                idade=fmt_age(inp.age), dicom=fmt_age(float(dicom_age))))
        scope = []
        if info.dicom.get("modality") and info.dicom["modality"] not in RADIOGRAPHY:
            scope.append(f"modalidade {info.dicom['modality']}")
        if info.dicom.get("body_part") and info.dicom["body_part"] not in CHEST:
            scope.append(f"região {info.dicom['body_part']}")
        if scope:
            warnings.insert(0, TX.XRAY_WARNINGS["escopo_dicom"].format(o_que=" e ".join(scope)))
        agree = len({mg >= mod.threshold for mg in margins}) == 1
        if not agree:
            warnings.append(TX.XRAY_WARNINGS["desacordo"])
        notes = []
        ranges = mod.manifest["entrada"]["faixas_normais_treino"]
        ood = AR.out_of_range(info.aspect, small, ranges)

        def place(text: str, keys: list[str]) -> None:
            if name == "adulto":
                warnings.append(text)
                return
            aligned = any(SHORTCUT_PUSHES_POSITIVE[k] == pred.positive for k in keys)
            notes.append(text + TX.XRAY_WARNINGS["direcao_a_favor" if aligned
                                                 else "direcao_contra"])

        if ood["proporcao"]:
            place(TX.XRAY_WARNINGS["proporcao"].format(
                valor=f"{info.aspect:.2f}".replace(".", ","),
                lo=f"{ranges['proporcao'][0]:.2f}".replace(".", ","),
                hi=f"{ranges['proporcao'][1]:.2f}".replace(".", ",")), [ood["proporcao"]])
        if ood["bordas"]:
            place(TX.XRAY_WARNINGS["bordas"].format(
                lados=", ".join(TX.BORDER_NAMES[s] for s in ood["bordas"])), ood["bordas"])
        notes.append(TX.XRAY_WARNINGS["calibracao"])

        pos_text, neg_text = TX.XRAY_OUTPUT[name]
        reading = pos_text if pred.positive else neg_text
        output = (TX.XRAY_INCONCLUSIVE if out_of_domain else
                  TX.XRAY_INCONCLUSIVE_NEGATIVE if negative_blocked else reading)
        status = ("inconclusivo" if out_of_domain or negative_blocked else
                  "positivo" if pred.positive else "negativo")
        return XrayResult(
            module=name, status=status, positive=pred.positive, output_text=output,
            network_text=reading, probability=pred.proba, margin=pred.margin,
            seed_margins=list(pred.margins), agreement=agree,
            gradcam=GradCamResult(mass=None if mass is None else mass.tolist(),
                                  null_seeds=n_null, legend=TX.GRADCAM_LEGEND),
            domain=dom, warnings=warnings, notes=notes,
            image_info={"formato": info.fmt, "leitor": info.reader, "altura": info.height,
                        "largura": info.width, "proporcao": info.aspect,
                        "dicom": {k: v for k, v in (info.dicom or {}).items()
                                  if k in ("age", "sex", "view", "photometric", "bits",
                                           "modality", "body_part")}},
            disclaimer=TX.DISCLAIMER, image_256=small)
