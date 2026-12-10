"""Serviço do raio-X (etapa 7.1).

Arquivo + idade → módulo pela idade (D5.67) → caminho único de preparo (`vision.prepare`, 6.1) →
conjunto de 3 redes com o ponto de operação congelado (`vision.artifact`, 6.2) → Grad-CAM →
avisos. A margem e a probabilidade são as do artefato (float32, D6.4); o Grad-CAM devolve as
mesmas margens, o que é conferido a cada chamada.

Recusas antes de qualquer leitura (7.12, D7.38): DICOM de outra modalidade ou região e imagem
que não parece radiografia de tórax (portão sobre os traços das redes pediátricas) levantam
`NotChestRadiographError`, com o motivo.

Avisos (decididos nas Fases 5 e 7):
- sempre, por módulo: população validada do pediátrico (D5.73) ou saída "opacidade" do adulto
  (D5.68);
- idade fora da faixa validada do pediátrico (1 a 5 anos) e idade divergente do DICOM;
- desacordo entre as 3 redes (D5.27);
- proporção ou bordas lisas fora da faixa das normais do treino do módulo (D5.38, D7.2).
Grad-CAM (D5.43, D5.69): média das massas das redes com mapa não nulo; se as três forem nulas,
"nenhuma evidência localizada". Legenda fixa.

Hospital (7.8c.2, D7.34; perfis da validação local da 7.8c.1 em `models/hospitais/`):
- sem hospital: como antes (limiar e probabilidade do treino do módulo);
- hospital sem perfil para o módulo da idade: como antes, com aviso;
- perfil "serve": limiar local e probabilidade recalibrada σ(a + b·margem); o detector de domínio
  e os demais avisos não mudam; a leitura entra no monitoramento da taxa de positivos;
- perfil "não serve": o modelo não roda e nenhuma leitura é devolvida.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tcc_diag.inference import schemas as SC
from tcc_diag.inference import texts as TX
from tcc_diag.inference.errors import (
    InvalidImageError,
    InvalidInputError,
    ModelUnavailableError,
    NotChestRadiographError,
)
from tcc_diag.inference.schemas import DomainResult, GradCamResult, XrayInput, XrayResult
from tcc_diag.paths import XRAY_MODELS_DIR
from tcc_diag.vision import artifact as AR
from tcc_diag.vision import domain as DM
from tcc_diag.vision import gradcam as G
from tcc_diag.vision import local_validation as LV
from tcc_diag.vision import prepare as PR
from tcc_diag.vision import xray_gate as XG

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


def br(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def site_summary(prof: dict) -> dict:
    """O que a interface mostra de um perfil (só agregados)."""
    r = prof["resumo"]
    return {"id": prof["hospital"], "nome": prof.get("nome", prof["hospital"]),
            "modulo": prof["modulo"], "veredito": prof["veredito"],
            "usar": bool(prof["usar_no_hospital"]), "validado_em": prof["criado_em"][:10],
            "n": r["n"], "positivos": r["positivos"], "auc": r["auc"],
            "sensibilidade": r["sens_validacao_cruzada"],
            "especificidade": r["esp_validacao_cruzada"],
            "sensibilidade_alvo": prof.get("sensibilidade_alvo", LV.SENS_TARGET)}


def fmt_comparison(percentile: float) -> str:
    """Trecho do aviso de domínio: "todas as radiografias" ou "97,3% das radiografias"."""
    if percentile >= 0.9995:
        return "todas as radiografias"
    return f"{percentile * 100:.1f}".replace(".", ",") + "% das radiografias"


class XRayService:
    def __init__(self, modules: dict[str, AR.XrayModule],
                 domains: dict[str, tuple[DM.DomainDetector, dict]],
                 sites: dict[tuple[str, str], dict] | None = None,
                 site_problems: list[dict] | None = None,
                 gate: tuple[dict, float, tuple[int, ...]] | None = None):
        self.modules = modules
        self.domains = domains
        self.gate = gate  # (números, limiar, blocos) do portão "é radiografia?" (7.12)
        self.sites = sites or {}
        self.site_problems = site_problems or []
        self.monitor = LV.AlertMonitor()

    def hospitals(self) -> list[dict]:
        """Hospitais com perfil (um item por hospital, com os módulos validados)."""
        out: dict[str, dict] = {}
        for (site, _), prof in sorted(self.sites.items()):
            h = out.setdefault(site, {"id": site, "nome": prof.get("nome", site), "modulos": []})
            h["modulos"].append(site_summary(prof))
        return list(out.values())

    @classmethod
    def load(cls, device: str | torch.device = "auto", root: Path = XRAY_MODELS_DIR,
             sites_root: Path = LV.SITES_DIR, gate_root: Path = XG.GATE_DIR) -> XRayService:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        out, dom, shas = {}, {}, {}
        for name in AR.MODULES:
            try:
                out[name] = AR.XrayModule.load(name, device, root=root)
                d = AR.module_dir(name, root)
                dom[name] = (DM.DomainDetector.load(d), DM.read_meta(d))
                shas[name] = AR.sha256_file(d / AR.MANIFEST)
            except (AR.ArtifactError, DM.DomainError) as e:
                raise ModelUnavailableError(f"módulo de raio-X {name} indisponível: {e}") from e
        sites, problems = LV.load_profiles(shas, sites_root)
        try:
            arrays, doc = XG.load_gate(shas["pediatrico"], gate_root)
        except (OSError, XG.GateError) as e:
            raise ModelUnavailableError(f"portão de radiografia indisponível: {e}") from e
        return cls(out, dom, sites, problems,
                   (arrays, float(doc["limiar"]), tuple(doc["blocos"])))

    def domain(self, name: str, x: torch.Tensor) -> DomainResult:
        det, meta = self.domains[name]
        mod = self.modules[name]
        s = float(det.score(det.extract(mod.models, x.unsqueeze(0), mod.device))[0])
        return DomainResult(inside=not bool(det.outside(s)), score=s, threshold=det.threshold,
                            percentile=det.percentile(s), decides=meta["uso"] == "decide")

    def radiograph_score(self, x: torch.Tensor) -> float:
        """Probabilidade de ser radiografia, pelo portão (traços das redes pediátricas)."""
        arrays, _, blocks = self.gate
        mod = self.modules["pediatrico"]
        feats = np.concatenate(DM.block_features(mod.models, x.unsqueeze(0), mod.device,
                                                 blocks), axis=1)
        return float(XG.score(arrays, feats)[0])

    def check_radiograph(self, x: torch.Tensor, info) -> float:
        """Recusa (NotChestRadiographError) arquivo que não é radiografia de tórax: primeiro
        pelo cabeçalho DICOM (modalidade, região), depois pelo portão (7.12, D7.38)."""
        dicom = info.dicom or {}
        scope = []
        if dicom.get("modality") and dicom["modality"] not in RADIOGRAPHY:
            scope.append(f"modalidade {dicom['modality']}")
        if dicom.get("body_part") and dicom["body_part"] not in CHEST:
            scope.append(f"região {dicom['body_part']}")
        if scope:
            raise NotChestRadiographError(TX.XRAY_REFUSAL["dicom_fora_do_escopo"].format(
                o_que=" e ".join(scope)))
        if self.gate is None:
            return float("nan")
        s = self.radiograph_score(x)
        if s < self.gate[1]:
            raise NotChestRadiographError(TX.XRAY_REFUSAL["nao_radiografia"])
        return s

    def predict(self, source: bytes | Path | str, age: float | dict | XrayInput,
                site: str | None = None) -> XrayResult:
        inp = SC.validate(XrayInput, {"age": age} if isinstance(age, (int, float)) else age)
        name = route(inp.age)
        mod = self.modules[name]
        if site is not None and site not in {s for s, _ in self.sites}:
            raise InvalidInputError("Hospital sem validação local cadastrada.", ["hospital"])
        prof = self.sites.get((site, name)) if site is not None else None
        try:
            x, small, info = PR.prepare(source, mod.contrast)
        except PR.InvalidImageError as e:
            raise InvalidImageError(str(e)) from e
        gate_score = self.check_radiograph(x, info)
        info_out = {"formato": info.fmt, "leitor": info.reader, "altura": info.height,
                    "largura": info.width, "proporcao": info.aspect,
                    "semelhanca_radiografia": gate_score,
                    "dicom": {k: v for k, v in (info.dicom or {}).items()
                              if k in ("age", "sex", "view", "photometric", "bits",
                                       "modality", "body_part")}}
        if prof is not None and not prof["usar_no_hospital"]:
            return self._blocked(name, prof, small, info_out)

        cams, margins = [], []
        for m in mod.models:
            cam, mg = G.gradcam(m, mod.arch, x.unsqueeze(0).to(mod.device))
            cams.append(cam[0])
            margins.append(float(mg[0]))
        check = mod.seed_margins(x)[0]
        if np.abs(check - np.asarray(margins)).max() > MARGIN_TOL:
            raise RuntimeError("Grad-CAM e artefato discordam na margem")
        pred = mod.decide(np.asarray(margins)[None, :])[0]
        thr, proba = mod.threshold, pred.proba
        site_info = None
        if prof is not None:  # perfil "serve": limiar e probabilidade locais (D7.34)
            thr = float(prof["limiar_local"])
            a, b = prof["recalibracao"]["a"], prof["recalibracao"]["b"]
            proba = float(AR.sigmoid(a + b * pred.margin))
        positive = bool(pred.margin >= thr)
        if site is not None:
            site_info = {"id": site, "nome": prof.get("nome", site) if prof else
                         self._site_name(site), "perfil_usado": prof is not None}
        mass, n_null = combine_cams(np.stack(cams))

        dom = self.domain(name, x)
        # D7.29: com detector aprovado, fora do domínio → inconclusivo nos dois sentidos.
        # D7.30 (regra pré-registrada da 7.8b, detector reprovado): o detector só aparece nos
        # detalhes, sem alerta; no pediátrico, todo negativo vira inconclusivo. Desde a D7.32 os
        # detectores instalados (segunda rodada, blocos 3 e 4) foram aprovados e decidem; esta
        # regra fica como salvaguarda para um detector com uso "descritivo".
        out_of_domain = dom.decides and not dom.inside
        negative_blocked = name == "pediatrico" and not dom.decides and not positive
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
        # D7.39: no limiar do módulo, onde o erro de 47% × 9% foi medido, mesmo com hospital
        agree = len({mg >= mod.threshold for mg in margins}) == 1
        if not agree:
            warnings.append(TX.XRAY_WARNINGS["desacordo"]
                            + (TX.XRAY_DISAGREEMENT_AT_SITE if prof is not None else ""))
        if site is not None and prof is None:
            warnings.append(TX.XRAY_WARNINGS["sem_validacao_local"].format(
                hospital=site_info["nome"], modulo=name))
        if prof is not None:
            rate = prof["monitoramento"]["taxa_esperada_de_alertas"]
            mon = self.monitor.add((site, name), positive, rate)
            site_info["monitoramento"] = mon
            site_info["resumo"] = site_summary(prof)
            if mon["alerta"]:
                last = mon["ultima_janela"]
                warnings.append(TX.XRAY_WARNINGS["monitoramento"].format(
                    janela=last["janela"], hospital=site_info["nome"],
                    positivos=last["positivos"], lo=last["esperado"][0], hi=last["esperado"][1]))
        notes = []
        ranges = mod.manifest["entrada"]["faixas_normais_treino"]
        ood = AR.out_of_range(info.aspect, small, ranges)

        def place(text: str, keys: list[str]) -> None:
            if name == "adulto":
                warnings.append(text)
                return
            aligned = any(SHORTCUT_PUSHES_POSITIVE[k] == positive for k in keys)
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
        if prof is None:
            notes.append(TX.XRAY_WARNINGS["calibracao"])
        else:
            r = site_summary(prof)
            notes.append(TX.XRAY_WARNINGS["limiar_local"].format(
                hospital=r["nome"], data="/".join(reversed(r["validado_em"].split("-"))),
                auc=br(r["auc"]),
                sens=br(r["sensibilidade"], 2), esp=br(r["especificidade"], 2),
                meta=br(r["sensibilidade_alvo"], 2)))

        pos_text, neg_text = TX.XRAY_OUTPUT[name]
        reading = pos_text if positive else neg_text
        output = (TX.XRAY_INCONCLUSIVE if out_of_domain else
                  TX.XRAY_INCONCLUSIVE_NEGATIVE if negative_blocked else reading)
        status = ("inconclusivo" if out_of_domain or negative_blocked else
                  "positivo" if positive else "negativo")
        p_thr = (float(AR.sigmoid(thr / mod.T)) if prof is None else  # 0,5 no limiar do treino
                 float(AR.sigmoid(prof["recalibracao"]["a"] + prof["recalibracao"]["b"] * thr)))
        return XrayResult(
            module=name, status=status, positive=positive, output_text=output,
            network_text=reading, probability=proba, margin=pred.margin,
            seed_margins=list(pred.margins), agreement=agree,
            gradcam=GradCamResult(mass=None if mass is None else mass.tolist(),
                                  null_seeds=n_null, legend=TX.GRADCAM_LEGEND),
            domain=dom, warnings=warnings, notes=notes, image_info=info_out,
            disclaimer=TX.DISCLAIMER, image_256=small, threshold=thr,
            module_threshold=mod.threshold, probability_threshold=p_thr, site=site_info)

    def _site_name(self, site: str) -> str:
        return next((p.get("nome", site) for (s, _), p in self.sites.items() if s == site), site)

    def _blocked(self, name: str, prof: dict, small: np.ndarray, info_out: dict) -> XrayResult:
        """Perfil "não serve" (D7.34): nada do modelo é calculado nem devolvido."""
        r = site_summary(prof)
        warn = TX.XRAY_WARNINGS["hospital_nao_usar"].format(
            hospital=r["nome"], auc=br(r["auc"]), sens=br(r["sensibilidade"], 2),
            esp=br(r["especificidade"], 2))
        return XrayResult(
            module=name, status="nao_usar", positive=None, output_text=TX.XRAY_SITE_BLOCKED,
            network_text="", probability=None, margin=None, seed_margins=[], agreement=None,
            gradcam=GradCamResult(mass=None, null_seeds=0, legend=TX.GRADCAM_LEGEND),
            domain=None, warnings=[warn], notes=[], image_info=info_out,
            disclaimer=TX.DISCLAIMER, image_256=small, threshold=None,
            probability_threshold=None,
            site={"id": r["id"], "nome": r["nome"], "perfil_usado": True, "resumo": r})
