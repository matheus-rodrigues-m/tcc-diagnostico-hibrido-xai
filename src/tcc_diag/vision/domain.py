"""Domínio de aplicabilidade dos módulos de raio-X (etapa 7.8b).

Por que existe: no teste externo do VinDr-PCXR (5.9d) o módulo pediátrico deixou passar 91% das
pneumonias, e nada na resposta mostrava que aquela radiografia era diferente das do treino. Kuhn &
Johnson (2013, §20.5, pp. 535–538) chamam de *domínio de aplicabilidade* a região dos dados em que
o modelo tem a confiabilidade medida no teste; fora dela, a previsão é uma extrapolação e "pode
não ser confiável". O primeiro recurso é conhecer de onde vêm os dados; em alta dimensão, medir a
semelhança da amostra nova com o treino.

Medida (Lee et al. 2018, *A simple unified framework for detecting out-of-distribution samples
and adversarial attacks*, NeurIPS): distância de Mahalanobis nas **características da penúltima
camada** de cada rede (saída do *global average pooling*, 1.280 valores na EfficientNet-B0, que a
cabeça linear transforma na margem):

    d_k(x) = min_c sqrt((f_k(x) − μ_kc)ᵀ Σ_k⁻¹ (f_k(x) − μ_kc))     (c ∈ {normal, positiva})

com médias por classe e uma covariância comum estimadas no **treino do módulo**; a covariância usa
o encolhimento de Ledoit & Wolf (2004), estável com 1.280 dimensões e poucos milhares de imagens.
As 3 redes do conjunto entram com o mesmo peso: cada distância é dividida pela sua mediana na
validação e o escore é a média das três. O limiar é o percentil 95 do escore na **validação** do
módulo (imagens do mesmo hospital que a rede não usou para aprender): por construção, cerca de 5%
das radiografias do próprio domínio ficam acima dele. Nenhum dado externo entra no ajuste.

Artefato (`models/xray/<módulo>/`): `dominio.npz` (médias, matrizes de precisão, medianas e os
escores da validação; fora do git, como os pesos) e `dominio.json` (SHA-256 do `.npz`, limiar,
regra e resultados; versionado). `DomainDetector.load` confere o SHA-256.

Segunda rodada (D7.31): a primeira rodada foi reprovada, porque a última camada apaga a diferença
entre hospitais. A análise exploratória mostrou o sinal nos blocos intermediários; o detector da
segunda rodada usa a média por canal da saída dos blocos `features[3]` e `features[4]` de cada rede
(`blocks=(3, 4)`), com uma média única por bloco, e foi pré-registrado em `CRITERIA_R2` antes de
ler as imagens de confirmação. O mesmo `DomainDetector` atende às duas representações.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tcc_diag.paths import METRICS_DIR

NPZ = "dominio.npz"
JSON = "dominio.json"
VAL_QUANTILE = 0.95
CRITERIA_FILE: Path = METRICS_DIR / "78b_criterios_dominio.json"
SUMMARY: Path = METRICS_DIR / "78b_dominio_resumo.json"

LIMITS = {"P1_dentro_max": 0.10, "P2_fora_min": 0.80, "P2_auc_min": 0.90, "P3_fn_min": 0.80,
          "A1_dentro_max": 0.10, "A2_criancas_min": 0.80}

CRITERIA = {
    "etapa": "7.8b",
    "pergunta": "um detector de imagem fora do domínio do treino reconhece as radiografias de "
                "outro hospital, em que o módulo pediátrico falhou (5.9d), sem marcar muitas do "
                "próprio domínio?",
    "metodo": "distância de Mahalanobis (Lee et al. 2018) nas características da penúltima "
              "camada (pooling global, 1.280) de cada uma das 3 redes; médias por classe e "
              "covariância comum com encolhimento de Ledoit-Wolf, estimadas no treino do "
              "módulo; distância de cada rede dividida pela sua mediana na validação; escore = "
              "média das 3; float32; mesma entrada da ferramenta (cache 256 px -> 224)",
    "limiar": "percentil 95 do escore na validação do módulo (fixado antes de qualquer dado "
              "externo); fora do domínio = escore > limiar",
    "dados": {
        "pediatrico": "ajuste: treino do coorte_54c (Kermany, 4.719); limiar: validação (825); "
                      "dentro do domínio: Kermany metade B (312); fora do domínio: treino + "
                      "validação do VinDr-PCXR na população da tarefa (6.050 imagens que o "
                      "módulo nunca viu; 920 pneumonias)",
        "adulto": "ajuste: treino do módulo adulto (RSNA v2, 3.420); limiar: validação (560); "
                  "dentro do domínio: teste_novo do RSNA (3.000 imagens, todos os rótulos); "
                  "fora do domínio: Kermany metade B (crianças, 312)",
    },
    "criterios": {
        "P1": "pediátrico: fração marcada no Kermany B <= 0,10 (custo no próprio domínio)",
        "P2": "pediátrico: fração marcada no VinDr >= 0,80 e AUC do escore (Kermany B x "
              "VinDr) >= 0,90",
        "P3": "pediátrico: entre as pneumonias do VinDr que o módulo chama de negativas, "
              "fração marcada >= 0,80 (o falso negativo vira 'inconclusivo')",
        "A1": "adulto: fração marcada no teste_novo do RSNA <= 0,10",
        "A2": "adulto: fração marcada nas crianças do Kermany B >= 0,80 (conferência mínima: "
              "não há radiografia adulta de outro hospital no projeto)",
    },
    "consequencias": {
        "aprovado": "o detector entra no módulo: imagem fora do domínio -> resultado "
                    "'inconclusivo' (nos dois sentidos), com a leitura da rede mostrada como "
                    "informação secundária e não validada, e um alerta",
        "pediatrico_reprovado": "o detector fica só descritivo e todo resultado negativo do "
                                "pediátrico passa a ser apresentado como inconclusivo para "
                                "descartar pneumonia",
        "adulto_reprovado": "o detector fica só descritivo no adulto",
    },
    "descritivo": "frações marcadas por rótulo; VinDr teste (1.073, já lido na 5.9d e na 5.9e: "
                  "só descritivo); VinDr no módulo adulto; falsos negativos que restam dentro "
                  "do domínio; percentis; casos de casos_teste/. Escores por imagem do VinDr "
                  "fora do git (termo de uso)",
    "limites": LIMITS,
}

# ------------------------------------------------------------------ segunda rodada (D7.31)

BLOCKS_R2 = (3, 4)
CRITERIA_FILE_R2: Path = METRICS_DIR / "78b_criterios_dominio_r2.json"
SUMMARY_R2: Path = METRICS_DIR / "78b_dominio_r2_resumo.json"
LIMITS_R2 = {**LIMITS, "P4_adultos_min": 0.80}

CRITERIA_R2 = {
    "etapa": "7.8b, segunda rodada",
    "origem": "a primeira rodada (penúltima camada; 78b_criterios_dominio.json) foi reprovada. "
              "A análise exploratória (78b_dominio_exploratorio.json), feita com o treino e a "
              "validação do VinDr-PCXR e só a rede da semente 42, mostrou que os blocos "
              "intermediários features[3] e features[4] da EfficientNet-B0 separam os hospitais "
              "(AUC 0,98). Como essa escolha olhou o treino e a validação do VinDr, eles passam a "
              "ser só descritivos; a confirmação usa imagens que não entraram na escolha (D7.31)",
    "pergunta": "o detector nos blocos intermediários, escolhido na análise exploratória, "
                "reconhece radiografias de hospitais que não entraram na escolha, sem marcar "
                "muitas do próprio domínio?",
    "metodo": "distância de Mahalanobis (Lee et al. 2018) na média por canal (pooling global) "
              "da saída dos blocos features[3] (40 canais) e features[4] (80 canais) de cada uma "
              "das 3 redes do módulo; uma média única e uma covariância com encolhimento de "
              "Ledoit-Wolf por bloco e por rede, estimadas no treino do módulo; cada uma das 6 "
              "distâncias dividida pela sua mediana na validação; escore = média das 6; float32; "
              "mesma entrada da ferramenta (cache 256 px -> 224)",
    "limiar": CRITERIA["limiar"],
    "dados": {
        "pediatrico": "ajuste: treino do coorte_54c (Kermany, 4.719); limiar: validação (825); "
                      "dentro do domínio: Kermany metade B (312); fora do domínio, confirmação: "
                      "teste do VinDr-PCXR na população da tarefa (1.073 imagens; 170 "
                      "pneumonias; nunca usado para escolher o detector) e teste_novo do RSNA "
                      "(3.000 radiografias de adultos, outro país e outros hospitais)",
        "adulto": "ajuste: treino do módulo adulto (RSNA v2, 3.420); limiar: validação (560); "
                  "dentro do domínio: teste_novo do RSNA (3.000); fora do domínio: Kermany "
                  "metade B (crianças, 312). A representação foi escolhida no pediátrico, sem "
                  "olhar dados do módulo adulto",
    },
    "criterios": {
        "P1": "pediátrico: fração marcada no Kermany B <= 0,10 (custo no próprio domínio)",
        "P2": "pediátrico: fração marcada no teste do VinDr >= 0,80 e AUC do escore (Kermany B "
              "x teste do VinDr) >= 0,90",
        "P3": "pediátrico: entre as pneumonias do teste do VinDr que o módulo chama de "
              "negativas, fração marcada >= 0,80 (o falso negativo vira 'inconclusivo')",
        "P4": "pediátrico: fração marcada no teste_novo do RSNA (adultos) >= 0,80",
        "A1": "adulto: fração marcada no teste_novo do RSNA <= 0,10",
        "A2": "adulto: fração marcada nas crianças do Kermany B >= 0,80",
    },
    "consequencias": {
        "pediatrico_aprovado": "o detector substitui o da primeira rodada e decide: fora do "
                               "domínio -> 'inconclusivo' nos dois sentidos, com alerta (D7.29); "
                               "dentro do domínio a regra D7.30 deixa de valer e o negativo volta "
                               "a ser mostrado como negativo, com o alerta de escopo",
        "pediatrico_reprovado": "nada muda na ferramenta: a regra D7.30 continua (todo negativo "
                                "do pediátrico é inconclusivo) e o detector da primeira rodada "
                                "continua só descritivo; o da segunda rodada não é instalado",
        "adulto_aprovado": "o detector substitui o da primeira rodada e decide: fora do domínio "
                           "-> 'inconclusivo' nos dois sentidos, com alerta",
        "adulto_reprovado": "nada muda: o detector da primeira rodada continua só descritivo",
    },
    "descritivo": "frações marcadas por rótulo; treino + validação do VinDr (usados na escolha: "
                  "só descritivos); VinDr no módulo adulto; falsos negativos que restam dentro "
                  "do domínio; casos de casos_teste/. Escores por imagem do VinDr fora do git "
                  "(termo de uso)",
    "limites": LIMITS_R2,
}


# ------------------------------------------------------------------ características


@torch.inference_mode()
def penultimate(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Entrada da cabeça linear da EfficientNet-B0 (torchvision): pooling global das
    características, (n, 1280). `model.classifier(penultimate(m, x)) == m(x)` em modo eval."""
    return torch.flatten(model.avgpool(model.features(x)), 1)


@torch.inference_mode()
def features(models: Sequence[nn.Module], x: torch.Tensor, device: torch.device | str,
             batch: int = 64) -> list[np.ndarray]:
    """Características (n × 1280) de cada rede, em float32."""
    device = torch.device(device)
    out = []
    for m in models:
        parts = [penultimate(m, x[i:i + batch].to(device, torch.float32)).float().cpu().numpy()
                 for i in range(0, len(x), batch)]
        out.append(np.concatenate(parts).astype(np.float32))
    return out


@torch.inference_mode()
def pooled_blocks(model: nn.Module, x: torch.Tensor, blocks: Sequence[int],
                  with_logits: bool = False) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """Média por canal da saída dos blocos `model.features[k]` (k em `blocks`), na ordem de
    `blocks`. Sem `with_logits`, a passagem para no último bloco pedido; com ele, segue até a
    cabeça e devolve também os logits (iguais a `model(x)` em modo eval)."""
    blocks = list(blocks)
    last = len(model.features) - 1 if with_logits else max(blocks)
    got, h = {}, x
    for k in range(last + 1):
        h = model.features[k](h)
        if k in blocks:
            got[k] = h.mean(dim=(2, 3))
    logits = model.classifier(torch.flatten(model.avgpool(h), 1)) if with_logits else None
    return [got[k] for k in blocks], logits


@torch.inference_mode()
def block_features(models: Sequence[nn.Module], x: torch.Tensor, device: torch.device | str,
                   blocks: Sequence[int], batch: int = 64) -> list[np.ndarray]:
    """Características por termo, na ordem (rede 0, bloco b0), (rede 0, bloco b1), (rede 1, …)."""
    device = torch.device(device)
    out = []
    for m in models:
        parts = [pooled_blocks(m, x[i:i + batch].to(device, torch.float32), blocks)[0]
                 for i in range(0, len(x), batch)]
        for j in range(len(blocks)):
            out.append(np.concatenate([p[j].float().cpu().numpy() for p in parts])
                       .astype(np.float32))
    return out


# ------------------------------------------------------------------ Mahalanobis


def fit_gaussian(f: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Médias por classe (C × D) e precisão (D × D) da covariância comum (centrada em cada
    classe) com encolhimento de Ledoit-Wolf."""
    from sklearn.covariance import LedoitWolf

    f = np.asarray(f, np.float64)
    y = np.asarray(y)
    classes = np.unique(y)
    means = np.stack([f[y == c].mean(axis=0) for c in classes])
    centered = f - means[np.searchsorted(classes, y)]
    lw = LedoitWolf(assume_centered=True).fit(centered)
    return means, np.linalg.inv(lw.covariance_)


def mahalanobis(f: np.ndarray, means: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Menor distância de Mahalanobis às médias das classes, (n,)."""
    f = np.asarray(f, np.float64)
    d2 = []
    for mu in means:
        z = f - mu
        d2.append(np.einsum("ij,jk,ik->i", z, precision, z))
    return np.sqrt(np.maximum(np.min(np.stack(d2), axis=0), 0.0))


# ------------------------------------------------------------------ detector


class DomainError(RuntimeError):
    """Detector ausente, adulterado ou incompatível."""


@dataclass
class DomainDetector:
    """Um termo por representação: na primeira rodada, um por rede (penúltima camada); na
    segunda, um por rede e por bloco (`blocks`)."""

    means: list[np.ndarray]        # por termo: (C, D)
    precisions: list[np.ndarray]   # por termo: (D, D)
    scales: np.ndarray             # mediana da distância de cada termo na validação
    val_scores: np.ndarray         # escores da validação, ordenados
    threshold: float
    blocks: tuple[int, ...] = ()   # vazio = penúltima camada

    @classmethod
    def fit(cls, train_feats: Sequence[np.ndarray], y_train: np.ndarray | None,
            val_feats: Sequence[np.ndarray], quantile: float = VAL_QUANTILE,
            blocks: Sequence[int] = ()) -> DomainDetector:
        """`y_train=None`: uma média única por termo (segunda rodada)."""
        y = (np.zeros(len(train_feats[0]), int) if y_train is None else y_train)
        means, precs = zip(*(fit_gaussian(f, y) for f in train_feats), strict=True)
        raw = [mahalanobis(f, m, p) for f, m, p in zip(val_feats, means, precs, strict=True)]
        scales = np.array([np.median(d) for d in raw])
        val = np.mean([d / s for d, s in zip(raw, scales, strict=True)], axis=0)
        return cls(list(means), list(precs), scales, np.sort(val),
                   float(np.quantile(val, quantile)), tuple(int(b) for b in blocks))

    def extract(self, models: Sequence[nn.Module], x: torch.Tensor,
                device: torch.device | str) -> list[np.ndarray]:
        """Características que este detector usa, na ordem dos termos."""
        if self.blocks:
            return block_features(models, x, device, self.blocks)
        return features(models, x, device)

    def score(self, feats: Sequence[np.ndarray]) -> np.ndarray:
        if len(feats) != len(self.means):
            raise DomainError(f"{len(feats)} termos; o detector tem {len(self.means)}")
        return np.mean([mahalanobis(f, m, p) / s for f, m, p, s in
                        zip(feats, self.means, self.precisions, self.scales, strict=True)],
                       axis=0)

    def outside(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores) > self.threshold

    def percentile(self, score: float) -> float:
        """Fração das radiografias da validação com escore menor ou igual (0–1)."""
        return float(np.searchsorted(self.val_scores, score, side="right") / len(self.val_scores))

    # ---------------------------------------------------------------- arquivo

    def save(self, directory: Path) -> str:
        from tcc_diag.vision.artifact import sha256_file

        p = Path(directory) / NPZ
        p.parent.mkdir(parents=True, exist_ok=True)
        terms = {}
        for k, (mu, pr) in enumerate(zip(self.means, self.precisions, strict=True)):
            terms[f"means_{k}"] = mu.astype(np.float32)        # termos podem ter D diferentes
            terms[f"precisions_{k}"] = pr.astype(np.float32)
        np.savez(p, n_terms=np.int64(len(self.means)), blocks=np.asarray(self.blocks, np.int64),
                 scales=self.scales.astype(np.float64), val_scores=self.val_scores,
                 threshold=np.float64(self.threshold), **terms)
        return sha256_file(p)

    @classmethod
    def load(cls, directory: Path) -> DomainDetector:
        from tcc_diag.vision.artifact import sha256_file

        d = Path(directory)
        meta_p, npz_p = d / JSON, d / NPZ
        if not meta_p.is_file() or not npz_p.is_file():
            raise DomainError(f"detector de domínio ausente em {d} "
                              "(execute scripts/run_domain_78b.py)")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(npz_p) != meta["arquivo"]["sha256"]:
            raise DomainError(f"SHA-256 de {NPZ} diferente de {JSON}")
        z = np.load(npz_p)
        if "means" in z.files:  # formato da primeira rodada: termos empilhados, sem blocos
            means, precs, blocks = list(z["means"]), list(z["precisions"]), ()
        else:
            n = int(z["n_terms"])
            means = [z[f"means_{k}"] for k in range(n)]
            precs = [z[f"precisions_{k}"] for k in range(n)]
            blocks = tuple(int(b) for b in z["blocks"])
        det = cls([m.astype(np.float64) for m in means], [p.astype(np.float64) for p in precs],
                  z["scales"], z["val_scores"], float(z["threshold"]), blocks)
        if abs(det.threshold - meta["limiar"]) > 1e-9:
            raise DomainError("limiar do .npz diferente do registrado")
        return det


def read_meta(directory: Path) -> dict:
    return json.loads((Path(directory) / JSON).read_text(encoding="utf-8"))


def manifest_entry(meta: dict) -> dict:
    """Resumo do detector que vai para o manifesto do módulo (e daí para o *model card*)."""
    out = {k: meta[k] for k in ("metodo", "regra_limiar", "limiar", "veredito", "uso",
                                "resultados", "criterios", "arquivo")}
    out.update({k: meta[k] for k in ("rodada", "blocos") if k in meta})
    return out


def attach_to_module(name: str) -> dict:
    """Grava o resumo do detector no manifesto do módulo, regenera o *model card* e o índice
    dos modelos. Os demais campos do manifesto não mudam."""
    from tcc_diag import model_index as MI
    from tcc_diag.vision import artifact as AR
    from tcc_diag.vision import model_card as MC

    d = AR.module_dir(name)
    man = AR.read_manifest(d)
    man["dominio"] = manifest_entry(read_meta(d))
    (d / AR.MANIFEST).write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    (d / AR.CARD).write_text(MC.render(man), encoding="utf-8")
    MI.write_index()
    return man
