"""Fase 5C.2: escolha do modelo pediátrico que generaliza para um hospital novo.

**Pergunta.** Qual receita de treino dá o modelo que funciona melhor num hospital que **não**
entrou no treino? A resposta final virá da terceira base (BRAX ou a alternativa pré-registrada
na 5C.1c). Aqui a escolha é feita só com os dois hospitais de desenvolvimento.

**Avaliação deixando um hospital de fora** (Gulrajani & Lopez-Paz 2021: o método de escolha do
modelo faz parte do algoritmo e precisa ser declarado; com dois hospitais, deixar um de fora é
treinar num e medir no outro):

| sentido | treino | parada antecipada | medida (o hospital de fora) |
|---|---|---|---|
| K→V | `coorte_54c` (Kermany, 4.719) | validação do Kermany (825) | validação do VinDr (863) |
| V→K | treino do VinDr (5.187) | validação do VinDr (863) | validação do Kermany (825) |

Nenhum conjunto de teste é lido: o teste do VinDr já foi lido na 5.9d e na 5.9e (daqui em
diante, só descritivo) e a metade B do Kermany fica para a 5C.3. A pontuação de um candidato é
a **média das duas AUCs** (cada uma, a média das sementes), e a escolha segue a regra de 1
erro-padrão a favor do mais simples (Kuhn & Johnson 2013, p. 75), com o EP do melhor estimado
por *bootstrap* estratificado das duas validações, reamostradas de forma independente.

**Etapas, uma por gate** (cada uma parte do vencedor da anterior):
- 5C.2b rede: (Z) TorchXRayVision sem treino; (L) sonda linear nos traços da TorchXRayVision;
  (R) EfficientNet-B0 do ImageNet com ajuste fino (a receita atual; já treinada: `coorte_54c` e
  o braço `vindr` da 5.9e); (F) TorchXRayVision com ajuste fino. Ordem de simplicidade
  Z < L < R < F;
- 5C.2c recorte do campo pulmonar (opção 2 da D5.75), se a segmentação passar no controle de
  qualidade pré-registrado nos dois hospitais;
- 5C.2d aumentação que imita outros aparelhos (só se o vencedor for treinável);
- 5C.2e receita vencedora treinada com Kermany + VinDr (opção d); limiar escolhido na validação.
"""

from __future__ import annotations

import pandas as pd

from tcc_diag.paths import METRICS_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import vindr_adapt as VA

DIRECTIONS: tuple[str, ...] = ("K→V", "V→K")
CANDIDATES_NET: tuple[str, ...] = ("Z", "L", "R", "F")  # do mais simples para o mais complexo
CRITERIA_FILE = METRICS_DIR / "5c2_criterios.json"
EXPECTED_SIZES = {"k_treino": 4719, "k_validacao": 825, "v_treino": 5187, "v_validacao": 863}

CRITERIA = {
    "etapa": "5C.2",
    "pergunta": "qual receita de treino generaliza melhor para um hospital que não entrou no "
                "treino (escolha só com Kermany e VinDr; teste final na terceira base)",
    "avaliacao": {
        "K→V": "treino = treino do coorte_54c (4.719); parada = validação do Kermany (825); "
               "medida = validação do VinDr (863)",
        "V→K": "treino = treino do VinDr (5.187); parada = validação do VinDr (863); medida = "
               "validação do Kermany (825)",
        "conjuntos_de_teste": "nenhum: o teste do VinDr (lido na 5.9d e na 5.9e) é só "
                              "descritivo; a metade B do Kermany fica para a 5C.3",
    },
    "pontuacao": "média das duas AUCs fora do hospital de treino; em cada sentido, AUC média "
                 "das 3 sementes (42, 43, 44); candidatos sem treino têm uma só leitura",
    "escolha": "regra de 1 EP a favor do mais simples; EP do melhor por bootstrap estratificado "
               "(2.000 reamostragens) das duas validações, reamostradas de forma independente",
    "etapas": {
        "5C.2b": {
            "Z": "TorchXRayVision densenet121-res224-all sem treino; margem = logit bruto de "
                 "'Pneumonia'",
            "L": "sonda linear: regressão logística L2 nos 1.024 traços da TorchXRayVision "
                 "(entrada padronizada), C por validação cruzada estratificada de 5 folds no "
                 "treino do hospital de origem (AUC)",
            "R": "EfficientNet-B0 do ImageNet, ajuste fino com o protocolo da 5.3 e a "
                 "aumentação da 5.4c (receita atual; modelos já treinados reaproveitados)",
            "F": "TorchXRayVision com a cabeça do projeto e ajuste fino completo, mesmo "
                 "protocolo e aumentação de R",
            "ordem": "Z < L < R < F",
        },
        "5C.2c": "recorte do campo pulmonar (segmentação PSPNet da TorchXRayVision) aplicado ao "
                 "vencedor; só entra se a máscara for plausível em ≥ 95% das imagens de treino de "
                 "cada hospital (dois pulmões, área entre 10% e 70% da imagem); sem recorte < "
                 "com recorte",
        "5C.2d": "aumentação que imita outros aparelhos (gama, contraste, ruído, nitidez ou "
                 "borramento, enquadramento) aplicada ao vencedor, se ele for treinável; sem < "
                 "com",
        "5C.2e": "receita vencedora treinada com Kermany + VinDr (treinos somados; parada na "
                 "soma das validações); limiar = o menor entre os dois limiares que dão "
                 "sensibilidade ≥ 0,90 em cada validação; se a receita for R sem recorte nem "
                 "aumentação nova, o modelo é o kermany_vindr da 5.9e (sem novo treino)",
    },
    "contaminacao": "pesos da TorchXRayVision 'all' treinados com NIH, PadChest, CheXpert, "
                    "MIMIC-CXR, NIH revisado pelo Google, OpenI e RSNA; nenhum é Kermany nem "
                    "VinDr-PCXR; resnet50-res512-all excluído (inclui VinDr-CXR)",
    "pausas": "~10 min entre treinos pesados na GPU",
}


def loho_sets() -> dict[str, pd.DataFrame]:
    """Os quatro conjuntos da avaliação deixando um hospital de fora (cache_path, y, aspect,
    image_id, origem). Nenhum conjunto de teste entra aqui."""
    K = A.ab_table()
    kset = lambda df: pd.DataFrame({  # noqa: E731
        "cache_path": df["cache_path"].to_numpy(), "y": df["y"].astype(int).to_numpy(),
        "aspect": df["aspect"].to_numpy(), "image_id": df["relpath"].to_numpy(),
        "origem": "kermany"})
    V = VA.vindr_parts()
    return {"k_treino": kset(K[K[A.SPLIT_COL] == "train"]),
            "k_validacao": kset(K[K[A.SPLIT_COL] == "val"]),
            "v_treino": V["train"], "v_validacao": V["val"]}


def direction_sets(sets: dict[str, pd.DataFrame], direction: str) -> dict[str, pd.DataFrame]:
    """treino, parada (validação do hospital de origem) e medida (validação do outro)."""
    if direction == "K→V":
        return {"treino": sets["k_treino"], "parada": sets["k_validacao"],
                "medida": sets["v_validacao"]}
    if direction == "V→K":
        return {"treino": sets["v_treino"], "parada": sets["v_validacao"],
                "medida": sets["k_validacao"]}
    raise ValueError(f"sentido desconhecido: {direction}")
