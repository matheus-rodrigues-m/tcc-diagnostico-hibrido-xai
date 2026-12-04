"""As três arquiteturas de transfer learning (etapa 5.1).

ResNet-50 (He et al. 2016), DenseNet-121 (Huang et al. 2017) e EfficientNet-B0 (Tan & Le 2019),
com os pesos oficiais do torchvision pré-treinados no ImageNet. A camada de classificação
original (1000 classes) é trocada por uma **cabeça** nova:

    Dropout(p) → Linear(d, 2)

- **Dropout 0,3:** o valor escolhido por Ennab et al. 2025 (p. 5) entre {0,2; 0,3; 0,4}. A
  EfficientNet-B0 já tinha dropout de 0,2 na cabeça; ele é substituído pelo mesmo 0,3, para que
  as três redes tenham a mesma regularização na cabeça.
- **Cabeça inicializada com zeros** (pesos e viés; como no BiT, Kolesnikov et al. 2020): na
  partida, os dois logits são iguais, a probabilidade é exatamente 0,5 e a perda é exatamente
  ln 2 = 0,693. Isso permite verificar a perda inicial, um teste de sanidade do loop, e evita que
  uma cabeça aleatória produza gradientes grandes que deformem o backbone pré-treinado. Zerar a
  última camada não cria simetria a quebrar: o gradiente dos pesos, (p − y)·características,
  varia de imagem para imagem. Uma inicialização "pequena" aleatória, N(0; 0,01²), **não
  basta**: o efeito depende da norma das características que chegam à cabeça (ResNet-50 ≈ 14,
  EfficientNet-B0 ≈ 18, DenseNet-121 ≈ 31), e as probabilidades iniciais variaram de 0,31 a 0,56
  (etapa 5.1, notebook 09 §1).

O resto da rede é o **backbone** (extrator de características). `set_backbone_frozen` congela o
backbone para o estágio 1 (só a cabeça treina) e para a ablação *linear probe* da etapa 5.2.
"""

from __future__ import annotations

import torchvision
from torch import nn

ARCHS: dict[str, tuple] = {
    "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.IMAGENET1K_V2),
    "densenet121": (torchvision.models.densenet121,
                    torchvision.models.DenseNet121_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (torchvision.models.efficientnet_b0,
                        torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}
# Nome do atributo que guarda a camada de classificação em cada arquitetura do torchvision.
HEAD_NAME: dict[str, str] = {"resnet50": "fc", "densenet121": "classifier",
                             "efficientnet_b0": "classifier", "txrv_densenet121": "classifier"}
# DenseNet-121 pré-treinada em radiografias de tórax (TorchXRayVision; Fase 5C.2, opção (a)):
# fica fora de ARCHS porque não vem do torchvision (ver `cxr_pretrained`).
XRAY_PRETRAINED = "txrv_densenet121"
DEFAULT_DROPOUT = 0.3


def make_head(in_features: int, n_classes: int = 2, dropout: float = DEFAULT_DROPOUT
              ) -> nn.Sequential:
    lin = nn.Linear(in_features, n_classes)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return nn.Sequential(nn.Dropout(dropout), lin)


def _in_features(old: nn.Module) -> int:
    if isinstance(old, nn.Linear):
        return old.in_features
    return next(m for m in old.modules() if isinstance(m, nn.Linear)).in_features


def build_model(arch: str, *, pretrained: bool = True, dropout: float = DEFAULT_DROPOUT,
                n_classes: int = 2) -> nn.Module:
    """Rede do torchvision (ou a DenseNet da TorchXRayVision, `XRAY_PRETRAINED`) com a cabeça
    `Dropout → Linear(d, n_classes)`."""
    if arch == XRAY_PRETRAINED:
        from tcc_diag.vision import cxr_pretrained

        return cxr_pretrained.build(pretrained=pretrained, dropout=dropout, n_classes=n_classes)
    if arch not in ARCHS:
        raise ValueError(f"arquitetura desconhecida: {arch} (opções: {sorted(ARCHS)})")
    fn, weights = ARCHS[arch]
    model = fn(weights=weights if pretrained else None)
    name = HEAD_NAME[arch]
    setattr(model, name, make_head(_in_features(getattr(model, name)), n_classes, dropout))
    return model


def split_parameters(model: nn.Module, head_name: str) -> tuple[list, list]:
    """(parâmetros do backbone, parâmetros da cabeça)."""
    head_ids = {id(p) for p in getattr(model, head_name).parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head = [p for p in model.parameters() if id(p) in head_ids]
    return backbone, head


def set_backbone_frozen(model: nn.Module, head_name: str, frozen: bool) -> None:
    backbone, _ = split_parameters(model, head_name)
    for p in backbone:
        p.requires_grad_(not frozen)


def set_train_mode(model: nn.Module, head_name: str, backbone_frozen: bool) -> None:
    """`model.train()`, mas com o backbone congelado em modo de avaliação.

    Congelar os pesos (`requires_grad=False`) **não basta**: em modo de treino, as camadas de
    BatchNorm continuam atualizando a média e a variância acumuladas com os lotes de radiografia,
    e o backbone "congelado" muda mesmo assim. Por isso, com o backbone congelado, só a cabeça
    fica em modo de treino (dropout ativo); o backbone usa as estatísticas do ImageNet.
    """
    model.train()
    if backbone_frozen:
        for name, child in model.named_children():
            if name != head_name:
                child.eval()


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)

