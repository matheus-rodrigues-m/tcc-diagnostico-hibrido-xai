"""Erro de entrada de imagem, sem dependências pesadas (etapa 7.6): importado pela camada de
serviço e pela API sem carregar torch/torchvision."""


class InvalidImageError(ValueError):
    """Arquivo que não pode ser lido como radiografia (formato, conteúdo ou tamanho)."""
