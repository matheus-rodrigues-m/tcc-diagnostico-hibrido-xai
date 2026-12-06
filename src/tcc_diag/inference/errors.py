"""Exceções da camada de serviço (etapa 7.1).

A interface trata cada família com uma mensagem própria e nunca trava:
- `InvalidInputError`: valor clínico fora da faixa possível, categoria inexistente, idade ausente;
- `InvalidImageError`: arquivo ilegível, vazio, pequeno demais ou sem conteúdo (de `prepare`);
- `ModelUnavailableError`: artefato ausente ou adulterado (SHA-256 diferente do manifesto).
Todas herdam de `InferenceError`, e as duas primeiras também de `ValueError`.
"""

from __future__ import annotations

from tcc_diag.vision.input_errors import InvalidImageError as _PrepareImageError


class InferenceError(Exception):
    """Base das falhas previstas da camada de serviço (mensagem pronta para o usuário)."""


class InvalidInputError(InferenceError, ValueError):
    """Entrada fora do domínio aceito; `fields` lista os campos com problema."""

    def __init__(self, message: str, fields: list[str] | None = None):
        super().__init__(message)
        self.fields = fields or []


class InvalidImageError(InferenceError, _PrepareImageError):
    """Imagem que não pode ser lida como radiografia."""


class NotChestRadiographError(InvalidImageError):
    """Arquivo legível que não é radiografia de tórax (7.12): o portão ou o cabeçalho DICOM
    recusam a análise antes de qualquer leitura."""


class ModelUnavailableError(InferenceError, RuntimeError):
    """Artefato de modelo ausente, adulterado ou incompatível."""
