"""Caminho único de uma radiografia até a entrada do modelo (etapa 6.1).

Por que existe: na Fase 5, o pré-processamento estava espalhado entre os scripts de cache
(`build_xray_cache.py`, `ingest_rsna_nih.py`, `run_vindr_59*.py`) e o `XrayDataset`. A interface
(Fase 7) precisa repetir **exatamente** o caminho do treino; código duplicado entre treino e uso é
o *glue code* / *pipeline jungle* de Sculley et al. (2015, p. 5) e leva a diferenças silenciosas
entre o que o modelo viu no treino e o que recebe em uso. Os testes de paridade
(`tests/test_vision_prepare.py`) conferem, bit a bit, este caminho contra o cache e o dataset.

Caminho (o mesmo do treino e da avaliação):
1. **Leitura em tons de cinza (uint8 2D)** — `read_image`:
   - JPEG/PNG/…: `io.read_kermany` (PIL "L", orientação EXIF aplicada), como no Kermany;
   - DICOM com até 8 bits: `io.read_rsna` (inverte MONOCHROME1), como no RSNA (módulo adulto);
   - DICOM com mais de 8 bits: LUT de modalidade + janela pelos percentis 0,5–99,5 + inversão das
     MONOCHROME1 (`vindr.read_vindr`, janela principal da 5.9d). Regra D6.1.
2. **Cache 256 px** — `preprocess.resize_square` (área), como no cache da 4.3.
3. **Tensor de avaliação** — contraste do protocolo vencedor (5.2) → [0, 1] → redimensionamento
   para 224 (`data.eval_transform`) → 3 canais normalizados pelo ImageNet (`data.to_model_input`).
"""

from __future__ import annotations

import io as _io
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from tcc_diag.vision import data as D
from tcc_diag.vision import io as V
from tcc_diag.vision.preprocess import CONTRAST_MODES, apply_contrast, resize_square

DICOM_MAGIC_OFFSET = 128
MIN_SIDE = 64  # imagens menores que isto não são radiografias utilizáveis


class InvalidImageError(ValueError):
    """Arquivo que não pode ser lido como radiografia (formato, conteúdo ou tamanho)."""


@dataclass
class ImageInfo:
    """Metadados da leitura, usados pela interface (roteamento e avisos)."""

    fmt: str  # "imagem" ou "dicom"
    reader: str  # "pil", "dicom_8bits" ou "dicom_percentil"
    height: int
    width: int
    dicom: dict = field(default_factory=dict)  # idade, sexo, incidência, fotometria, bits

    @property
    def aspect(self) -> float:
        """Proporção largura / altura da imagem original (aviso da 7.x, D5.38)."""
        return self.width / self.height


def is_dicom(data: bytes) -> bool:
    return len(data) >= DICOM_MAGIC_OFFSET + 4 and \
        data[DICOM_MAGIC_OFFSET:DICOM_MAGIC_OFFSET + 4] == b"DICM"


def _dicom_meta(ds) -> dict:
    from tcc_diag.vision.vindr import parse_age

    age_raw = str(ds.get("PatientAge", "") or "")
    return {"age": parse_age(age_raw) if age_raw else float("nan"), "age_raw": age_raw,
            "sex": str(ds.get("PatientSex", "") or ""),
            "view": str(ds.get("ViewPosition", "") or ""),
            "photometric": str(ds.get("PhotometricInterpretation", "")),
            "bits": int(ds.get("BitsStored", 8) or 8)}


def _read_dicom(data: bytes) -> tuple[np.ndarray, ImageInfo]:
    import pydicom

    from tcc_diag.vision.vindr import read_vindr

    try:
        ds = pydicom.dcmread(_io.BytesIO(data), stop_before_pixels=True)
    except Exception as e:  # noqa: BLE001 - qualquer falha de leitura vira erro de entrada
        raise InvalidImageError(f"DICOM ilegível: {e}") from e
    meta = _dicom_meta(ds)
    # os leitores do treino recebem caminhos; um arquivo temporário evita duplicar a lógica
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "upload.dcm"
        p.write_bytes(data)
        try:
            if meta["bits"] <= 8:
                gray, reader = V.read_rsna(p), "dicom_8bits"
            else:
                gray, reader = read_vindr(p, "percentil"), "dicom_percentil"
        except Exception as e:  # noqa: BLE001
            raise InvalidImageError(f"DICOM sem imagem legível: {e}") from e
    return gray, ImageInfo("dicom", reader, *gray.shape[:2], dicom=meta)


def _read_pil(data: bytes) -> tuple[np.ndarray, ImageInfo]:
    from PIL import UnidentifiedImageError

    try:
        gray = V.read_kermany(_io.BytesIO(data))
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise InvalidImageError(f"imagem ilegível: {e}") from e
    return gray, ImageInfo("imagem", "pil", *gray.shape[:2])


def read_image(source: bytes | Path | str) -> tuple[np.ndarray, ImageInfo]:
    """Lê JPEG/PNG/DICOM (bytes ou caminho) em tons de cinza uint8 2D, como no treino."""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if not data:
        raise InvalidImageError("arquivo vazio")
    gray, info = _read_dicom(data) if is_dicom(data) else _read_pil(data)
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise InvalidImageError(f"formato inesperado: {gray.shape}, {gray.dtype}")
    if min(gray.shape) < MIN_SIDE:
        raise InvalidImageError(f"imagem pequena demais: {gray.shape[1]}×{gray.shape[0]} px")
    if int(gray.max()) == int(gray.min()):
        raise InvalidImageError("imagem sem conteúdo (um único tom)")
    return gray, info


def to_cache(gray: np.ndarray) -> np.ndarray:
    """Imagem de 256 px idêntica à do cache da 4.3."""
    return resize_square(gray)


def to_tensor(small: np.ndarray, contrast: str = "raw") -> torch.Tensor:
    """Tensor (3, 224, 224) idêntico ao `XrayDataset(..., train=False)[i][0]`."""
    if contrast not in CONTRAST_MODES:
        raise ValueError(f"contraste desconhecido: {contrast!r}")
    x = torch.from_numpy(apply_contrast(small, contrast)).float().div_(255).unsqueeze(0)
    return D.to_model_input(D.eval_transform()(x).clamp_(0, 1))


def prepare(source: bytes | Path | str, contrast: str = "raw"
            ) -> tuple[torch.Tensor, np.ndarray, ImageInfo]:
    """Arquivo → (tensor do modelo, imagem de 256 px, metadados)."""
    gray, info = read_image(source)
    small = to_cache(gray)
    return to_tensor(small, contrast), small, info
