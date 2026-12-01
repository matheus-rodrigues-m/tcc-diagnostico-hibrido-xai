"""Leitura das radiografias e estatísticas simples de imagem (Fase 4).

Todas as imagens saem como `uint8` 2D (tons de cinza):
- **Kermany** (JPEG): `PIL.Image.convert("L")`. As 283 imagens RGB do treino/PNEUMONIA viram cinza
  aqui, o que elimina o atalho "cor ⇒ pneumonia" (etapa 0.4). A orientação EXIF é aplicada, se
  existir.
- **RSNA** (DICOM 1024×1024, 8 bits, MONOCHROME2): `pydicom`; se aparecer MONOCHROME1 (preto =
  valor alto), a imagem é invertida para a mesma convenção.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def read_kermany(path: Path | str) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("L"), dtype=np.uint8)


def kermany_raw_info(path: Path | str) -> dict:
    """Metadados da imagem original: modo, orientação EXIF e, se RGB, se os canais são iguais
    (RGB 'falso', que vira cinza sem perda)."""
    with Image.open(path) as im:
        exif = im.getexif()
        info = {"mode": im.mode, "exif_orientation": int(exif.get(0x0112, 1)),
                "rgb_equal_channels": None}
        if im.mode == "RGB":
            a = np.asarray(im, dtype=np.int16)
            info["rgb_equal_channels"] = bool((np.abs(a[..., 0] - a[..., 1]).max() <= 2)
                                              and (np.abs(a[..., 1] - a[..., 2]).max() <= 2))
            info["rgb_max_channel_diff"] = int(np.abs(np.diff(a, axis=2)).max())
        return info


# JPEG com perdas de 8 bits (Baseline e Extended): o cache do RSNA (4.3) e o do RSNA/NIH (5.8) foram
# decodificados pelo Pillow. Com o `pylibjpeg` instalado na 5.9d, o pydicom passou a preferi-lo, e
# ele arredonda a IDCT de outro jeito (pixels ±1). A etapa 6.1 encontrou a diferença pelo teste de
# paridade e fixou o Pillow aqui, para o uso repetir o treino (D6.2).
JPEG_LOSSY_8BIT = {"1.2.840.10008.1.2.4.50", "1.2.840.10008.1.2.4.51"}


def read_rsna(path: Path | str) -> np.ndarray:
    import pydicom
    from pydicom.pixels import pixel_array

    ds = pydicom.dcmread(str(path))
    if str(ds.file_meta.TransferSyntaxUID) in JPEG_LOSSY_8BIT:
        a = pixel_array(ds, decoding_plugin="pillow")
    else:
        a = ds.pixel_array
    if a.dtype != np.uint8:  # não ocorre no RSNA (8 bits), mas fica genérico
        a = a.astype(np.float64)
        a = np.round(255 * (a - a.min()) / max(np.ptp(a), 1)).astype(np.uint8)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        a = 255 - a
    return np.ascontiguousarray(a, dtype=np.uint8)


def image_stats(img: np.ndarray) -> dict:
    """Estatísticas de intensidade de uma imagem uint8: média, desvio, frações de pixels quase
    pretos (< 10) e saturados (> 245), entropia do histograma e fração de borda escura (faixa de
    5% em cada lado com média < 10)."""
    a = np.asarray(img)
    h = np.bincount(a.ravel(), minlength=256).astype(float)
    p = h / h.sum()
    nz = p[p > 0]
    bh, bw = max(1, a.shape[0] // 20), max(1, a.shape[1] // 20)
    borders = [a[:bh], a[-bh:], a[:, :bw], a[:, -bw:]]
    return {"mean": float(a.mean()), "std": float(a.std()),
            "p_black": float(p[:10].sum()), "p_white": float(p[246:].sum()),
            "entropy": float(-(nz * np.log2(nz)).sum()),
            "dark_borders": int(sum(b.mean() < 10 for b in borders))}


def jpeg_info(path: Path | str) -> dict:
    """Metadados de compressão de um JPEG: média da tabela de quantização de luminância (quanto
    maior, mais compressão / menor qualidade), presença de EXIF e de perfil ICC, e bits por pixel.
    São rastros do processo de exportação das imagens, não da anatomia."""
    p = Path(path)
    with Image.open(p) as im:
        q = getattr(im, "quantization", None) or {}
        lum = np.asarray(q.get(0, []), dtype=float)
        return {"q_lum_mean": float(lum.mean()) if lum.size else float("nan"),
                "has_exif": "exif" in im.info, "has_icc": "icc_profile" in im.info,
                "bpp": 8 * p.stat().st_size / (im.width * im.height)}
