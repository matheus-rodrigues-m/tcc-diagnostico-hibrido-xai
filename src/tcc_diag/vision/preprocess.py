"""Pré-processamento determinístico das radiografias (Fase 4).

Pipeline do cache (etapa 4.3): imagem original → tons de cinza (`io.py`) → **256×256 por
interpolação de área** (`cv2.INTER_AREA`, que faz a média dos pixels de origem e funciona como
filtro anti-serrilhado) → PNG sem perdas.

Por que área e redimensionamento direto (sem preservar a proporção):
- A média por área remove a maior parte dos artefatos de alta frequência da compressão JPEG.
  No treino do Kermany, a qualidade do JPEG difere entre as classes: normais em qualidade ~95,
  pneumonias ~75; no teste, as duas ~75 (etapa 4.1). É um atalho que precisa ser atenuado.
- Preencher com barras pretas (*letterbox*) codificaria a proporção da imagem, que também difere
  entre as classes (pneumonia mais larga). O recorte central perderia periferia pulmonar. O
  redimensionamento direto mantém todo o campo e é o usual na literatura (224×224; Buriboev et al.
  2025, p. 5).

Contraste (aplicado sobre a imagem de 256 px, na leitura; ablação na etapa 5.2):
- `raw`: sem equalização;
- `he`: equalização global do histograma;
- `clahe{c}`: CLAHE com *clip limit* c ∈ {1, 2, 3} (escala do OpenCV) e grade de 8×8 regiões
  contextuais (Zuiderveld 1994, p. 3–5). Ressalva: o CLAHE quebra o mapeamento 1-para-1 dos tons
  de cinza (o mesmo tom vira tons diferentes em regiões diferentes).

Aplicar o contraste DEPOIS do redimensionamento dá a mesma escala relativa de região contextual
(1/8 da imagem) no Kermany e no RSNA, cujas resoluções originais diferem.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CACHE_SIZE = 256
CONTRAST_MODES: tuple[str, ...] = ("raw", "he", "clahe1", "clahe2", "clahe3")
CLAHE_TILES = (8, 8)


def write_png(path: Path | str, img: np.ndarray) -> None:
    """Grava PNG sem perdas. Usa `imencode` + bytes do Python porque `cv2.imwrite`/`cv2.imread`
    falham em silêncio no Windows quando o caminho tem caracteres não-ASCII (ex.: "MECATRÔNICA")."""
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(img))
    if not ok:
        raise OSError(f"falha ao codificar PNG: {path}")
    Path(path).write_bytes(buf.tobytes())


def read_png(path: Path | str) -> np.ndarray:
    """Lê um PNG em tons de cinza (uint8 2D); seguro para caminhos não-ASCII."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def resize_square(img: np.ndarray, size: int = CACHE_SIZE) -> np.ndarray:
    """Redimensiona para size×size com interpolação de área (determinística)."""
    a = np.ascontiguousarray(img, dtype=np.uint8)
    return cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


def apply_contrast(img: np.ndarray, mode: str) -> np.ndarray:
    """Aplica o realce de contraste `mode` (ver CONTRAST_MODES) a uma imagem uint8 2D."""
    a = np.ascontiguousarray(img, dtype=np.uint8)
    if mode == "raw":
        return a.copy()
    if mode == "he":
        return cv2.equalizeHist(a)
    if mode.startswith("clahe"):
        clip = float(mode.removeprefix("clahe"))
        return cv2.createCLAHE(clipLimit=clip, tileGridSize=CLAHE_TILES).apply(a)
    raise ValueError(f"modo de contraste desconhecido: {mode!r}; use {CONTRAST_MODES}")


def texture_features(img: np.ndarray) -> dict:
    """Medidas de textura fina, sensíveis a ruído e a artefatos de compressão. São usadas para
    medir o atalho residual (etapa 4.3): se separam as classes no treino mas não no teste, o
    modelo pode aprendê-las no lugar da anatomia.
    - lap_var: variância do Laplaciano (nitidez / ruído);
    - hf_mad: mediana do |imagem − suavizada (σ = 1)| (energia de alta frequência);
    - grad_mean: magnitude média do gradiente (Sobel)."""
    a = np.asarray(img, dtype=np.float32)
    lap = cv2.Laplacian(a, cv2.CV_32F)
    hf = np.abs(a - cv2.GaussianBlur(a, (0, 0), 1.0))
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)
    return {"lap_var": float(lap.var()), "hf_mad": float(np.median(hf)),
            "hf_mean": float(hf.mean()), "grad_mean": float(np.sqrt(gx**2 + gy**2).mean())}
