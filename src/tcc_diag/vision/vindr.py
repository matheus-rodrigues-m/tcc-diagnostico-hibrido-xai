"""Teste pediátrico externo no VinDr-PCXR (etapa 5.9d).

O módulo pediátrico (`coorte_54c`, 5.9b) só foi testado no próprio Kermany (um centro, crianças de
1–5 anos). O VinDr-PCXR (PhysioNet; termo de uso assinado pelo discente em 2026-11-30) traz
radiografias de crianças < 10 anos de outro país, rotuladas por radiologistas. O **teste oficial**
(1.397 imagens) é lido **uma vez**, com critérios pré-registrados e o limiar já congelado.

**Rótulos** (`image_labels_test.csv`, um radiologista por imagem):
- positivo: Pneumonia ∪ Broncopneumonia ∪ Pleuropneumonia;
- negativo: "No finding";
- bronquiolite, bronquite e outras doenças ficam fora da tarefa principal (análise à parte).

**Pré-processamento** (o DICOM tem 8–14 bits e 1.337 das 1.397 imagens são MONOCHROME1):
LUT de modalidade → janela → [0, 1] → inversão das MONOCHROME1 → uint8 → o mesmo cache 256 px da
4.3 (`preprocess.resize_square`). Duas janelas:
- `percentil` (principal): percentis 0,5 e 99,5 dos pixels da própria imagem;
- `cabecalho` (sensibilidade): WindowCenter/WindowWidth do cabeçalho. Em 1.389 das 1.397 a janela
  cobre toda a faixa de bits, e a imagem fica "lavada" (desvio dos tons 42 × 57 no Kermany).
A escolha da principal foi feita numa amostra de 120 imagens **sem rótulos e sem predições**:
contraste e fração de pixels escuros mais próximos do teste do Kermany (desvio 63,6 × 57,3;
escuros 0,050 × 0,065).

Sem ID de paciente nem incidência no cabeçalho: bootstrap por imagem; sem análise AP/PA.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.pixels import apply_modality_lut

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR, PROCESSED_DIR, RAW_DIR, TABLES_DIR
from tcc_diag.vision import adaptation as A
from tcc_diag.vision import adult as AD
from tcc_diag.vision import data as D
from tcc_diag.vision import experiment as E
from tcc_diag.vision import gradcam as G

RAW: Path = RAW_DIR / "vindr-pcxr"
TEST_DIR: Path = RAW / "test"
LABELS: Path = RAW / "image_labels_test.csv"
ANNOTATIONS: Path = RAW / "annotations_test.csv"
WINDOWS: tuple[str, ...] = ("percentil", "cabecalho")
PRIMARY_WINDOW = "percentil"
CACHE_SUB = {"percentil": "vindr_pcxr", "cabecalho": "vindr_pcxr_cabecalho"}
PERCENTILES = (0.5, 99.5)
TABLE: Path = INTERIM_DIR / "vindr_pcxr_teste.csv"
CRITERIA_FILE: Path = METRICS_DIR / "13f_criterios_vindr.json"
PREDS: Path = TABLES_DIR / "13f_vindr_predicoes.csv"
MANIFEST: Path = METRICS_DIR / "13f_teste_manifesto.json"
GRADCAM_FILE: Path = PROCESSED_DIR / "vindr_pcxr" / "gradcam_pediatrico.npz"

POS_CLASSES = ("Pneumonia", "Brocho-pneumonia", "Pleuro-pneumonia")  # grafia do arquivo
OPACITY_FINDINGS = ("Consolidation", "Diffuse aveolar opacity", "Other opacity",
                    "Peribronchovascular interstitial opacity", "Reticulonodular opacity",
                    "Infiltration")
AGE_BANDS = ((-0.01, 0.999, "<1"), (0.999, 5.999, "1-5"), (5.999, 17.999, "6-17"))
PRINCIPAL = "coorte_54c"
COMPARED = ("referencia", "rem54c", "adulto")
LIMITS = {"aprovado": {"auc": 0.90, "sens": 0.85, "esp": 0.70}, "parcial_auc": 0.80}

CRITERIA = {
    "etapa": "5.9d",
    "dados": "VinDr-PCXR v1.0.0, teste oficial (1.397 imagens), lido uma vez; rótulos de um "
             "radiologista por imagem",
    "tarefa": "positivo = Pneumonia, Broncopneumonia ou Pleuropneumonia; negativo = 'No finding'",
    "populacao_principal": "imagens da tarefa com idade < 18 anos ou idade ausente (a ferramenta "
                           "manda >= 18 ao módulo adulto)",
    "preprocessamento": "LUT de modalidade; janela pelos percentis 0,5-99,5 da imagem "
                        "(principal) ou WindowCenter/Width do cabeçalho (sensibilidade); "
                        "inversão das MONOCHROME1; uint8; cache 256 px por área (4.3); "
                        "principal escolhido numa amostra de 120 imagens sem rótulos nem "
                        "predições (mais perto do contraste do teste do Kermany)",
    "modelo_principal": "coorte_54c (módulo pediátrico da ferramenta, D5.62): 3 sementes, média "
                        "das margens, margem 0, T 1,575 (13d_pontos_operacao.json); nada é "
                        "ajustado no VinDr",
    "comparacoes": "referencia (5.3), rem54c (5.4c) e módulo adulto (5.9c), mesmos dados; "
                   "DeLong pareado com correção de Holm (3 comparações com o principal)",
    "criterios": {
        "aprovado": "AUC >= 0,90 e, na margem 0, sensibilidade >= 0,85 e especificidade >= 0,70",
        "parcial": "não aprovado e AUC >= 0,80",
        "reprovado": "AUC < 0,80",
    },
    "justificativa_limites": "metas do Kermany (0,95/0,95/0,80) relaxadas: rótulo de leitura "
                             "única, outro país e espectro de doenças mais amplo",
    "consequencias": "aprovado -> model card cita a validação externa; parcial ou reprovado -> a "
                     "interface avisa que o módulo só foi validado na população do Kermany, e a "
                     "adaptação com o treino do VinDr fica como etapa futura",
    "descritivo": "IC 95% por bootstrap de imagens (2000; sem ID de paciente); faixas de idade "
                  "(< 1, 1-5, 6-17, sem idade); ECE; fração acima do limiar em bronquiolite, "
                  "bronquite e outras doenças; janela do cabeçalho; Grad-CAM do principal x "
                  "caixas de opacidade (consolidação, opacidades, infiltrado) nas pneumonias: "
                  "pointing game, energia e IoU contra o mapa uniforme e o mapa médio das caixas "
                  "das outras imagens",
}


# ------------------------------------------------------------------ leitura


def _first(v) -> float:
    return float(v[0] if isinstance(v, pydicom.multival.MultiValue) else v)


def parse_age(s) -> float:
    """Idade DICOM ('001Y', '006M', '003W', '010D') em anos; vazia ou inválida → NaN."""
    s = str(s or "").strip()
    if len(s) < 2 or not s[:-1].isdigit():
        return float("nan")
    n, unit = int(s[:-1]), s[-1].upper()
    div = {"Y": 1, "M": 12, "W": 52.1775, "D": 365.25}.get(unit)
    return float("nan") if div is None else n / div


def to_uint8(a: np.ndarray, *, lo: float, hi: float, monochrome1: bool) -> np.ndarray:
    """Janela linear [lo, hi] → [0, 255]; MONOCHROME1 é invertida (pulmão escuro, osso claro)."""
    x = np.clip((np.asarray(a, np.float64) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if monochrome1:
        x = 1.0 - x
    return np.round(x * 255).astype(np.uint8)


def read_vindr(path: Path | str, window: str = PRIMARY_WINDOW) -> np.ndarray:
    ds = pydicom.dcmread(str(path))
    a = apply_modality_lut(ds.pixel_array, ds).astype(np.float64)
    if window == "percentil":
        lo, hi = np.percentile(a, PERCENTILES)
    elif window == "cabecalho":
        c, w = _first(ds.WindowCenter), _first(ds.WindowWidth)
        lo, hi = c - w / 2, c + w / 2
    else:
        raise ValueError(f"janela desconhecida: {window!r}; use {WINDOWS}")
    return to_uint8(a, lo=lo, hi=hi,
                    monochrome1=ds.PhotometricInterpretation == "MONOCHROME1")


def header(path: Path) -> dict:
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    return {"image_id": path.stem, "age_raw": str(ds.get("PatientAge", "")),
            "age": parse_age(ds.get("PatientAge", "")), "sex": str(ds.get("PatientSex", "")),
            "photometric": str(ds.PhotometricInterpretation), "bits": int(ds.BitsStored),
            "rows": int(ds.Rows), "cols": int(ds.Columns),
            "syntax": str(ds.file_meta.TransferSyntaxUID.name)}


# ------------------------------------------------------------------ rótulos e tabela


def label_table(path: Path = LABELS) -> pd.DataFrame:
    lab = pd.read_csv(path)
    cls = [c for c in lab.columns if c not in ("image_id", "rad_ID")]
    pos = lab[list(POS_CLASSES)].eq(1).any(axis=1)
    nf = lab["No finding"].eq(1)
    grp = np.select(
        [pos, nf, lab["Bronchiolitis"].eq(1), lab["Bronchitis"].eq(1), lab[cls].sum(axis=1) > 0],
        ["pneumonia", "sem_achados", "bronquiolite", "bronquite", "outra"], "sem_rotulo")
    out = lab[["image_id", "rad_ID"]].copy()
    out["group"] = grp
    out["y"] = np.where(pos, 1.0, np.where(nf, 0.0, np.nan))
    return out


def age_band(age) -> np.ndarray:
    a = np.asarray(age, float)
    out = np.full(len(a), "sem idade", dtype=object)
    for lo, hi, name in AGE_BANDS:
        out[(a > lo) & (a <= hi)] = name
    out[a >= 18] = ">=18"
    return out


def in_population(T: pd.DataFrame) -> np.ndarray:
    """Tarefa principal: rótulo definido e idade < 18 ou ausente."""
    return (T["y"].notna() & ~(T["age"] >= 18)).to_numpy()


def cache_path(image_id: str, window: str) -> str:
    return f"{CACHE_SUB[window]}/{image_id}.png"


def table() -> pd.DataFrame:
    return pd.read_csv(TABLE)


# ------------------------------------------------------------------ caixas


def box_masks(T: pd.DataFrame, ann: pd.DataFrame, size: int = G.INPUT,
              findings=OPACITY_FINDINGS) -> np.ndarray:
    """União das caixas `findings` de cada imagem de T, na grade size × size. O cache estica a
    imagem inteira para o quadrado, então x escala por size/cols e y por size/rows."""
    a = ann[ann["class_name"].isin(findings)].dropna(subset=["x_min"])
    by = dict(tuple(a.groupby("image_id")))
    out = np.zeros((len(T), size, size), bool)
    for k, (iid, r, c) in enumerate(T[["image_id", "rows", "cols"]].to_numpy()):
        bx = by.get(iid, a.iloc[:0])[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        for x0, y0, x1, y1 in bx:
            fx, fy = size / c, size / r
            c0, r0 = int(np.floor(x0 * fx)), int(np.floor(y0 * fy))
            c1, r1 = int(np.ceil(x1 * fx)), int(np.ceil(y1 * fy))
            out[k, max(r0, 0):min(r1, size), max(c0, 0):min(c1, size)] = True
    return out


def loo_prior(masks: np.ndarray) -> np.ndarray:
    """Para cada imagem, a média das máscaras das OUTRAS imagens (onde as lesões costumam estar)."""
    m = masks.astype(np.float64)
    return (m.sum(0)[None] - m) / max(len(m) - 1, 1)


# ------------------------------------------------------------------ modelos e decisão


def models() -> dict[str, dict]:
    """Nome → diretórios das 3 sementes e temperatura congelada (5.9b / 5.9c)."""
    op_b = json.loads(A.OP_FILE.read_text(encoding="utf-8"))
    op_c = json.loads(AD.OP_FILE.read_text(encoding="utf-8"))
    dirs = A.model_dirs()
    out = {k: {"dirs": dirs[k], "T": float(op_b[k]["T"])} for k in (PRINCIPAL, "referencia",
                                                                     "rem54c")}
    out["adulto"] = {"dirs": [AD.run_dir(s) for s in E.SEEDS], "T": float(op_c["T"])}
    return out


def verdict(auc: float, sens: float, esp: float, limits: dict = LIMITS) -> str:
    a = limits["aprovado"]
    if auc >= a["auc"] and sens >= a["sens"] and esp >= a["esp"]:
        return "aprovado"
    return "parcial" if auc >= limits["parcial_auc"] else "reprovado"


def dataset(T: pd.DataFrame, window: str = PRIMARY_WINDOW) -> D.XrayDataset:
    return D.XrayDataset(T[f"cache_{window}"], np.zeros(len(T), int))
