"""Integração RSNA ↔ NIH ChestX-ray14 (etapa 5.9a).

A versão do RSNA no Kaggle não tem ID de paciente (T11). A RSNA publica, na página do desafio, o
**mapeamento** de cada imagem para o arquivo original do NIH ChestX-ray14 (`img_id` =
`PPPPPPPP_NNN.png`, em que os 8 primeiros dígitos são o paciente) e as **anotações completas** das
30.000 imagens, inclusive as ~3.000 do teste da competição, lidas por três radiologistas com
adjudicação (Shih et al. 2019, p. 2–4). As 26.684 do Kaggle são um subconjunto.

**Rótulo.** O grupo `Calculated` das anotações adjudicadas é o rótulo final: reproduz 100% das
classes e do número de caixas do `stage_2_detailed_class_info.csv`/`stage_2_train_labels.csv` nas
26.684 (conferido em `label_agreement`).

**Divisão v2 (por paciente real).**
- `teste_novo`: as imagens rotuladas **fora** das 26.684 — nunca lidas por nenhum modelo do projeto.
- `excluida`: imagens antigas de pacientes que têm imagem no `teste_novo` (fora de treino e
  validação, para o teste ficar independente por paciente).
- O resto é dividido por paciente do NIH (`StratifiedGroupKFold`, classe × incidência, 7 partes; a
  parte 0 é a validação) em `treino` e `validacao`.
- `adulto` = idade ≥ 18; subconjuntos equilibrados por incidência (opacidade × normal, adultos) para
  treino e validação, como na D4.9.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from sklearn.model_selection import StratifiedGroupKFold

from tcc_diag.paths import INTERIM_DIR, PROCESSED_DIR, RAW_DIR

NIH_DIR: Path = RAW_DIR / "rsna_nih_2018"
MAPPING = NIH_DIR / "pneumonia-challenge-dataset-mappings_2018.json"
ANN_ADJ = NIH_DIR / "pneumonia-challenge-annotations-adjudicated-kaggle_2018.json"
ZIP_ADJ = NIH_DIR / "pneumonia-challenge-dataset-adjudicated-kaggle_2018.zip"
NEW_DICOM_DIR = NIH_DIR / "novas_dicom"
KAGGLE_DIR = RAW_DIR / "rsna_pneumonia"
CACHE_DIR = PROCESSED_DIR / "xray_256" / "rsna"
TABLE = INTERIM_DIR / "rsna_nih.csv"
SPLITS_V2 = INTERIM_DIR / "splits" / "rsna_v2_splits.csv"
BOXES_V2 = PROCESSED_DIR / "xray_256" / "rsna_v2_boxes_256.csv"
CLASSES = ("Lung Opacity", "No Lung Opacity / Not Normal", "Normal")
SEED = 42
N_FOLDS = 7
ADULT_AGE = 18


def nih_patient(img_id: pd.Series) -> pd.Series:
    """`00012773_000.png` → `00012773` (convenção do NIH ChestX-ray14)."""
    return img_id.str.slice(0, 8)


def load_mapping(path: Path = MAPPING) -> pd.DataFrame:
    M = pd.DataFrame(json.loads(Path(path).read_text(encoding="utf-8")))
    M = M.rename(columns={"subset_img_id": "patientId", "img_id": "nih_img"})
    M["nih_patient"] = nih_patient(M["nih_img"])
    M["nih_labels"] = M["orig_labels"].map(lambda v: "|".join(v) if isinstance(v, list) else "")
    return M[["patientId", "nih_img", "nih_patient", "nih_labels", "SOPInstanceUID",
              "StudyInstanceUID", "SeriesInstanceUID"]]


def calculated_annotations(path: Path = ANN_ADJ) -> pd.DataFrame:
    """Anotações do grupo `Calculated` (rótulo final), uma linha por anotação."""
    A = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {lab["id"]: (g["name"], lab["name"].strip()) for g in A["labelGroups"]
             for lab in g["labels"]}
    rows = []
    for a in A["datasets"][0]["annotations"]:
        grp, lab = names[a["labelId"]]
        if grp != "Calculated":
            continue
        d = a.get("data") or {}
        rows.append({"SOPInstanceUID": a["SOPInstanceUID"], "label": lab, "x": d.get("x"),
                     "y": d.get("y"), "width": d.get("width"), "height": d.get("height")})
    return pd.DataFrame(rows)


def image_labels(calc: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por imagem: `class` (opacidade se houver caixa) e `n_boxes`. Imagens com rótulos
    globais conflitantes ficam com `class` = NaN."""
    def one(s: pd.Series):
        if (s == "Lung Opacity").any():
            return "Lung Opacity"
        return s.iloc[0] if s.nunique() == 1 else np.nan

    out = calc.groupby("SOPInstanceUID")["label"].agg(one).rename("class").to_frame()
    out["n_boxes"] = calc[calc["label"] == "Lung Opacity"].groupby("SOPInstanceUID").size()
    out["n_boxes"] = out["n_boxes"].fillna(0).astype(int)
    return out.reset_index()


def label_agreement(T: pd.DataFrame) -> dict:
    """Concordância do rótulo derivado com os arquivos do Kaggle nas 26.684 imagens."""
    det = pd.read_csv(KAGGLE_DIR / "stage_2_detailed_class_info.csv").drop_duplicates("patientId")
    lab = pd.read_csv(KAGGLE_DIR / "stage_2_train_labels.csv")
    nb = lab[lab["Target"] == 1].groupby("patientId").size().rename("nb_kaggle")
    k = T[T["origem"] == "kaggle"].merge(det, on="patientId", suffixes=("", "_kaggle"))
    k = k.merge(nb, left_on="patientId", right_index=True, how="left")
    return {"n": len(k), "classe_igual": float((k["class"] == k["class_kaggle"]).mean()),
            "n_caixas_igual": float((k["n_boxes"] == k["nb_kaggle"].fillna(0)).mean())}


def zip_members(path: Path = ZIP_ADJ) -> dict[str, str]:
    """SOPInstanceUID → nome do arquivo dentro do .zip adjudicado."""
    with zipfile.ZipFile(path) as z:
        return {Path(n).stem: n for n in z.namelist() if n.endswith(".dcm")}


def extract(sops: dict[str, str], members: dict[str, str], dest: Path = NEW_DICOM_DIR,
            path: Path = ZIP_ADJ) -> list[Path]:
    """Extrai `{patientId}.dcm` para cada par patientId → SOPInstanceUID (idempotente)."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(path) as z:
        for pid, sop in sops.items():
            p = dest / f"{pid}.dcm"
            if not p.is_file():
                p.write_bytes(z.read(members[sop]))
            out.append(p)
    return out


def describe(path: Path) -> dict:
    try:
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array
        return {"readable": True, "rows": int(arr.shape[0]), "cols": int(arr.shape[1]),
                "age": pd.to_numeric(str(ds.get("PatientAge", "")), errors="coerce"),
                "sex": str(ds.get("PatientSex", "")), "view": str(ds.get("ViewPosition", "")),
                "sop": str(ds.get("SOPInstanceUID", ""))}
    except Exception as e:  # noqa: BLE001 - registrar qualquer falha de leitura
        return {"readable": False, "error": repr(e)}


def build_table(new_meta: pd.DataFrame) -> pd.DataFrame:
    """Todas as 30.000 imagens com paciente do NIH, rótulo, origem e metadados."""
    M = load_mapping()
    lab = image_labels(calculated_annotations())
    T = M.merge(lab, on="SOPInstanceUID", how="left")
    inv = pd.read_csv(INTERIM_DIR / "rsna_inventory.csv")[["patientId", "age", "sex", "view"]]
    old = set(inv["patientId"])
    T["origem"] = np.where(T["patientId"].isin(old), "kaggle", "novo")
    meta = pd.concat([inv, new_meta[["patientId", "age", "sex", "view"]]], ignore_index=True)
    T = T.merge(meta, on="patientId", how="left")
    T["age"] = pd.to_numeric(T["age"], errors="coerce").where(lambda a: a <= 110)  # T14
    T["primary_label"] = T["class"].map({"Lung Opacity": 1, "Normal": 0})
    T["cache_path"] = "rsna/" + T["patientId"] + ".png"  # relativo ao cache, como em D.rsna_table
    return T


def splits_v2(T: pd.DataFrame) -> pd.DataFrame:
    """Divisão v2 por paciente real (ver o docstring do módulo)."""
    df = T.copy()
    labeled = df["class"].notna()
    test = (df["origem"] == "novo") & labeled
    test_pat = set(df.loc[test, "nih_patient"])
    excl = ~test & df["nih_patient"].isin(test_pat)
    df["split_v2"] = np.where(test, "teste_novo", np.where(excl, "excluida", ""))
    df.loc[~labeled & ~test, "split_v2"] = "sem_rotulo"
    rest = df.index[df["split_v2"] == ""]
    d = df.loc[rest]
    strat = d["class"] + "|" + d["view"]
    sg = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    _, va = next(sg.split(d, strat, groups=d["nih_patient"]))
    df.loc[rest, "split_v2"] = "treino"
    df.loc[rest[va], "split_v2"] = "validacao"
    df["adulto"] = df["age"] >= ADULT_AGE
    df["balanced_v2"] = False
    rng = np.random.default_rng(SEED)
    for split in ("treino", "validacao"):
        for view in ("AP", "PA"):
            m = ((df["split_v2"] == split) & (df["view"] == view) & df["adulto"]
                 & df["primary_label"].notna())
            pos = df.index[m & (df["primary_label"] == 1)]
            neg = df.index[m & (df["primary_label"] == 0)]
            n = min(len(pos), len(neg))
            keep = np.concatenate([rng.choice(pos, n, replace=False),
                                   rng.choice(neg, n, replace=False)])
            df.loc[keep, "balanced_v2"] = True
    return df


def patient_overlap(df: pd.DataFrame, a: str, b: str, col: str = "split_v2") -> float:
    pa = set(df.loc[df[col] == a, "nih_patient"])
    return float(df.loc[df[col] == b, "nih_patient"].isin(pa).mean())


def boxes_256(calc: pd.DataFrame, M: pd.DataFrame, size: int = 256) -> pd.DataFrame:
    """Caixas de opacidade das 30.000 imagens na escala do cache (mesmo formato de
    `rsna_boxes_256.csv`)."""
    b = calc[calc["label"] == "Lung Opacity"].merge(M[["SOPInstanceUID", "patientId"]],
                                                    on="SOPInstanceUID")
    s = size / 1024
    out = b[["patientId"]].copy()
    for c in ("x", "y", "width", "height"):
        out[c] = b[c].astype(float) * s
    out["Target"] = 1
    return out.reset_index(drop=True)
