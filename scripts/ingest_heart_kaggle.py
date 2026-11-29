"""Baixa o `heart.csv` do Kaggle (1025 linhas) usado por parte da literatura (etapa 2.6(d)).

Este arquivo NÃO é usado para treinar os modelos do projeto. Ele serve só para REPLICAR o
protocolo de trabalhos que o usaram (Upadhyayula & Pothugunta 2025) e medir quanto as linhas
duplicadas inflam a acurácia quando o split é aleatório.

Uso:
    python scripts/ingest_heart_kaggle.py

Saídas:
    data/raw/heart_kaggle/heart.csv     (fora do git)
    configs/data_manifest.json          entrada "kaggle_heart_csv" (SHA-256, linhas, duplicatas)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tcc_diag.paths import CONFIGS_DIR, RAW_DIR

KAGGLE_REF = "johnsmith88/heart-disease-dataset"
DEST = RAW_DIR / "heart_kaggle"
CSV = DEST / "heart.csv"
MANIFEST = CONFIGS_DIR / "data_manifest.json"
EXPECTED_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]  # fmt: skip


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    if CSV.is_file():
        print("[1] heart.csv já presente — download pulado")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    kaggle = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    print(f"[1] baixando {KAGGLE_REF} do Kaggle…")
    subprocess.run(
        [str(kaggle), "datasets", "download", "-d", KAGGLE_REF, "-p", str(DEST)], check=True
    )
    for z in DEST.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if names != ["heart.csv"]:
                raise RuntimeError(f"conteúdo inesperado no .zip: {zf.namelist()}")
            zf.extract("heart.csv", DEST)
        z.unlink()


def main() -> int:
    download()
    df = pd.read_csv(CSV)
    if list(df.columns) != EXPECTED_COLUMNS:
        print(f"ERRO: colunas inesperadas: {list(df.columns)}")
        return 1
    n, n_unique = len(df), len(df.drop_duplicates())
    print(f"[2] {n} linhas | únicas: {n_unique} | duplicadas: {n - n_unique}")
    entry = {
        "source": f"Kaggle: {KAGGLE_REF} (usado por Upadhyayula & Pothugunta 2025)",
        "url": f"https://www.kaggle.com/datasets/{KAGGLE_REF}",
        "local_dir": "data/raw/heart_kaggle",
        "files": {"heart.csv": {"sha256": sha256(CSV), "bytes": CSV.stat().st_size}},
        "rows": n,
        "unique_rows": n_unique,
        "uso": "somente replicação de protocolo com vazamento (etapa 2.6(d)); nunca treino",
    }
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("kaggle_heart_csv", {}).get("files") != entry["files"]:
        entry["ingested_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        manifest["kaggle_heart_csv"] = entry
        MANIFEST.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print("[3] manifesto atualizado")
    return 0


if __name__ == "__main__":
    sys.exit(main())
