"""Gera as divisões das radiografias (etapa 4.2).

Saídas (versionadas no git, ver .gitignore):
- data/interim/splits/kermany_splits.csv
- data/interim/splits/rsna_splits.csv

Uso:  python scripts/build_xray_splits.py
"""

from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from tcc_diag.paths import INTERIM_DIR, METRICS_DIR, SPLITS_DIR, ensure_dirs
from tcc_diag.vision import splits as SP

KERMANY_COLS = [
    "relpath",
    "label",
    "subtype",
    "patient_id",
    "patient_key",
    "sha256",
    "group",
    "orig_split",
    "fold",
    "split",
    "test_dedup_keep",
    "leaky_split",
]
RSNA_COLS = [
    "patientId",
    "class",
    "target",
    "view",
    "age",
    "sex",
    "n_boxes",
    "group",
    "fold",
    "split",
    "primary_label",
    "ft_balanced",
]


def file_sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ensure_dirs()
    inv = pd.read_csv(INTERIM_DIR / "kermany_inventory.csv")
    near = pd.read_csv(INTERIM_DIR / "kermany_near_duplicates.csv")
    k = SP.kermany_splits(inv, near.loc[near["dist"] == 0, ["i", "j"]])
    kp = SPLITS_DIR / "kermany_splits.csv"
    k[KERMANY_COLS].to_csv(kp, index=False)

    r = SP.rsna_splits(pd.read_csv(INTERIM_DIR / "rsna_inventory.csv"))
    rp = SPLITS_DIR / "rsna_splits.csv"
    r[RSNA_COLS].to_csv(rp, index=False)

    summary = {
        "kermany": {
            "sha256": file_sha(kp),
            "counts": {
                f"{s}|{lab}": int(n) for (s, lab), n in k.groupby(["split", "label"]).size().items()
            },
            "groups": int(k["group"].nunique()),
            "overlap_train_val": SP.patient_overlap(k, "split", "train", "val"),
            "leaky_overlap_train_test": SP.patient_overlap(k, "leaky_split", "train", "test"),
            "leaky_overlap_train_val": SP.patient_overlap(k, "leaky_split", "train", "val"),
            "test_dedup_n": int(k["test_dedup_keep"].sum()),
        },
        "rsna": {
            "sha256": file_sha(rp),
            "counts": {
                f"{s}|{c}": int(n) for (s, c), n in r.groupby(["split", "class"]).size().items()
            },
            "ft_balanced": {
                f"{s}|{v}|{int(lab)}": int(n)
                for (s, v, lab), n in r[r["ft_balanced"]]
                .groupby(["split", "view", "primary_label"])
                .size()
                .items()
            },
        },
    }
    (METRICS_DIR / "xray_splits_resumo.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
