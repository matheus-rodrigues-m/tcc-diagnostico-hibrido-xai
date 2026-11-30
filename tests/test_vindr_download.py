"""Leitura do SHA256SUMS.txt usado no download do VinDr-PCXR (sem rede)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "download_vindr_pcxr", Path(__file__).parents[1] / "scripts" / "download_vindr_pcxr.py"
)
dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl)

SUMS = """\
AAAA  test/aa.dicom
bbbb *test/bb.dicom
cccc  train/cc.dicom
dddd  image_labels_test.csv

linha-invalida
"""


def test_parse_sums_filters_prefix_and_normalizes():
    assert dl.parse_sums(SUMS, "test/") == [("aaaa", "test/aa.dicom"), ("bbbb", "test/bb.dicom")]
    assert dl.parse_sums(SUMS, "train/") == [("cccc", "train/cc.dicom")]
    assert dl.parse_sums(SUMS, "nada/") == []


def test_sha256_of(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert dl.sha256_of(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
