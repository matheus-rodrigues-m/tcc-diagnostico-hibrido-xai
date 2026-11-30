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


class _Resp:
    def __init__(self, status, body=b""):
        self.status_code, self._body = status, body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def iter_content(self, n):
        yield self._body


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)

    def get(self, url, **kw):
        return self.responses.pop(0)


ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_download_one_retries_transient_then_succeeds(tmp_path):
    out = tmp_path / "a.dicom"
    s = _Session([_Resp(502), _Resp(200, b"abc")])
    assert dl.download_one(s, "test/a.dicom", out, ABC, waits=(0.0,)) is None
    assert out.read_bytes() == b"abc"
    assert not (tmp_path / "a.dicom.part").exists()


def test_download_one_gives_up_and_cleans(tmp_path):
    out = tmp_path / "a.dicom"
    s = _Session([_Resp(200, b"xyz"), _Resp(503)])
    assert dl.download_one(s, "test/a.dicom", out, ABC, waits=(0.0,)) == "HTTP 503"
    assert not out.exists() and not (tmp_path / "a.dicom.part").exists()
