"""Download dos DICOMs do VinDr-PCXR (PhysioNet, acesso restrito) com conferência de SHA-256.

Pré-requisito: termo de uso assinado em https://physionet.org/sign-dua/vindr-pcxr/1.0.0/
(feito pelo discente em 2026-11-30; ver NOTAS §2.35).

A lista de arquivos e os hashes vêm do SHA256SUMS.txt oficial do PhysioNet. Só os arquivos
cujo caminho começa com a parte pedida (padrão: ``test/``) são baixados. O download retoma de
onde parou: um arquivo já presente com o hash correto é pulado.

A senha do PhysioNet é pedida no terminal (getpass) e não é gravada em lugar nenhum.

Uso (no terminal do próprio discente, porque a senha é digitada):
    .venv/Scripts/python.exe scripts/download_vindr_pcxr.py --user SEU_USUARIO
    .venv/Scripts/python.exe scripts/download_vindr_pcxr.py --user SEU_USUARIO --parte test/
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import sys
from pathlib import Path

import requests

from tcc_diag.paths import RAW_DIR

BASE_URL = "https://physionet.org/files/vindr-pcxr/1.0.0/"
DEST_DIR = RAW_DIR / "vindr-pcxr"


def parse_sums(text: str, prefix: str) -> list[tuple[str, str]]:
    """(sha256, caminho) das linhas do SHA256SUMS.txt cujo caminho começa com ``prefix``."""
    out = []
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        digest, rel = parts[0].lower(), parts[1].lstrip("*").strip()
        if rel.startswith(prefix):
            out.append((digest, rel))
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", required=True, help="usuário do PhysioNet")
    ap.add_argument("--parte", default="test/", help="prefixo dos caminhos (padrão: test/)")
    args = ap.parse_args()

    s = requests.Session()
    s.auth = (args.user, getpass.getpass("Senha do PhysioNet (não é exibida nem gravada): "))

    r = s.get(BASE_URL + "SHA256SUMS.txt", timeout=60)
    if r.status_code in (401, 403):
        print("Acesso negado: confira usuário/senha e se o termo de uso foi assinado.")
        return 1
    r.raise_for_status()
    files = parse_sums(r.text, args.parte)
    if not files:
        lines = [ln for ln in r.text.splitlines() if ln.strip()]
        tops = sorted({ln.split(maxsplit=1)[-1].split("/")[0] for ln in lines})
        print(f"Nenhum arquivo começa com {args.parte!r}. Pastas/arquivos no topo: {tops}")
        return 1

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    (DEST_DIR / "SHA256SUMS.txt").write_text(r.text, encoding="utf-8")
    print(f"{len(files)} arquivos em {args.parte!r} → {DEST_DIR}")

    ok = skipped = bad = 0
    total_bytes = 0
    for i, (digest, rel) in enumerate(files, 1):
        out = DEST_DIR / rel
        if out.exists() and sha256_of(out) == digest:
            skipped += 1
            total_bytes += out.stat().st_size
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        with s.get(BASE_URL + rel, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
        if sha256_of(tmp) != digest:
            bad += 1
            tmp.unlink()
            print(f"  hash diferente, descartado: {rel}")
            continue
        tmp.replace(out)
        ok += 1
        total_bytes += out.stat().st_size
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({total_bytes / 1e9:.2f} GB)")

    print(f"Baixados {ok}, já presentes {skipped}, hash errado {bad}; "
          f"total {total_bytes / 1e9:.2f} GB")
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
