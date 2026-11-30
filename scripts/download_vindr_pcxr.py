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
import time
from pathlib import Path

import requests

from tcc_diag.paths import RAW_DIR

BASE_URL = "https://physionet.org/files/vindr-pcxr/1.0.0/"
DEST_DIR = RAW_DIR / "vindr-pcxr"
# O PhysioNet só aceita login HTTP Basic de clientes de linha de comando no estilo wget (o método
# documentado na seção Files). Com o User-Agent padrão do requests (ou do curl) ele responde 403 sem
# nem pedir a senha; com "Wget/..." responde 401 e aceita o login (verificado em 2026-11-30).
USER_AGENT = "Wget/1.21.4 (tcc-diag download_vindr_pcxr.py)"
# Falhas passageiras do servidor (ex.: 502 Bad Gateway após ~800 arquivos em 2026-11-30):
# novas tentativas com espera crescente; se persistir, o arquivo é pulado e listado no fim.
TRANSIENT = {429, 500, 502, 503, 504}
RETRY_WAITS = (5.0, 15.0, 30.0, 60.0, 120.0)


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


def download_one(s: requests.Session, rel: str, out: Path, digest: str,
                 waits: tuple[float, ...] = RETRY_WAITS) -> str | None:
    """Baixa um arquivo com novas tentativas em falhas passageiras; devolve None ou o erro."""
    tmp = out.with_suffix(out.suffix + ".part")
    err = None
    for attempt, wait in enumerate((0.0, *waits)):
        if wait:
            print(f"  nova tentativa {attempt}/{len(waits)} em {wait:.0f} s ({err}): {rel}")
            time.sleep(wait)
        try:
            with s.get(BASE_URL + rel, stream=True, timeout=120) as resp:
                if resp.status_code in TRANSIENT:
                    err = f"HTTP {resp.status_code}"
                    continue
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(1 << 20):
                        f.write(chunk)
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            err = type(e).__name__
            continue
        if sha256_of(tmp) != digest:
            err = "hash diferente"
            tmp.unlink()
            continue
        tmp.replace(out)
        return None
    if tmp.exists():
        tmp.unlink()
    return err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", required=True, help="usuário do PhysioNet")
    ap.add_argument("--parte", default="test/", help="prefixo dos caminhos (padrão: test/)")
    args = ap.parse_args()

    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    password = getpass.getpass("Senha do PhysioNet (não é exibida nem gravada): ")
    if not password:
        print("Senha vazia: o terminal não repassou o que foi digitado. "
              "No Git Bash, tente: winpty .venv/Scripts/python.exe ... (ou rode no PowerShell).")
        return 1
    s.auth = (args.user, password)

    r = s.get(BASE_URL + "SHA256SUMS.txt", timeout=60)
    if r.status_code == 401:
        print("HTTP 401: usuário ou senha incorretos (use o nome de usuário, não o e-mail).")
        return 1
    if r.status_code == 403:
        print("HTTP 403: login aceito, mas sem acesso. Confira se o termo de uso foi assinado.")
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

    ok = skipped = 0
    failed: list[str] = []
    total_bytes = 0
    for i, (digest, rel) in enumerate(files, 1):
        out = DEST_DIR / rel
        if out.exists() and sha256_of(out) == digest:
            skipped += 1
            total_bytes += out.stat().st_size
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            err = download_one(s, rel, out, digest)
            if err:
                failed.append(rel)
                print(f"  FALHOU ({err}): {rel}")
            else:
                ok += 1
                total_bytes += out.stat().st_size
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({total_bytes / 1e9:.2f} GB)")

    print(f"Baixados {ok}, já presentes {skipped}, falhas {len(failed)}; "
          f"total {total_bytes / 1e9:.2f} GB")
    if failed:
        print("Rode o mesmo comando de novo: só os arquivos que faltam serão baixados.")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
