"""Download dos DICOMs do VinDr-PCXR (PhysioNet, acesso restrito) com conferência de SHA-256.

Pré-requisito: termo de uso assinado em https://physionet.org/sign-dua/vindr-pcxr/1.0.0/
(feito pelo discente em 2026-11-30; ver NOTAS §2.35).

A lista de arquivos e os hashes vêm do SHA256SUMS.txt oficial do PhysioNet. Só os arquivos
cujo caminho começa com a parte pedida (padrão: ``test/``) são baixados. O download retoma de
onde parou: um arquivo já presente com o hash correto é pulado.

A senha do PhysioNet é pedida no terminal (getpass) e não é gravada em lugar nenhum.

Uso (no terminal do próprio discente, porque a senha é digitada):
    .venv/Scripts/python.exe scripts/download_vindr_pcxr.py --user SEU_USUARIO
    .venv/Scripts/python.exe scripts/download_vindr_pcxr.py --user SEU_USUARIO --parte train/
    (para deixar rodando sozinho: acrescente --ate-concluir)
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from datetime import datetime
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


FATAL = 3  # erro que repetir não resolve (login, termo de uso, parte inexistente)


def run_once(args, auth: tuple[str, str]) -> int:
    """Uma passada completa: 0 = tudo baixado e conferido; 2 = sobraram falhas; FATAL = parar."""
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    s.auth = auth

    r = s.get(BASE_URL + "SHA256SUMS.txt", timeout=60)
    if r.status_code == 401:
        print("HTTP 401: usuário ou senha incorretos (use o nome de usuário, não o e-mail).")
        return FATAL
    if r.status_code == 403:
        print("HTTP 403: login aceito, mas sem acesso. Confira se o termo de uso foi assinado.")
        return FATAL
    if r.status_code in TRANSIENT:
        print(f"HTTP {r.status_code} ao buscar a lista de arquivos (falha passageira).")
        return 2
    r.raise_for_status()
    files = parse_sums(r.text, args.parte)
    if not files:
        lines = [ln for ln in r.text.splitlines() if ln.strip()]
        tops = sorted({ln.split(maxsplit=1)[-1].split("/")[0] for ln in lines})
        print(f"Nenhum arquivo começa com {args.parte!r}. Pastas/arquivos no topo: {tops}")
        return FATAL

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    (DEST_DIR / "SHA256SUMS.txt").write_text(r.text, encoding="utf-8")
    print(f"{len(files)} arquivos em {args.parte!r} → {DEST_DIR}")

    local = threading.local()

    def session() -> requests.Session:  # requests.Session não é segura entre threads
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers["User-Agent"] = USER_AGENT
            local.s.auth = s.auth
        return local.s

    def process(digest: str, rel: str) -> tuple[str, str | None, int]:
        out = DEST_DIR / rel
        if out.exists() and sha256_of(out) == digest:
            return "presente", None, out.stat().st_size
        out.parent.mkdir(parents=True, exist_ok=True)
        err = download_one(session(), rel, out, digest)
        return ("falha", err, 0) if err else ("baixado", None, out.stat().st_size)

    ok = skipped = 0
    failed: list[str] = []
    total_bytes = new_bytes = 0
    t0 = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=args.jobs)
    futures = {pool.submit(process, d, rel): rel for d, rel in files}
    pending = set(futures)
    i = 0
    try:
        while pending:
            # espera curta: no Windows, Ctrl+C só chega ao programa entre uma espera e outra
            done, pending = wait_futures(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in done:
                i += 1
                status, err, size = fut.result()
                total_bytes += size
                if status == "presente":
                    skipped += 1
                elif status == "baixado":
                    ok += 1
                    new_bytes += size
                else:
                    failed.append(futures[fut])
                    print(f"  FALHOU ({err}): {futures[fut]}")
                if i % 50 == 0 or i == len(files):
                    el = time.perf_counter() - t0
                    rate = new_bytes / max(el, 1e-6)
                    left = (len(files) - i) * (new_bytes / max(ok, 1)) / max(rate, 1)
                    print(f"  {i}/{len(files)}  ({total_bytes / 1e9:.2f} GB; "
                          f"{rate / 1e6:.1f} MB/s; faltam ~{left / 60:.0f} min)", flush=True)
    except KeyboardInterrupt:
        print()
        print("Interrompido (Ctrl+C). O que já foi baixado fica; na próxima execução é "
              "conferido e pulado.", flush=True)
        pool.shutdown(wait=False, cancel_futures=True)
        os._exit(130)  # sem esperar os downloads em andamento (.part são refeitos depois)
    pool.shutdown()

    print(f"Baixados {ok}, já presentes {skipped}, falhas {len(failed)}; "
          f"total {total_bytes / 1e9:.2f} GB")
    return 0 if not failed else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", required=True, help="usuário do PhysioNet")
    ap.add_argument("--parte", default="test/", help="prefixo dos caminhos (padrão: test/)")
    ap.add_argument("--jobs", type=int, default=4,
                    help="downloads simultâneos (padrão 4; moderado para não sobrecarregar o "
                         "servidor)")
    ap.add_argument("--ate-concluir", action="store_true",
                    help="repete sozinho (internet caída, servidor fora, falhas) até baixar tudo")
    ap.add_argument("--espera", type=float, default=120,
                    help="segundos entre as repetições (padrão 120)")
    ap.add_argument("--max-horas", type=float, default=14,
                    help="desiste depois deste tempo (padrão 14 h)")
    args = ap.parse_args()

    password = getpass.getpass("Senha do PhysioNet (não é exibida nem gravada): ")
    if not password:
        print("Senha vazia: o terminal não repassou o que foi digitado. "
              "No Git Bash, tente: winpty .venv/Scripts/python.exe ... (ou rode no PowerShell).")
        return 1
    auth = (args.user, password)
    t0 = time.monotonic()
    rodada = 1
    while True:
        print(f"=== passada {rodada} ({datetime.now():%H:%M:%S})", flush=True)
        try:
            rc = run_once(args, auth)
        except Exception as e:  # internet caída, DNS, disco etc.: registra e tenta de novo
            print(f"Erro na passada {rodada}: {type(e).__name__}: {e}")
            rc = 2
        if rc in (0, FATAL) or not args.ate_concluir:
            break
        if (time.monotonic() - t0) / 3600 > args.max_horas:
            print(f"Limite de {args.max_horas} h atingido; rode de novo para continuar.")
            break
        print(f"Tentando de novo em {args.espera:.0f} s (só o que falta será baixado)...",
              flush=True)
        time.sleep(args.espera)
        rodada += 1
    if rc == 0:
        print("CONCLUÍDO: todos os arquivos baixados e conferidos pelo SHA-256.")
    elif rc == 2:
        print("Ainda há falhas: rode o mesmo comando de novo; só os arquivos que faltam serão "
              "baixados.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
