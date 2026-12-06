"""API local da interface web (etapa 7.6, D7.15).

A interface (React, etapa 7.8) só conversa com esta API; toda a lógica continua nos serviços da
7.1 (`tcc_diag.inference`), sem cópias. Princípios (docs/ux-discovery, §6):
- **estado visível:** os modelos carregam em segundo plano ao iniciar, e `/api/status` diz se
  estão carregando, prontos ou indisponíveis (problema mais grave da beta, H1);
- **privacidade (D7.18):** nada é gravado; arquivos ficam só na memória da requisição;
- **fonte única:** textos, rótulos, limites e ajuda dos campos vêm de `inference/texts.py` e
  `inference/schemas.py`.

Erros: entrada inválida → 422 `{"mensagem", "campos"}`; imagem inválida → 422 `{"mensagem"}`;
arquivo grande demais → 413; modelos carregando ou indisponíveis → 503.
"""

from __future__ import annotations

import base64
import io
import json
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from tcc_diag import model_index as MI
from tcc_diag.inference import texts as TX
from tcc_diag.inference.errors import InvalidInputError, ModelUnavailableError
from tcc_diag.inference.schemas import HARD_RANGES, TRAIN_RANGES
from tcc_diag.paths import (
    FIGURES_DIR,
    HEART_MODELS_DIR,
    METRICS_DIR,
    PROJECT_ROOT,
    XRAY_MODELS_DIR,
)
from tcc_diag.tabular.labels import CODES
from tcc_diag.vision.input_errors import InvalidImageError  # base: também cobre a do serviço

VERSION = "1.0.0"
MAX_UPLOAD_MB = 50
WEB_DIST = PROJECT_ROOT / "web" / "dist"
EXAMPLES_DIR = PROJECT_ROOT / "casos_teste"
# figuras de evidência da página "Modelos e evidências" (as mesmas da beta, D3.15 e D5.43)
EVIDENCE_FIGURES = {
    "06_lime_shap_concordancia.png": "Concordância entre SHAP e LIME nos 303 pacientes",
    "12_sanidade_cascata.png": "Teste de sanidade: randomização dos pesos em cascata",
    "12_intervencoes.png": "Intervenções no enquadramento da imagem",
    "12_gradcam_oclusao.png": "Grad-CAM × oclusão por borramento",
}


# ------------------------------------------------------------------ carga dos modelos


class Models:
    """Serviços carregados em segundo plano; o estado é consultável a qualquer momento."""

    def __init__(self, device: str = "auto"):
        self.device = device
        self.state = {"raio_x": "carregando", "cardiaco": "carregando"}
        self.errors: dict[str, str] = {}
        self.xray = self.heart = None
        self._ready = threading.Event()

    def load(self) -> None:
        from tcc_diag.inference.heart_service import HeartRiskService
        from tcc_diag.inference.xray_service import XRayService

        for key, loader in (("cardiaco", HeartRiskService.from_index),
                            ("raio_x", lambda: XRayService.load(self.device))):
            try:
                svc = loader()
                setattr(self, "heart" if key == "cardiaco" else "xray", svc)
                self.state[key] = "pronto"
            except ModelUnavailableError as e:
                self.state[key], self.errors[key] = "indisponivel", str(e)
        self._ready.set()

    def start(self) -> None:
        threading.Thread(target=self.load, name="carga-modelos", daemon=True).start()

    def wait(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    def get(self, key: str):
        st = self.state[key]
        if st == "carregando":
            raise HTTPException(503, {"mensagem": "Os modelos ainda estão carregando. Tente de "
                                                  "novo em alguns segundos."})
        if st == "indisponivel":
            raise HTTPException(503, {"mensagem": f"Modelo indisponível: {self.errors[key]}"})
        return self.xray if key == "raio_x" else self.heart


def create_app(device: str = "auto", preload: bool = True, serve_web: bool = True) -> FastAPI:
    models = Models(device)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if preload:
            models.start()
        yield

    app = FastAPI(title="Ferramenta de apoio ao diagnóstico — API local", version=VERSION,
                  lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json",
                  redoc_url=None)
    app.state.models = models

    @app.exception_handler(InvalidInputError)
    async def _invalid_input(_: Request, e: InvalidInputError):
        return JSONResponse(status_code=422, content={"mensagem": str(e), "campos": e.fields})

    @app.exception_handler(InvalidImageError)
    async def _invalid_image(_: Request, e: InvalidImageError):
        return JSONResponse(status_code=422, content={"mensagem": str(e), "campos": []})

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError):
        names = {"idade_anos": "idade (anos)", "idade_meses": "idade (meses)",
                 "arquivo": "arquivo"}
        fields = [str(err["loc"][-1]) for err in e.errors()]
        msg = "; ".join(f"{names.get(f, f)}: valor ausente ou inválido" for f in fields)
        return JSONResponse(status_code=422,
                            content={"mensagem": msg.capitalize() + ".", "campos": fields})

    @app.exception_handler(HTTPException)
    async def _http(_: Request, e: HTTPException):
        body = e.detail if isinstance(e.detail, dict) else {"mensagem": str(e.detail)}
        return JSONResponse(status_code=e.status_code, content=body)

    # ---------------------------------------------------------------- estado e conteúdo

    @app.get("/api/status")
    def status() -> dict:
        problems = MI.check_index()
        dev = None
        if models.xray is not None:
            dev = models.xray.modules["pediatrico"].device.type
        return {"versao": VERSION, "modelos": models.state, "erros": models.errors,
                "dispositivo": {"cuda": "GPU", "cpu": "CPU"}.get(dev), "integridade_ok":
                not problems, "problemas_integridade": problems,
                "problemas_hospitais": [] if models.xray is None else models.xray.site_problems}

    @app.get("/api/conteudo")
    def conteudo() -> dict:
        return {"aviso": TX.DISCLAIMER, "gradcam_legenda": TX.GRADCAM_LEGEND,
                "gradcam_nulo": TX.GRADCAM_NULL, "zonas": TX.HEART_ZONES,
                "explicacao_contribuicoes": TX.HEART_WARNINGS["contribuicoes"],
                "saidas_raio_x": {k: {"positivo": v[0], "negativo": v[1]}
                                  for k, v in TX.XRAY_OUTPUT.items()}}

    # ---------------------------------------------------------------- cardíaco

    @app.get("/api/cardiaco/campos")
    def campos() -> dict:
        fields = []
        for group, keys in TX.HEART_GROUPS:
            for k in keys:
                label, unit, help_ = TX.HEART_FIELDS[k]
                f: dict[str, Any] = {"campo": k, "grupo": group, "rotulo": label,
                                     "unidade": unit, "ajuda": help_,
                                     "opcional": k in ("ca", "thal")}
                if k in HARD_RANGES:
                    f.update(tipo="numero", min=HARD_RANGES[k][0], max=HARD_RANGES[k][1],
                             treino=list(TRAIN_RANGES[k]),
                             passo=0.1 if k == "oldpeak" else 1)
                else:
                    names = CODES.get(k, {v: f"{v} vaso{'s' if v != 1 else ''}"
                                          for v in (0, 1, 2, 3)})
                    f.update(tipo="opcoes", opcoes=[{"valor": v, "rotulo": n}
                                                    for v, n in names.items()])
                fields.append(f)
        return {"grupos": [g for g, _ in TX.HEART_GROUPS], "campos": fields}

    @app.post("/api/cardiaco")
    def cardiaco(dados: dict) -> dict:
        r = models.get("cardiaco").predict(dados)
        return {**r.model_dump(), "alertas": alerts(r.warnings)}

    # ---------------------------------------------------------------- raio-X

    async def _read(arquivo: UploadFile) -> bytes:
        data = await arquivo.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, {"mensagem": f"Arquivo maior que {MAX_UPLOAD_MB} MB."})
        return data

    @app.post("/api/raio-x/arquivo")
    async def arquivo(arquivo: Annotated[UploadFile, File()]) -> dict:
        """Lê o arquivo sem rodar os modelos: pré-visualização e idade do cabeçalho DICOM, para
        a interface sugerir a idade com confirmação (7.5, §10)."""
        from tcc_diag.vision.prepare import read_image, to_cache, to_tensor

        gray, info = read_image(await _read(arquivo))
        small = to_cache(gray)
        if models.state["raio_x"] == "pronto":  # 7.12: recusa já na escolha do arquivo
            ped = models.xray.modules["pediatrico"]  # o portão usa as redes pediátricas
            models.xray.check_radiograph(to_tensor(small, ped.contrast), info)
        age = info.dicom.get("age") if info.dicom else None
        return {"formato": info.fmt, "largura": info.width, "altura": info.height,
                "idade_dicom": None if age is None or age != age else round(float(age), 2),
                "imagem": _png(small)}

    @app.get("/api/hospitais")
    def hospitais() -> dict:
        """Hospitais com validação local (7.8c.1) e o veredito de cada módulo (7.8c.2)."""
        svc = models.get("raio_x")
        return {"hospitais": svc.hospitals(), "problemas": svc.site_problems}

    @app.post("/api/raio-x")
    async def raio_x(arquivo: Annotated[UploadFile, File()],
                     idade_anos: Annotated[float, Form()],
                     idade_meses: Annotated[float, Form()] = 0,
                     hospital: Annotated[str | None, Form()] = None) -> dict:
        data = await _read(arquivo)
        svc = models.get("raio_x")
        r = svc.predict(data, {"age": idade_anos + idade_meses / 12}, site=hospital or None)
        out = r.model_dump()
        out["alertas"] = alerts(r.warnings)
        out["imagem"] = _png(r.image_256)
        from tcc_diag.inference.display import gradcam_layer  # torch: só após a carga

        out["mapa"] = None if r.gradcam.mass is None else _png(gradcam_layer(r.gradcam.mass))
        out["limiar_probabilidade"] = r.probability_threshold
        return out

    # ---------------------------------------------------------------- modelos e evidências

    @app.get("/api/modelos")
    def modelos() -> dict:
        return {"modulos": _module_overview(), "lime": _lime_summary(),
                "figuras": [{"nome": n, "legenda": c} for n, c in EVIDENCE_FIGURES.items()
                            if (FIGURES_DIR / n).is_file()]}

    @app.get("/api/figuras/{nome}")
    def figura(nome: str):
        p = FIGURES_DIR / nome
        if nome not in EVIDENCE_FIGURES or not p.is_file():
            raise HTTPException(404, {"mensagem": "Figura não encontrada."})
        return FileResponse(p)

    @app.get("/api/modelos/{modulo}/ficha")
    def ficha(modulo: str) -> dict:
        paths = {"raiox_pediatrico": XRAY_MODELS_DIR / "pediatrico" / "model_card.md",
                 "raiox_adulto": XRAY_MODELS_DIR / "adulto" / "model_card.md",
                 "cardiaco_completo": HEART_MODELS_DIR / "model_card.md",
                 "cardiaco_reduzido": HEART_MODELS_DIR / "model_card_reduzido.md"}
        if modulo not in paths:
            raise HTTPException(404, {"mensagem": "Módulo desconhecido."})
        return {"modulo": modulo, "markdown": paths[modulo].read_text(encoding="utf-8")}

    # ---------------------------------------------------------------- exemplos

    @app.get("/api/exemplos")
    def exemplos() -> dict:
        return {"raio_x": [e for e in _examples()["raio_x"]
                           if (EXAMPLES_DIR / "raio_x" / e["arquivo"]).is_file()],
                "cardiaco": _examples()["cardiaco"]}

    @app.get("/api/exemplos/raio-x/{nome}")
    def exemplo_arquivo(nome: str):
        allowed = {e["arquivo"] for e in _examples()["raio_x"]}
        p = EXAMPLES_DIR / "raio_x" / nome
        if nome not in allowed or not p.is_file():
            raise HTTPException(404, {"mensagem": "Exemplo não encontrado."})
        return FileResponse(p)

    # ---------------------------------------------------------------- interface (7.8)

    if serve_web and not WEB_DIST.is_dir():
        from fastapi.responses import HTMLResponse

        @app.get("/", include_in_schema=False)
        def sem_interface():
            return HTMLResponse(_SEM_INTERFACE, status_code=503)

    if serve_web and WEB_DIST.is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{caminho:path}", include_in_schema=False)
        def spa(caminho: str):
            target = WEB_DIST / caminho
            if caminho and target.is_file() and WEB_DIST in target.resolve().parents:
                return FileResponse(target)
            return FileResponse(WEB_DIST / "index.html")

    return app


# ------------------------------------------------------------------ auxiliares

_SEM_INTERFACE = """<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<title>Segunda Leitura: interface não compilada</title>
<body style="font-family:system-ui,sans-serif;max-width:40rem;margin:3rem auto;line-height:1.5">
<h1>A interface ainda não foi compilada</h1>
<p>A API local está funcionando, mas a pasta <code>web/dist</code> não existe. Para gerá-la (uma
vez só, com o Node.js instalado):</p>
<pre>cd web
npm ci
npm run build</pre>
<p>Depois, abra a ferramenta de novo com <code>python -m tcc_diag.web</code>.</p>
</body></html>"""


def _template_regex(template: str) -> re.Pattern:
    parts = re.split(r"\{[a-z_]+\}", template)
    return re.compile(".+?".join(re.escape(p) for p in parts), re.S)


_WARNING_PATTERNS = [(key, _template_regex(text))
                     for source in (TX.XRAY_WARNINGS, TX.HEART_WARNINGS)
                     for key, text in source.items() if key in TX.WARNING_META]


def alerts(warnings: list[str]) -> list[dict]:
    """Cada aviso do serviço com chave, nível ("alerta" ou "atencao") e título curto
    (`texts.WARNING_META`), reconhecido pelo modelo de texto de origem. Um aviso sem modelo
    conhecido sai como "atencao" com título genérico (e um teste impede que isso aconteça)."""
    out = []
    for text in warnings:
        key = next((k for k, rx in _WARNING_PATTERNS if rx.match(text)), None)
        level, title = TX.WARNING_META.get(key, ("atencao", "Aviso"))
        out.append({"chave": key, "nivel": level, "titulo": title, "texto": text})
    return out


def _png(a: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(a)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# Resumo para o clínico (7.11): as fichas completas guardam as referências às decisões do projeto
# (D5.73, 5.9b…), mas o resumo da página "Modelos e evidências" não deve mostrá-las.
_CODIGO = r"(?:D5C|D\d+)\.\d+[a-z]?|\d[A-C]?\.\d+[a-z]?(?:\.\d+)?"
_TERMOS = {"metade B": "metade do teste oficial", "em B:": "no teste do módulo:",
           "teste_novo": "teste novo"}


def plain(text: str) -> str:
    """Tira os códigos internos (decisões e etapas) e troca jargão por termos claros."""
    t = re.sub(rf"\s*\((?:\s*(?:{_CODIGO})\s*[,;]?)+\)", "", text)  # "(D5.73)", "(5.9e, D5.83)"
    t = re.sub(rf"\s*[;,]\s*(?:{_CODIGO})(?=\s*\))", "", t)  # "…; D5C.12)"
    t = re.sub(rf"\(\s*(?:{_CODIGO})\s*[,;]\s*", "(", t)  # "(5.9e, a adaptação…"
    for a, b in _TERMOS.items():
        t = t.replace(a, b)
    return t[:1].upper() + t[1:]


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _module_overview() -> list[dict]:
    """Resumo dos 4 módulos para a página "Modelos e evidências" (Abgrall et al. 2024, Tab. 1)."""
    out = []
    for key, folder in (("raiox_pediatrico", "pediatrico"), ("raiox_adulto", "adulto")):
        m = _json(XRAY_MODELS_DIR / folder / "manifest.json")
        main = m["desempenho"]["tabela"][0]
        out.append({"id": key, "tipo": "raio-x", "titulo": m["titulo"],
                    "para_quem": m["uso"]["populacao_alvo"], "uso": m["uso"]["pretendido"],
                    "desempenho": {"conjunto": plain(main["conjunto"]), "auc": main["auc"],
                                   "sensibilidade": main["sens"],
                                   "especificidade": main["esp"]},
                    "limites": [plain(x) for x in m["limitacoes"][:2]],
                    "nao_usar": [plain(x) for x in m["uso"]["nao_usar"]]})
    for key, man, title, who in (
            ("cardiaco_completo", "manifest.json", "Risco de doença coronariana (modelo completo)",
             "adultos encaminhados para investigação de doença coronariana, com fluoroscopia e "
             "cintilografia"),
            ("cardiaco_reduzido", "manifest_reduzido.json",
             "Risco de doença coronariana (modelo reduzido)",
             "os mesmos pacientes, quando faltam fluoroscopia ou cintilografia")):
        m = _json(HEART_MODELS_DIR / man)
        perf = m["expected_performance"]
        thr = perf.get("limiar_0_5", {})
        out.append({"id": key, "tipo": "cardiaco", "titulo": title, "para_quem": who,
                    "uso": "estimar a probabilidade de estenose > 50% em pelo menos 1 vaso",
                    "desempenho": {"conjunto": "validação cruzada aninhada (Cleveland)",
                                   "auc": perf["auc_mean"],
                                   "sensibilidade": thr.get("sens"),
                                   "especificidade": thr.get("esp")},
                    "limites": ["População de alto risco (encaminhados), dados de 1981–1984.",
                                "Fora de populações semelhantes, só com recalibração."],
                    "nao_usar": ["para descartar investigação em paciente sintomático."]})
    return out


def _lime_summary() -> dict:
    lime = _json(METRICS_DIR / "06_lime_resumo.json")
    agree = lime["concordancia_shap"]["1"]
    return {"spearman_global": lime["global"]["spearman"],
            "sinal_top3_igual": agree["10x_sign_agree_top3"],
            "principal_igual": agree["10x_same_top1"],
            "lime_principal_vasos": lime["top1"]["lime"]["ca"]}


def _examples() -> dict:
    """Exemplos públicos para experimentar (Kermany e Cleveland, CC BY 4.0), lidos dos casos de
    teste manuais; os do RSNA (só locais) não aparecem."""
    p = EXAMPLES_DIR / "resultados_esperados.json"
    if not p.is_file():
        return {"raio_x": [], "cardiaco": []}
    d = _json(p)
    keep_x = {"R01", "R02", "R03", "R04", "R06", "R08"}
    keep_c = {"C01", "C02", "C03", "C05"}
    return {"raio_x": [{"id": c["id"], "arquivo": c["arquivo"], "idade_anos": c["idade_anos"],
                        "idade_meses": c["idade_meses"], "descricao": c["objetivo"]}
                       for c in d["raio_x"] if c["id"] in keep_x],
            "cardiaco": [{"id": c["id"], "titulo": c["titulo"], "dados": c["dados"]}
                         for c in d["cardiaco"] if c["id"] in keep_c]}
