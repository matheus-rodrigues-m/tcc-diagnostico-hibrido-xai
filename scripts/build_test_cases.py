"""Monta `casos_teste/`: fichas cardíacas, radiografias com idade e os resultados esperados.

Uso:
    python scripts/build_test_cases.py

Pasta para **testes manuais** no app. Os resultados esperados são calculados pelos próprios
serviços da ferramenta (CPU), não digitados à mão; rode de novo se os modelos mudarem.

Origem dos casos (nenhum deles foi visto no treino do respectivo módulo):
- cardíaco: pacientes do Cleveland (UCI, CC BY 4.0) e variações sintéticas;
- raio-X pediátrico: metade B do teste oficial do Kermany (CC BY 4.0), escolhidos pelas predições
  já gravadas da 5.9b (acerto, erro, desacordo, geometria);
- raio-X adulto: teste novo do RSNA/NIH (5.9c). **Ficam só nesta máquina** (`.gitignore`), pelas
  regras do desafio do RSNA;
- entradas inválidas e fora do escopo: sintéticas.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tcc_diag.inference import texts as TX
from tcc_diag.inference.errors import InferenceError
from tcc_diag.inference.heart_service import HeartRiskService
from tcc_diag.inference.xray_service import XRayService
from tcc_diag.paths import KERMANY_RAW_DIR, PROJECT_ROOT
from tcc_diag.tabular.data import load_cleveland_raw
from tcc_diag.tabular.explain import CODES
from tcc_diag.vision import rsna_nih as N

OUT = PROJECT_ROOT / "casos_teste"

# ------------------------------------------------------------------ cardíaco

# (campo, rótulo como na tela web, com a unidade que aparece ao lado do campo): mesma fonte da
# API (`texts.HEART_FIELDS`), para a ficha não divergir da tela (antes eram os rótulos do Streamlit)
LABELS = [(k, f"{lab} ({un})" if un else lab) for k, (lab, un, _) in TX.HEART_FIELDS.items()]
INTS = {"age", "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}


def cleveland(i: int) -> dict:
    r = load_cleveland_raw().drop(columns="num").iloc[i]
    return {k: (None if v != v else (int(v) if k in INTS else float(v))) for k, v in r.items()}


def num_label(i: int) -> str:
    n = int(load_cleveland_raw().iloc[i]["num"])
    return "sem doença (num = 0)" if n == 0 else f"com doença (num = {n})"


def heart_cases() -> list[dict]:
    p0 = cleveland(0)
    return [
        {"id": "C01", "titulo": "Homem de 63 anos, exames normais", "dados": p0,
         "real": num_label(0), "objetivo": "faixa indeterminada; top-3 com dois fatores que "
                                           "diminuem e um que aumenta o risco"},
        {"id": "C02", "titulo": "Homem de 51 anos, 3 vasos e defeito reversível",
         "dados": cleveland(191), "real": num_label(191), "objetivo": "alto risco extremo"},
        {"id": "C03", "titulo": "Mulher de 39 anos, dor não anginosa", "dados": cleveland(222),
         "real": num_label(222), "objetivo": "baixo risco, com o aviso de que não exclui "
                                             "doença de 1 vaso"},
        {"id": "C04", "titulo": "Mulher de 62 anos", "dados": cleveland(6), "real": num_label(6),
         "objetivo": "alto risco numa mulher"},
        {"id": "C05", "titulo": "Mulher de 53 anos sem cintilografia (dado real ausente)",
         "dados": cleveland(87), "real": num_label(87),
         "objetivo": "modelo reduzido escolhido sozinho, com aviso"},
        {"id": "C06", "titulo": "O paciente C01 sem fluoroscopia e sem cintilografia",
         "dados": {**p0, "ca": None, "thal": None}, "real": num_label(0),
         "objetivo": "comparar com C01: mesmo paciente, modelo reduzido"},
        {"id": "C07", "titulo": "O paciente C01 com 85 anos e colesterol 600",
         "dados": {**p0, "age": 85, "chol": 600.0}, "real": "caso sintético",
         "objetivo": "dois avisos de extrapolação (fora da faixa do treino)"},
        {"id": "C08", "titulo": "Formulário enviado em branco", "dados": {k: None for k, _ in
                                                                         LABELS},
         "real": "—", "objetivo": "mensagem listando os campos obrigatórios"},
    ]


def show_value(field: str, v) -> str:
    """O valor como na tela web: opção com inicial maiúscula, vírgula decimal."""
    if v is None:
        return "Não informado" if field in ("ca", "thal") else "(deixe em branco)"
    if field == "ca":
        return f"{v} vaso" if v == 1 else f"{v} vasos"  # como a opção da tela (7.11)
    if field in CODES:
        name = CODES[field][v]
        return name[:1].upper() + name[1:]
    return str(v).replace(".0", "") if field != "oldpeak" else str(v).replace(".", ",")


def ficha(case: dict) -> str:
    lines = [f"# Ficha {case['id']} — {case['titulo']}", "",
             "Preencha na página **Risco cardíaco** e clique em **Calcular risco**.", "",
             "| campo na tela | valor |", "|---|---|"]
    lines += [f"| {lab} | {show_value(f, case['dados'].get(f))} |" for f, lab in LABELS]
    lines += ["", f"Objetivo do teste: {case['objetivo']}.", ""]
    return "\n".join(lines)


def heart_expected(svc: HeartRiskService, case: dict) -> dict:
    try:
        r = svc.predict(case["dados"])
    except InferenceError as e:
        return {"erro": str(e)}
    return {"modelo": r.model, "probabilidade": round(r.probability, 4),
            "na_tela": TX.format_probability(r.probability), "faixa": r.zone_text,
            "top3": [f"{'▲' if c.direction == 'aumenta' else '▼'} {c.label}: {c.value} — "
                     f"{c.direction} o risco" for c in r.top3],
            "alertas": r.warnings}


# ------------------------------------------------------------------ raio-X

K = "test/{}"
XRAY = [  # id, arquivo de destino, origem, idade (anos, meses), diagnóstico real, objetivo
    ("R01", "R01_crianca_normal.jpeg", K.format("NORMAL/IM-0070-0001.jpeg"), (3, 0),
     "normal", "acerto claro: sem padrão de pneumonia"),
    ("R02", "R02_pneumonia_bacteriana.jpeg", K.format("PNEUMONIA/person108_bacteria_504.jpeg"),
     (4, 0), "pneumonia bacteriana", "acerto claro: padrão de pneumonia, mapa sobre a lesão"),
    ("R03", "R03_pneumonia_viral.jpeg", K.format("PNEUMONIA/person15_virus_46.jpeg"), (2, 0),
     "pneumonia viral", "acerto em pneumonia viral"),
    ("R04", "R04_falso_positivo_imagem_larga.jpeg", K.format("NORMAL/IM-0022-0001.jpeg"), (3, 0),
     "normal", "ERRO do modelo (falso positivo) pelo atalho geométrico: imagem muito larga; "
               "a nota diz que o enquadramento empurra para o resultado obtido"),
    ("R05", "R05_normal_larga_acerto.jpeg", K.format("NORMAL/IM-0049-0001.jpeg"), (3, 0),
     "normal", "imagem larga, mas acerto: a nota diz que o enquadramento empurraria para o "
               "resultado oposto"),
    ("R06", "R06_falso_negativo_desacordo.jpeg",
     K.format("PNEUMONIA/person117_bacteria_557.jpeg"), (3, 0), "pneumonia bacteriana",
     "ERRO do modelo (falso negativo) com as 3 redes discordando: alerta de desacordo"),
    ("R07", "R07_normal_desacordo.jpeg", K.format("NORMAL/NORMAL2-IM-0195-0001.jpeg"), (3, 0),
     "normal", "redes discordam; o conjunto erra (falso positivo)"),
    ("R08", "R08_pneumonia_larga.jpeg", K.format("PNEUMONIA/person109_bacteria_526.jpeg"),
     (3, 0), "pneumonia bacteriana", "acerto em imagem larga: nota a favor do resultado"),
    ("R09", "R09_crianca_normal_6_meses.jpeg", K.format("NORMAL/IM-0070-0001.jpeg"),
     (0, 6), "normal",
     "mesma imagem do R01 com 6 meses: aviso de idade fora da faixa validada"),
    ("R10", "R10_crianca_normal_12_anos.jpeg", K.format("NORMAL/IM-0070-0001.jpeg"),
     (12, 0), "normal",
     "mesma imagem do R01 com 12 anos: aviso de idade fora da faixa validada"),
    ("R11", "R11_crianca_com_idade_de_adulto.jpeg", K.format("NORMAL/IM-0070-0001.jpeg"),
     (45, 0), "normal (criança)",
     "imagem de criança com idade de adulto: vai para o módulo adulto, que avisa que nunca "
     "viu imagem não quadrada"),
    ("R12", "R12_adulto_opacidade_AP_rsna.dcm", "rsna:252e33a2-395e-4abd-bc4b-b67e6e8e7fdf",
     (49, 0), "opacidade pulmonar", "acerto no adulto (incidência AP)"),
    ("R13", "R13_adulto_normal_PA_rsna.dcm", "rsna:1f6f5cb0-c537-4346-9300-98cf782d434f",
     (41, 0), "normal", "acerto no adulto (incidência PA)"),
    ("R14", "R14_adulto_outra_doenca_rsna.dcm", "rsna:1dc3dc9e-6ba7-4e2e-9323-b81ec65ba210",
     (79, 0), "outra anormalidade (não é pneumonia)",
     "positivo sem ser pneumonia: por isso a saída diz 'ou outra anormalidade'"),
    ("R15", "R15_adulto_falso_negativo_rsna.dcm", "rsna:1eda3687-bdf5-469f-8fba-5000c559f48b",
     (27, 0), "opacidade pulmonar", "ERRO do modelo (falso negativo) no adulto"),
    ("R16", "R16_adulto_idade_divergente_rsna.dcm",
     "rsna:1f6f5cb0-c537-4346-9300-98cf782d434f", (60, 0), "normal",
     "mesma DICOM do R13 com idade digitada diferente da do cabeçalho: alerta"),
    ("R17", "R17_tomografia_sintetica.dcm", "sintetico:ct", (4, 0), "—",
     "DICOM marcada como tomografia (CT): análise recusada pelo cabeçalho (7.12)"),
    ("R18", "R18_png_16bits.png", "sintetico:png16", (4, 0), "pneumonia bacteriana",
     "a radiografia do R02 salva em PNG de 16 bits: lida pela janela de percentis"),
    ("R19", "R19_nao_e_imagem.png", "sintetico:pdf", (3, 0), "—",
     "arquivo que não é imagem: mensagem de erro"),
    ("R20", "R20_vazio.png", "sintetico:vazio", (3, 0), "—", "arquivo vazio: mensagem de erro"),
    ("R21", "R21_pequena_demais.png", "sintetico:pequena", (3, 0), "—",
     "imagem de 400 × 40 px: mensagem de erro"),
    # 7.12 (D7.38): fotos que não são radiografia, criadas por `run_gate_712.py --fase casos`
    ("R22", "R22_paisagem_sintetica.png", None, (4, 0), "— (paisagem)",
     "não é radiografia: análise recusada pelo portão"),
    ("R23", "R23_veiculo_sintetico.png", None, (4, 0), "— (veículo)",
     "não é radiografia: análise recusada pelo portão"),
    ("R24", "R24_planta_sintetica.png", None, (4, 0), "— (planta)",
     "não é radiografia: análise recusada pelo portão"),
    ("R25", "R25_paisagem_cinza.png", None, (4, 0), "— (paisagem em tons de cinza)",
     "não é radiografia, mesmo em cinza como uma radiografia: análise recusada pelo portão"),
]


KERMANY_SITE = ("Guangzhou Women and Children's Medical Center (Guangzhou, China), base Kermany; "
                "metade B do teste oficial")
RSNA_SITE = "NIH Clinical Center (Bethesda, EUA), via RSNA Pneumonia Detection Challenge"


def source_site(name: str) -> str:
    """Hospital de onde vem a imagem do caso (pelo arquivo; casos que reusam um arquivo herdam)."""
    if name.endswith("_rsna.dcm"):
        return RSNA_SITE
    if name.endswith(".jpeg"):
        return KERMANY_SITE
    if name.startswith(("R17", "R18")):
        return "arquivo sintético com os pixels do R02, que vem do " + KERMANY_SITE.split(";")[0]
    if name.startswith(("R22", "R23", "R24", "R25")):
        return "nenhum: desenho sintético, não é radiografia"
    return "nenhum: arquivo sintético para testar a leitura"


def make_source(origin: str, dest: Path) -> bool:
    """Cria o arquivo de teste; devolve False se a origem não existir nesta máquina."""
    if origin.startswith("rsna:"):
        src = N.NEW_DICOM_DIR / f"{origin[5:]}.dcm"
        if not src.is_file():
            return False
        shutil.copyfile(src, dest)
        return True
    if origin.startswith("sintetico:"):
        kind = origin.split(":")[1]
        base = np.asarray(Image.open(KERMANY_RAW_DIR / XRAY[1][2]).convert("L"))
        if kind == "ct":
            sys.path.insert(0, str(PROJECT_ROOT / "tests"))
            from pydicom import dcmread
            from test_vision_prepare import _dicom_bytes  # gera DICOM válida a partir de pixels

            ds = dcmread(io.BytesIO(_dicom_bytes(base, bits=8, age="004Y")))
            ds.Modality = "CT"
            ds.BodyPartExamined = "CHEST"
            ds.save_as(dest, enforce_file_format=True)
        elif kind == "png16":
            Image.fromarray(base.astype(np.uint16) * 256).save(dest)
        elif kind == "pdf":
            dest.write_bytes(b"%PDF-1.4\n% isto nao e uma radiografia\n" + b"x" * 400)
        elif kind == "vazio":
            dest.write_bytes(b"")
        elif kind == "pequena":
            Image.fromarray(base[:40, :400]).save(dest)
        return True
    shutil.copyfile(KERMANY_RAW_DIR / origin, dest)
    return True


DEMO_SITE = "demo_kermany_b"  # perfil de demonstração aprovado (7.8c, meta 0,95 na 7.13)
NO_SITE = "Nenhum (limiar do treino)"  # opção vazia do campo Hospital (RaioX.tsx)
SITE_NAME = json.loads((PROJECT_ROOT / "models" / "hospitais" / f"{DEMO_SITE}_pediatrico.json")
                       .read_text(encoding="utf-8"))["nome"]


def xray_expected(svc: XRayService, path: Path, years: int, months: int,
                  site: str | None = None) -> dict:
    try:
        r = svc.predict(path.read_bytes(), years + months / 12, site=site)
    except InferenceError as e:
        return {"erro": str(e)}
    return {"modulo": r.module, "status": r.status, "resultado": r.output_text,
            "limiar_na_tela": TX.format_probability(r.probability_threshold),
            "leitura_da_rede": r.network_text,
            "dominio": "dentro" if r.domain.inside else "fora",
            "probabilidade": round(r.probability, 4),
            "na_tela": TX.format_probability(r.probability),
            "redes_concordam": r.agreement, "mapa": "nenhuma evidência localizada"
            if r.gradcam.mass is None else "com evidência",
            "alertas": r.warnings, "notas": r.notes}


# ------------------------------------------------------------------ documentos


MODULE = {"pediatrico": "pediátrico", "adulto": "adulto"}


def fmt_age(years: int, months: int) -> str:
    return f"{years} anos" + (f" e {months} meses" if months else "")


def xray_line(e: dict) -> str:
    """Resultado e números de um teste de raio-X, como aparecem na tela."""
    if e["status"] == "inconclusivo":
        return (f"**Resultado:** {e['resultado']} · **Leitura da rede (não validada, dentro do "
                f"detalhe):** {e['leitura_da_rede']}, {e['na_tela']}")
    return (f"**Resultado:** {e['resultado']} · **Probabilidade:** {e['na_tela']} · "
            f"**Limiar na tela:** {e['limiar_na_tela']}")


def render_md(heart: list[dict], xray: list[dict]) -> str:
    L = ["# Resultados esperados dos casos de teste", "",
         "Gerado por `scripts/build_test_cases.py` com os serviços da ferramenta (CPU). A "
         "probabilidade na tela pode variar **±1 ponto percentual** se o app usar a GPU "
         "(diferença numérica medida na 7.1). Os textos dos alertas devem ser idênticos.", "",
         "## Risco cardíaco", ""]
    for c in heart:
        e = c["esperado"]
        L += [f"### {c['id']} — {c['titulo']}", f"- Ficha: `cardiaco/{c['arquivo']}`",
              f"- Diagnóstico real: {c['real']}"]
        if "erro" in e:
            L += [f"- **Esperado: mensagem de erro** — \"{e['erro']}\"", ""]
            continue
        L += [f"- **Modelo:** {e['modelo']} · **Probabilidade:** {e['na_tela']} · "
              f"**Faixa:** {e['faixa']}", "- **Top-3:**"]
        L += [f"  - {t}" for t in e["top3"]]
        L += ["- **Alertas:** " + ("nenhum" if not e["alertas"] else "")]
        L += [f"  - {a}" for a in e["alertas"]]
        L += [""]
    L += ["## Raio-X de tórax", "",
          "Na página **Raio-X**, envie o arquivo, digite a idade (anos e meses), escolha no campo "
          "**Hospital** a opção indicada em cada teste e clique em **Analisar radiografia**. "
          f"Cada radiografia tem dois testes: **Teste 1** com \"{NO_SITE}\" e **Teste 2** "
          f"com \"{SITE_NAME}\". No Teste 2, o limiar e a probabilidade passam a ser os da "
          "validação local desse hospital (recalibrados nos dados dele), por isso os números "
          "mudam; o detector de domínio e a concordância das redes não mudam. Esse perfil é só "
          "do módulo pediátrico: nos adultos o resultado fica igual e aparece um alerta a mais. "
          "Nos casos de erro ou de recusa, a opção do campo Hospital não importa. "
          "Os arquivos marcados *(local)* vêm do RSNA e não vão para o "
          "git; numa cópia sem eles, esses casos não estão disponíveis.", ""]
    for c in xray:
        e, h = c["esperado"], c["esperado_hospital"]
        local = " *(local)*" if c["local"] else ""
        reuse = ("" if c["arquivo"].startswith(c["id"]) else
                 f" (o mesmo do {c['arquivo'][:3]}: este caso não tem arquivo próprio)")
        L += [f"### {c['id']} — {c['objetivo']}",
              f"- Arquivo: `raio_x/{c['arquivo']}`{local}{reuse} · Idade: **{c['idade']}** · "
              f"Diagnóstico real: {c['real']}",
              f"- Hospital de origem da imagem: {c['hospital']}"]
        if e is None:
            L += ["- Arquivo ausente nesta máquina.", ""]
            continue
        if "erro" in e:
            assert h == e, c["id"]  # a recusa vem antes do hospital
            L += ["- **Campo Hospital:** qualquer opção (a mensagem é a mesma)",
                  f"- **Esperado: mensagem de erro** — \"{e['erro']}\"", ""]
            continue
        L += [f"- **Teste 1 — campo Hospital: \"{NO_SITE}\"**",
              f"  - **Módulo:** {MODULE[e['modulo']]} · {xray_line(e)} · **Domínio do treino:** "
              f"{e['dominio']} · **Redes:** {'concordam' if e['redes_concordam'] else 'discordam'}"
              f" · **Mapa:** {e['mapa']}", "  - **Alertas (em destaque):**"]
        L += [f"    - {a}" for a in e["alertas"]] or ["    - nenhum"]
        L += ["  - **Notas (discretas):**"]
        L += [f"    - {n}" for n in e["notas"]] or ["    - nenhuma"]
        flip = " (**o resultado muda**)" if h["resultado"] != e["resultado"] else ""
        L += [f"- **Teste 2 — campo Hospital: \"{SITE_NAME}\"**",
              f"  - {xray_line(h)}{flip}"]
        changes = []
        for a in (a for a in h["alertas"] if a not in e["alertas"]):
            base = next((b for b in e["alertas"] if a.startswith(b)), None)
            changes.append(f"    - o alerta \"{base.split('.')[0]}\" ganha no fim: "
                           f"\"{a[len(base):].strip()}\"" if base else f"    - alerta a mais: {a}")
        changes += [f"    - alerta que some: {a}" for a in e["alertas"] if a not in h["alertas"]
                    and not any(x.startswith(a) for x in h["alertas"])]
        changes += [f"    - nota a mais: {n}" for n in h["notas"] if n not in e["notas"]]
        changes += [f"    - nota que some: {n}" for n in e["notas"] if n not in h["notas"]]
        L += (["  - Alertas e notas: iguais aos do Teste 1, com estas mudanças:"] + changes
              if changes else ["  - Alertas e notas: iguais aos do Teste 1"])
        L += [""]
    return "\n".join(L)


README = """# Casos de teste manuais da ferramenta

Pasta para testar a ferramenta à mão (aberta pelo `iniciar.bat`; ver o guia no `README.md` da raiz).

- `cardiaco/`: fichas com os valores a preencher na página **Risco cardíaco**, já com os nomes
  exatos dos campos e das opções da tela.
- `raio_x/`: radiografias para a página **Raio-X**. A idade de cada caso está em
  `RESULTADOS_ESPERADOS.md`. R09–R11 são cópias da imagem do R01 e o R16, da DICOM do R13,
  com arquivo próprio para testar outra idade. Os `.dcm` (R12–R17) são DICOM: o Explorador do
  Windows não mostra miniatura, mas a ferramenta lê esses arquivos.
- `RESULTADOS_ESPERADOS.md`: o que a tela deve mostrar em cada caso (para conferir à mão) e,
  em cada radiografia, o hospital de onde a imagem vem;
  `resultados_esperados.json`: o mesmo em formato de máquina.

Como usar: abra o app, escolha um caso em `RESULTADOS_ESPERADOS.md`, preencha a ficha ou envie a
imagem com a idade indicada e compare a tela com o esperado (resultado, probabilidade, faixa,
alertas em destaque e notas).

Alguns casos são **erros do modelo** escolhidos de propósito (R04, R06, R07, R15): servem para
ver como a ferramenta se comporta quando erra e quais avisos aparecem.

Para regenerar tudo: `python scripts/build_test_cases.py`.

## Origem e licenças
- Fichas cardíacas: pacientes do *Heart Disease* (Cleveland), UCI Machine Learning Repository
  (Janosi, Steinbrunn, Pfisterer, Detrano, 1989), CC BY 4.0; C06–C08 são variações sintéticas.
- Radiografias pediátricas (R01–R11): Kermany, Zhang & Goldbaum (2018), *Labeled Optical
  Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data, v2,
  CC BY 4.0. Pacientes do teste oficial (metade B), que o módulo não viu no treino.
- Radiografias adultas (R12–R16, arquivos `*_rsna.dcm`; R16 é cópia do R13): RSNA Pneumonia
  Detection Challenge (imagens do NIH Clinical Center). **Não são versionadas** (regras do
  desafio); existem só na máquina onde os dados foram baixados.
- R17–R21: arquivos sintéticos (R17 e R18 reaproveitam os pixels do R02).
- R22–R25: desenhos sintéticos que não são radiografias (paisagem, veículo, planta), feitos por
  `scripts/run_gate_712.py --fase casos`; a ferramenta deve recusar a análise (7.12).
"""


def main() -> int:
    (OUT / "cardiaco").mkdir(parents=True, exist_ok=True)
    (OUT / "raio_x").mkdir(parents=True, exist_ok=True)
    hs, xs = HeartRiskService.load(), XRayService.load("cpu")
    heart = []
    for c in heart_cases():
        name = f"ficha_{c['id']}.md"
        (OUT / "cardiaco" / name).write_text(ficha(c), encoding="utf-8")
        heart.append({**c, "arquivo": name, "esperado": heart_expected(hs, c)})
    xray = []
    for cid, name, origin, (y, m), real, goal in XRAY:
        dest = OUT / "raio_x" / name
        ok = dest.is_file() if origin is None else make_source(origin, dest)
        xray.append({"id": cid, "arquivo": name, "hospital": source_site(name),
                     "idade": fmt_age(y, m), "idade_anos": y,
                     "idade_meses": m, "real": real, "objetivo": goal,
                     "local": name.endswith("_rsna.dcm"),
                     "esperado": xray_expected(xs, dest, y, m) if ok else None,
                     "esperado_hospital": xray_expected(xs, dest, y, m, DEMO_SITE)
                     if ok else None})
        print(cid, name, "ok" if ok else "ausente")
    (OUT / "LEIA-ME.md").write_text(README, encoding="utf-8")
    (OUT / "RESULTADOS_ESPERADOS.md").write_text(render_md(heart, xray), encoding="utf-8")
    (OUT / "resultados_esperados.json").write_text(json.dumps(
        {"cardiaco": heart, "raio_x": xray}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
