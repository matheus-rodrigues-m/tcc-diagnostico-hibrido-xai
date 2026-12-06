"""Etapa 7.8c.1: validação local de um módulo de raio-X e limiar por hospital (D5C.13).

**Por quê.** A Fase 5C mostrou que um módulo pode ordenar bem os casos de um hospital novo e
mesmo assim errar o limiar (5C.3: no limiar do Kermany, sensibilidade 0,088 no VinDr), porque a
escala da margem muda com o aparelho e a população (Zech et al. 2018, p. 11). Validação externa
única não basta: cada hospital precisa medir o modelo nos seus próprios casos antes de usar e de
tempos em tempos (Youssef et al. 2023; Abgrall et al. 2024, Tabela 1, p. 5).

**Procedimento** (regra congelada em `CRITERIA_FILE` antes de qualquer dado):
1. amostra rotulada do hospital, com no mínimo `MIN_POS` positivos e `MIN_NEG` negativos
   (piso usual para validação externa: Vergouwe et al. 2005; Collins et al. 2016); abaixo disso,
   "amostra insuficiente";
2. AUC do módulo na amostra (o modelo não é ajustado; IC por *bootstrap* de pacientes);
3. limiar local = maior margem com sensibilidade ≥ 0,90 na amostra (como na 5C.2e). Como o
   limiar é escolhido nas mesmas imagens, a sensibilidade e a especificidade são medidas por
   **validação cruzada** (5 *folds* estratificados e agrupados por paciente): o limiar de cada
   *fold* sai das outras 4 partes e decide a parte que ficou de fora;
4. recalibração logística da probabilidade, p = σ(a + b · margem) (Steyerberg 2019, cap. 20;
   Van Calster et al. 2019), avaliada pela mesma validação cruzada;
5. veredito pela régua da 5.9d/5.9e: "serve" se AUC ≥ 0,90 e, na validação cruzada,
   sensibilidade ≥ 0,85 e especificidade ≥ 0,70; senão "não serve";
6. perfil do hospital: limiar local, recalibração, taxa esperada de alertas (para o
   monitoramento) e o SHA-256 do manifesto do módulo validado. Módulo trocado → perfil inválido
   (Sculley et al. 2015, p. 7: limiares ficam inválidos quando o modelo muda).

O detector de domínio (7.8b) não muda: a fração fora do domínio e a AUC dentro dele são
relatadas, e o que a ferramenta faz com um hospital validado fica para a 7.8c.2.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from tcc_diag.paths import METRICS_DIR, MODELS_DIR
from tcc_diag.vision import evaluation as V
from tcc_diag.vision import pooled_probe as PP

CRITERIA_FILE = METRICS_DIR / "78c_criterios_validacao_local.json"
SITES_DIR: Path = MODELS_DIR / "hospitais"
MIN_POS = MIN_NEG = 100
SENS_TARGET = 0.90
N_FOLDS = 5
CV_SEED = 42
N_BOOT = 2000
BOOT_SEED = 0
AUC_OK, SENS_OK, SPEC_OK = 0.90, 0.85, 0.70
MONITOR_WINDOW = 100
MONITOR_ALPHA = 0.01


def _br(v: float) -> str:
    return f"{v:.2f}".replace(".", ",")


CRITERIA = {
    "etapa": "7.8c.1",
    "base": "D5C.13 (gate da 5C.3): S4 (limiar) vira limiar por hospital na 7.8c; o módulo da "
            "ferramenta não é ajustado, só o limiar e a probabilidade exibida",
    "amostra": f"rotulada, do próprio hospital, com ≥ {MIN_POS} positivos e ≥ {MIN_NEG} "
               "negativos; abaixo disso o veredito é 'amostra insuficiente' e nada é gravado "
               "como perfil (Vergouwe et al. 2005; Collins et al. 2016)",
    "discriminacao": f"AUC da margem do módulo na amostra, IC 95% por bootstrap de pacientes "
                     f"({N_BOOT}, semente {BOOT_SEED}; sem ID de paciente, cada imagem é um "
                     "paciente)",
    "limiar_local": f"maior margem com sensibilidade ≥ {_br(SENS_TARGET)} na amostra inteira "
                    "(gravado no perfil)",
    "ponto_de_operacao": f"medido por validação cruzada: {N_FOLDS} folds estratificados e "
                         f"agrupados por paciente (semente {CV_SEED}); em cada fold, o limiar "
                         "sai das outras partes pela mesma regra e decide a parte de fora; "
                         "sensibilidade e especificidade das decisões fora do fold, com IC por "
                         "bootstrap de pacientes",
    "probabilidade": "recalibração logística p = σ(a + b·margem) ajustada na amostra inteira "
                     "(gravada no perfil); Brier e ECE da calibração original do módulo e da "
                     "local, esta pela mesma validação cruzada",
    "veredito": f"'serve' se AUC ≥ {_br(AUC_OK)} e, na validação cruzada, sensibilidade ≥ "
                f"{_br(SENS_OK)} e especificidade ≥ {_br(SPEC_OK)} (régua da 5.9d/5.9e); senão "
                "'não serve'",
    "dominio": "fração da amostra fora do domínio (detector da 7.8b) e AUC dentro e fora; "
               "relatado, não muda o veredito nem o detector (decisão na 7.8c.2)",
    "monitoramento": f"taxa esperada de alertas = fração da amostra com margem ≥ limiar local; "
                     f"em operação, janelas de {MONITOR_WINDOW} exames: alerta se o número de "
                     f"positivos sai do intervalo binomial de {1 - MONITOR_ALPHA:.0%} "
                     "(Sculley et al. 2015, §7, p. 7)",
    "perfil": "JSON por hospital e módulo em models/hospitais/, com o SHA-256 do manifesto do "
              "módulo validado e da lista de rótulos e margens; módulo diferente → perfil "
              "recusado",
    "demonstracoes": {
        "kermany_b": "metade B do teste do Kermany (312 imagens, pacientes agrupados) com o "
                     "módulo pediátrico: hospital de origem, onde se espera 'serve'; margens já "
                     "gravadas na 5.9b",
        "vindr_dev": "treino e validação do VinDr-PCXR na população da tarefa, imagens que o "
                     "módulo pediátrico (coorte_54c) nunca viu: hospital novo, onde se espera "
                     "'não serve' (AUC 0,698 no teste)",
        "transporte_no_vindr": "descritivo: limiar local do vindr_dev aplicado ao teste do "
                               "VinDr (já gasto, T45; não decide nada), para ver se um limiar "
                               "local viaja dentro do mesmo hospital",
    },
}


ADDENDUM_FILE = METRICS_DIR / "78c2_criterios_adendo.json"
TARGET_RANGE = (0.80, 0.99)

ADDENDUM = {
    "etapa": "7.8c.2",
    "base": "gate da 7.8c.1 ('Aprovado, pode seguir com a 7.8c.2 e as recomendações'); "
            "complementa 78c_criterios_validacao_local.json sem mudar nada dele",
    "sensibilidade_alvo": f"padrão {_br(SENS_TARGET)}; o hospital pode escolher outra entre "
                          f"{_br(TARGET_RANGE[0])} e {_br(TARGET_RANGE[1])} ao rodar a validação "
                          "(escolha clínica dele), sempre antes de ver o resultado; a meta usada "
                          "fica gravada no perfil e vale para o limiar e para a validação cruzada",
    "ferramenta_sem_perfil": "sem hospital escolhido, a ferramenta funciona como antes (limiar e "
                             "probabilidade do treino do módulo); com hospital escolhido mas sem "
                             "perfil para o módulo da idade, idem, com um aviso",
    "perfil_serve": "limiar local e probabilidade recalibrada σ(a + b·margem) do perfil; os "
                    "demais avisos e o detector de domínio continuam iguais",
    "perfil_nao_serve": "o modelo não roda e nenhuma leitura é mostrada: só o aviso de que a "
                        "validação local reprovou o módulo naquele hospital, com o motivo",
    "detector_de_dominio": "inalterado, inclusive em hospital que 'serve' (afrouxar exigiria "
                           "nova medida)",
    "monitoramento": f"contagem só na memória do servidor (nada gravado, D7.18), por hospital "
                     f"e módulo: a cada {MONITOR_WINDOW} exames com leitura, o número de "
                     "leituras positivas é comparado com a faixa binomial do perfil; fora da "
                     "faixa, aviso nos resultados seguintes até a próxima janela",
    "perfil_invalido": "perfil validado com outro manifesto do módulo é recusado na carga e "
                       "aparece como problema no estado da ferramenta",
}


# ------------------------------------------------------------------ peças do procedimento


def sufficient(y) -> dict:
    y = np.asarray(y).astype(int)
    pos, neg = int(y.sum()), int((y == 0).sum())
    return {"positivos": pos, "negativos": neg, "ok": pos >= MIN_POS and neg >= MIN_NEG}


def _groups(groups, n: int) -> np.ndarray:
    return np.arange(n) if groups is None else np.asarray(groups)


def cross_fitted(y, m, groups=None, *, k: int = N_FOLDS, seed: int = CV_SEED,
                 target: float = SENS_TARGET) -> dict:
    """Decisões fora do fold: em cada fold, o limiar sai das outras partes."""
    y, m = np.asarray(y).astype(int), np.asarray(m, float)
    g = _groups(groups, len(y))
    alert = np.zeros(len(y), bool)
    fold = np.full(len(y), -1)
    thr = []
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    for i, (tr, te) in enumerate(cv.split(m, y, g)):
        t = PP.sens_threshold(y[tr], m[tr], target)
        alert[te] = m[te] >= t
        fold[te] = i
        thr.append(float(t))
    return {"alerta": alert, "fold": fold, "limiares": thr}


def recalibration(y, m) -> tuple[float, float]:
    """(a, b) de p = σ(a + b·margem), sem penalização."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(m, float).reshape(-1, 1), np.asarray(y).astype(int))
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def _calib(y, p) -> dict:
    y = np.asarray(y).astype(int)
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(V.ece(y, p))}


def cross_fitted_recalibration(y, m, fold) -> np.ndarray:
    """Probabilidade recalibrada fora do fold (mesmos folds do limiar)."""
    y, m = np.asarray(y).astype(int), np.asarray(m, float)
    p = np.zeros(len(y))
    for f in np.unique(fold):
        te = fold == f
        a, b = recalibration(y[~te], m[~te])
        p[te] = 1 / (1 + np.exp(-(a + b * m[te])))
    return p


def verdict(auc: float, sens: float, spec: float, enough: bool) -> str:
    if not enough:
        return "amostra insuficiente"
    return "serve" if auc >= AUC_OK and sens >= SENS_OK and spec >= SPEC_OK else "não serve"


def alert_band(rate: float, n: int = MONITOR_WINDOW, alpha: float = MONITOR_ALPHA
               ) -> tuple[int, int]:
    """Intervalo de positivos esperado numa janela de n exames (binomial)."""
    return int(binom.ppf(alpha / 2, n, rate)), int(binom.ppf(1 - alpha / 2, n, rate))


def monitor(n_positive: int, n: int, rate: float, alpha: float = MONITOR_ALPHA) -> dict:
    lo, hi = alert_band(rate, n, alpha)
    return {"positivos": int(n_positive), "janela": int(n), "esperado": [lo, hi],
            "alerta": bool(n_positive < lo or n_positive > hi)}


# ------------------------------------------------------------------ avaliação completa


def check_target(target: float) -> float:
    if not TARGET_RANGE[0] <= target <= TARGET_RANGE[1]:
        raise ValueError(f"sensibilidade-alvo fora de {TARGET_RANGE}: {target}")
    return float(target)


def evaluate(y, m, *, T: float, module_threshold: float, groups=None, inside=None,
             target: float = SENS_TARGET) -> dict:
    """Relatório da validação local (só agregados). `m`: margem do módulo (média das redes);
    `T`: temperatura do módulo; `inside`: dentro do domínio (detector da 7.8b), opcional;
    `target`: sensibilidade-alvo do hospital (padrão 0,90; adendo da 7.8c.2)."""
    target = check_target(target)
    y, m = np.asarray(y).astype(int), np.asarray(m, float)
    g = _groups(groups, len(y))
    enough = sufficient(y)
    rep = {"n": int(len(y)), "pacientes": int(len(np.unique(g))), **enough,
           "prevalencia": float(y.mean()), "sensibilidade_alvo": target}
    if y.sum() < 2 or (y == 0).sum() < 2:
        return rep | {"veredito": verdict(0, 0, 0, False)}
    boots = V.group_bootstrap_indices(g, N_BOOT, BOOT_SEED)
    auc = float(roc_auc_score(y, m))
    lo, hi = V.bootstrap_ci(lambda ix: roc_auc_score(y[ix], m[ix]), boots)
    rep["auc"] = {"auc": auc, "ic95": [float(lo), float(hi)]}
    rep["limiar_do_modulo"] = {"limiar": module_threshold,
                               **PP.operating_point(y, m, module_threshold)}
    t_local = PP.sens_threshold(y, m, target)
    cf = cross_fitted(y, m, groups, target=target)
    a = cf["alerta"]
    sens = float(a[y == 1].mean())
    spec = float((~a[y == 0]).mean())
    s_ci = V.bootstrap_ci(lambda ix: a[ix][y[ix] == 1].mean(), boots)
    e_ci = V.bootstrap_ci(lambda ix: (~a[ix][y[ix] == 0]).mean(), boots)
    rep["limiar_local"] = {
        "limiar": float(t_local), "regra": f"maior margem com sensibilidade ≥ {_br(target)}",
        "na_amostra_inteira_otimista": PP.operating_point(y, m, t_local),
        "validacao_cruzada": {"sensibilidade": sens, "sens_ic95": [float(v) for v in s_ci],
                              "especificidade": spec, "esp_ic95": [float(v) for v in e_ci],
                              "limiares_dos_folds": cf["limiares"]}}
    ra, rb = recalibration(y, m)
    p_mod = 1 / (1 + np.exp(-m / T))
    rep["probabilidade"] = {"recalibracao": {"a": ra, "b": rb},
                            "original_do_modulo": _calib(y, p_mod),
                            "local_validacao_cruzada": _calib(
                                y, cross_fitted_recalibration(y, m, cf["fold"]))}
    if inside is not None:
        ins = np.asarray(inside, bool)
        rep["dominio"] = {"fora": float(1 - ins.mean())}
        for k, sel in (("auc_dentro", ins), ("auc_fora", ~ins)):
            ok = y[sel].sum() >= 10 and (y[sel] == 0).sum() >= 10
            rep["dominio"][k] = float(roc_auc_score(y[sel], m[sel])) if ok else None
    rate = float(np.mean(m >= t_local))
    rep["monitoramento"] = {"taxa_esperada_de_alertas": rate, "janela": MONITOR_WINDOW,
                            "intervalo_de_positivos": list(alert_band(rate))}
    rep["veredito"] = verdict(auc, sens, spec, enough["ok"])
    return rep


# ------------------------------------------------------------------ perfil do hospital


def sample_sha256(y, m, groups=None) -> str:
    h = hashlib.sha256()
    for a in (np.asarray(y, np.float64), np.asarray(m, np.float64)):
        h.update(np.ascontiguousarray(a).tobytes())
    if groups is not None:
        h.update("\n".join(map(str, groups)).encode("utf-8"))
    return h.hexdigest()


def profile(site: str, module: str, module_manifest_sha: str, report: dict,
            sample_sha: str, display: str | None = None) -> dict:
    """Perfil do hospital (só se a amostra for suficiente)."""
    if not report.get("ok"):
        raise ValueError("amostra insuficiente: perfil não é gravado")
    return {"hospital": site, "nome": display or site, "modulo": module, "criado_em":
            datetime.now().isoformat(timespec="seconds"),
            "modulo_manifesto_sha256": module_manifest_sha, "amostra_sha256": sample_sha,
            "veredito": report["veredito"], "usar_no_hospital": report["veredito"] == "serve",
            "sensibilidade_alvo": report["sensibilidade_alvo"],
            "limiar_local": report["limiar_local"]["limiar"],
            "recalibracao": report["probabilidade"]["recalibracao"],
            "monitoramento": report["monitoramento"],
            "resumo": {"n": report["n"], "positivos": report["positivos"],
                       "auc": report["auc"]["auc"],
                       "sens_validacao_cruzada":
                           report["limiar_local"]["validacao_cruzada"]["sensibilidade"],
                       "esp_validacao_cruzada":
                           report["limiar_local"]["validacao_cruzada"]["especificidade"]},
            "criterios": CRITERIA_FILE.name}


def profile_path(site: str, module: str, root: Path = SITES_DIR) -> Path:
    return Path(root) / f"{site}_{module}.json"


def save_profile(prof: dict, root: Path = SITES_DIR) -> Path:
    p = profile_path(prof["hospital"], prof["modulo"], root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(prof, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_profile(site: str, module: str, module_manifest_sha: str,
                 root: Path = SITES_DIR) -> dict:
    """Recusa perfil validado com outro módulo (Sculley et al. 2015, p. 7)."""
    prof = json.loads(profile_path(site, module, root).read_text(encoding="utf-8"))
    if prof["modulo_manifesto_sha256"] != module_manifest_sha:
        raise RuntimeError(f"perfil de {site} foi validado com outro {module}: refaça a "
                           "validação local")
    return prof


def load_profiles(manifest_sha: dict[str, str], root: Path = SITES_DIR
                  ) -> tuple[dict[tuple[str, str], dict], list[dict]]:
    """Todos os perfis de `root`: ({(hospital, módulo): perfil}, problemas). Perfil de módulo
    desconhecido ou validado com outro manifesto vai para os problemas, não para o uso."""
    ok, bad = {}, []
    for p in sorted(Path(root).glob("*.json")) if Path(root).is_dir() else []:
        try:
            prof = json.loads(p.read_text(encoding="utf-8"))
            key = (prof["hospital"], prof["modulo"])
            if prof["modulo"] not in manifest_sha:
                raise RuntimeError(f"módulo desconhecido: {prof['modulo']}")
            if prof["modulo_manifesto_sha256"] != manifest_sha[prof["modulo"]]:
                raise RuntimeError("validado com outro modelo: refaça a validação local")
            ok[key] = prof
        except (OSError, KeyError, ValueError, RuntimeError) as e:
            bad.append({"arquivo": p.name, "motivo": str(e)})
    return ok, bad


# ------------------------------------------------------------------ monitoramento em operação


class AlertMonitor:
    """Contagem, só na memória, das leituras positivas por (hospital, módulo), em janelas de
    `window` exames; a última janela fechada é comparada com a faixa do perfil (Sculley et al.
    2015, §7). Nada é gravado (D7.18)."""

    def __init__(self, window: int = MONITOR_WINDOW, alpha: float = MONITOR_ALPHA):
        self.window, self.alpha = window, alpha
        self._lock = threading.Lock()
        self._state: dict[tuple[str, str], dict] = {}

    def add(self, key: tuple[str, str], positive: bool, rate: float) -> dict:
        with self._lock:
            st = self._state.setdefault(key, {"exames": 0, "positivos_janela": 0,
                                              "na_janela": 0, "ultima": None})
            st["exames"] += 1
            st["na_janela"] += 1
            st["positivos_janela"] += int(bool(positive))
            if st["na_janela"] == self.window:
                st["ultima"] = monitor(st["positivos_janela"], self.window, rate, self.alpha)
                st["na_janela"] = st["positivos_janela"] = 0
            return self.state(key, rate)

    def state(self, key: tuple[str, str], rate: float) -> dict:
        st = self._state.get(key, {"exames": 0, "positivos_janela": 0, "na_janela": 0,
                                   "ultima": None})
        lo, hi = alert_band(rate, self.window, self.alpha)
        return {"exames": st["exames"], "janela": self.window, "faixa_esperada": [lo, hi],
                "janela_atual": {"exames": st["na_janela"], "positivos": st["positivos_janela"]},
                "ultima_janela": st["ultima"],
                "alerta": bool(st["ultima"] and st["ultima"]["alerta"])}
