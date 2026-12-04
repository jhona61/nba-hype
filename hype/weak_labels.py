"""Supervisión débil: varias fuentes ruidosas votan la etiqueta de cada (post, jugador).

Clases (mismo orden que el modelo de cardiffnlp, para reutilizar su cabeza al ajustar):
  0 negative -> opinión negativa sobre el juego del jugador
  1 other    -> no es una opinión sobre su juego (noticia, lesión, fantasy, otro tema)
  2 positive -> opinión positiva sobre su juego

Funciones de etiquetado (LF): cada una vota una clase o se abstiene (-1).
  lexico_pos / lexico_neg  jerga NBA
  noticia                  lesiones, traspasos, contratos, rumores
  fantasy                  fantasy, apuestas, props, listas de proyecciones
  marcador                 resultados y líneas de estadísticas sin juicio
  zero_shot                facebook/bart-large-mnli con hipótesis sobre el jugador
  cardiff                  modelo genérico de sentimiento (neutral -> other); vota, pero
                           una etiqueta solo es confiable si otra LF la respalda

Los votos se combinan con un label model de Dawid-Skene (EM): estima la matriz de
confusión de cada LF —incluida su tasa de abstención por clase— sin etiquetas
humanas, y da una probabilidad posterior por clase. Si la probabilidad máxima no
llega a UMBRAL, el post queda "incierto" y no entra al entrenamiento.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .paths import PLAYERS, POSTS, RAW

CLASES = ["negative", "other", "positive"]
NEG, OTHER, POS, ABST = 0, 1, 2, -1
K = len(CLASES)

DIR = RAW / "weak"
POOL = DIR / "pool.parquet"
ZERO_SHOT = DIR / "zero_shot.parquet"
VOTES = DIR / "weak_labels.parquet"

POOL_POR_JUGADOR = 40   # tope por jugador: que las estrellas no dominen, y BART-large en CPU es lento
UMBRAL = 0.80
PREC_REGLAS = 0.85  # supuesto explícito; la revisión humana mide la precisión real de cada regla
SEMILLA = 42


def _re(*pats: str, flags: int = re.IGNORECASE) -> re.Pattern:
    # grupos sin captura: solo importa si hay coincidencia
    return re.compile("|".join(re.sub(r"\((?!\?)", "(?:", p) for p in pats), flags)


LEX_POS = _re(
    r"cheat ?code", r"\bcook(ing|in'?)\b", r"\blet (him|bro) cook\b", r"\bnasty\b", r"\bfilthy\b",
    r"\bkiller\b", r"\bgoat\b", "🐐", r"\b(he'?s|is|that'?s|was) him\b", r"built different",
    r"\bhe'?s different\b", r"\belite\b", r"\bunstoppable\b", r"\bunguardable\b", r"\bbeast\b",
    r"\bdomina(nt|ted|ting)\b", r"\bclutch\b", r"\bsuperstar\b", r"\bbucket ?getter\b",
    r"\bballin[g']?\b", r"\bon fire\b", "🔥", r"\bmvp (level|caliber|play|szn|season)\b",
    r"\bincredible\b", r"\bunreal\b", r"\bspecial\b", r"\bgenerational\b", r"\bsensational\b",
)
LEX_HIM = re.compile(r"\bHIM\b")  # "he's HIM" en mayúsculas
LEX_NEG = _re(
    r"\bwashed\b", r"\bbrick(s|ed|ing)?\b", r"\bchok(e|ed|es|er|ing)\b", r"\boverrated\b",
    r"\bfraud\b", r"\bbums?\b", r"\btrash\b", "🗑", "🤡", r"\bterrible\b", r"\bawful\b",
    r"\bhorrible\b", r"\bpathetic\b", r"\bdisappoint(ing|ment)\b", r"\bsucks?\b", r"\bstinks?\b",
    r"\bcan'?t (shoot|guard|defend|hit|finish)\b", r"\bliability\b", r"\bselfish\b",
    r"\b(he'?s|is) cooked\b", r"\boverpaid\b", r"\bno heart\b", r"\bdisgrace(ful)?\b",
)
NOTICIA = _re(
    r"\binjur(y|ed|ies)\b", r"\bout for\b", r"\bruled out\b", r"\b(questionable|doubtful|day-to-day)\b",
    r"\b(won'?t|will not) play\b", r"\bsidelined\b", r"\bmri\b", r"\b(sprain|strain|surgery|fracture)",
    r"\b(hamstring|ankle|knee|calf|achilles|concussion)\b", r"\btrade[ds]?\b", r"\btrading\b",
    r"\bsign(s|ed)\b", r"\bcontract\b", r"\bextension\b", r"\bfree agen(t|cy)\b", r"\bmax deal\b",
    r"\brumou?rs?\b", r"\breportedly\b", r"\bsources?\b", r"\bbreaking\b", r"\baccording to\b",
    r"\bsuspen(ded|sion)\b", r"\bfined\b", r"\blineup\b", r"\bstarting five\b",
)
FANTASY = _re(
    r"\bfantasy\b", r"\bdfs\b", r"\bdraftkings\b", r"\bfanduel\b", r"\bprizepicks\b", r"\bunderdog fantasy\b",
    r"\b(player|prop) props?\b", r"\bprop bets?\b", r"\bparlay\b", r"\bover/under\b", r"\bo/u\b", r"\bodds\b",
    r"\bbetting\b", r"\bsportsbook\b", r"\b(best|top|nba|daily|free|my|lock) (bets?|picks?|plays?)\b",
    r"\bprojected\b", r"\bprojections?\b", r"[+-]\d{3}\b", r"\d+\.5\b", r"\d+\+ (points|pts|rebounds|assists)\b",
)
# marcadores y líneas de estadísticas (bots de resultados): "Alex Sarr: 25 pts, 9 reb" / "HOU 147 WSH 119"
MARCADOR = _re(
    r"\b\d+\s?(pts|reb|ast|stl|blk)\b", r"\b\d+ points?, \d+ (rebounds|assists)\b",
    r"(?-i:\b[A-Z]{2,4} \d{2,3},? [A-Z]{2,4} \d{2,3}\b)", r"\bfinal score\b", r"\bbox ?score\b",
    r"\b\d+-\d+ (fg|from the field|from three|from 3)\b", r"\b\d+/\d+ (fg|from the field|from three|from 3|3pt)\b",
)


def lf_reglas(textos: pd.Series) -> pd.DataFrame:
    t = textos.fillna("")
    pos = t.str.contains(LEX_POS) | t.str.contains(LEX_HIM)
    return pd.DataFrame({
        "lexico_pos": np.where(pos, POS, ABST),
        "lexico_neg": np.where(t.str.contains(LEX_NEG), NEG, ABST),
        "noticia": np.where(t.str.contains(NOTICIA), OTHER, ABST),
        "fantasy": np.where(t.str.contains(FANTASY), OTHER, ABST),
        "marcador": np.where(t.str.contains(MARCADOR), OTHER, ABST),
    }, index=textos.index)


# --------------------------------------------------------------------------- pool

def build_pool(por_jugador: int = POOL_POR_JUGADOR, seed: int = SEMILLA) -> pd.DataFrame:
    """Subconjunto de pares (post, jugador) sobre el que corren todas las LF.

    El zero-shot con BART-large en CPU es lento; no hace falta etiquetar todo para entrenar.
    """
    posts = pd.read_parquet(POSTS)
    posts = posts[posts["uri"].notna()].copy()
    posts["text"] = posts["text"].fillna("").str.strip()
    posts = posts[posts["text"].str.len() >= 20]
    posts = posts.drop_duplicates(["player_id", "uri"]).drop_duplicates(["player_id", "text"])
    nombres = pd.read_csv(PLAYERS, dtype={"player_id": str}).set_index("player_id")["player"]
    posts["player"] = posts["player_id"].map(nombres)
    pool = (posts.sample(frac=1, random_state=seed)
                 .groupby("player_id", group_keys=False).head(por_jugador)
                 .reset_index(drop=True))
    pool.insert(0, "pid", range(len(pool)))  # id del par (post, jugador)
    DIR.mkdir(parents=True, exist_ok=True)
    pool[["pid", "player_id", "player", "week", "uri", "created_at", "text", "likes", "reposts"]].to_parquet(POOL, index=False)
    print(f"Pool: {len(pool)} pares de {pool['player_id'].nunique()} jugadores")
    return pool


# --------------------------------------------------------------------------- zero-shot

ZS_MODELO = "facebook/bart-large-mnli"


def _hipotesis(player: str) -> tuple[str, str, str]:
    """Dos preguntas NLI en lugar de un softmax entre tres hipótesis.

    Con tres hipótesis compitiendo, "no es opinión" casi nunca ganaba (25 de 3216 pares):
    noticias y picks salían como opiniones. Ahora:
      1) ¿es una opinión?      entailment vs. contradiction de la 1.ª hipótesis
      2) ¿buena o mala?        softmax de entailment entre la 2.ª y la 3.ª
    Formulación elegida entre 4 variantes con 16 ejemplos escritos a mano (no con la revisión).
    """
    return (f"This is a personal opinion about {player}.",
            f"{player} played well.", f"{player} played badly.")


def _p_entail(logits, ent: int, contra: int):
    """P(entailment) normalizada solo contra 'contradiction' (como el modo multi_label del pipeline)."""
    import torch
    return torch.softmax(logits[:, [contra, ent]], dim=-1)[:, 1]


def zero_shot(pool: pd.DataFrame, batch_size: int = 16) -> pd.DataFrame:
    """P(opinión) y P(elogio | opinión) -> probabilidades de las tres clases. Con caché."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    previo = pd.read_parquet(ZERO_SHOT) if ZERO_SHOT.exists() else pd.DataFrame(columns=["pid"])
    if len(previo) and "zs_p_opinion" not in previo:
        previo = pd.DataFrame(columns=["pid"])  # caché de la formulación anterior: no sirve
    falta = pool[~pool["pid"].isin(set(previo["pid"]))]
    falta = falta.iloc[falta["text"].str.len().argsort()]  # lotes de largo parecido: menos relleno
    print(f"Zero-shot por calcular: {len(falta)} (en caché: {len(previo)})", flush=True)
    if not len(falta):
        return previo
    tok = AutoTokenizer.from_pretrained(ZS_MODELO)
    model = AutoModelForSequenceClassification.from_pretrained(ZS_MODELO).eval()
    ent, contra = model.config.label2id["entailment"], model.config.label2id["contradiction"]
    filas = []
    with torch.inference_mode():
        for i in range(0, len(falta), batch_size):
            b = falta.iloc[i:i + batch_size]
            prem, hyp = [], []
            for t, p in zip(b["text"], b["player"]):
                for h in _hipotesis(p):
                    prem.append(t)
                    hyp.append(h)
            enc = tok(prem, hyp, padding=True, truncation="only_first", max_length=128, return_tensors="pt")
            lg = model(**enc).logits.reshape(len(b), 3, -1)
            op = _p_entail(lg[:, 0], ent, contra).numpy()
            el = torch.softmax(lg[:, 1:, ent], dim=-1)[:, 0].numpy()
            filas.append(pd.DataFrame({"pid": b["pid"].values, "zs_p_opinion": op, "zs_p_praise": el,
                                       "zs_negative": op * (1 - el), "zs_other": 1 - op, "zs_positive": op * el}))
            if (i // batch_size) % 25 == 0:
                pd.concat([previo, *filas], ignore_index=True).to_parquet(ZERO_SHOT, index=False)
                print(f"  {i + len(b)}/{len(falta)}", flush=True)
    out = pd.concat([previo, *filas], ignore_index=True)
    out.to_parquet(ZERO_SHOT, index=False)
    return out


# --------------------------------------------------------------------------- label model

class DawidSkene:
    """Label model sin supervisión. Cada LF j tiene una matriz conf[j][k, v] = P(voto v | clase k),
    donde v incluye la abstención (columna K). Modelar la abstención es lo que hace informativas
    a las LF de una sola clase (p. ej. el léxico positivo casi nunca vota cuando el post es negativo).
    """

    def __init__(self, iters: int = 100, suavizado: float = 1.0, anclas: dict[int, float] | None = None) -> None:
        # anclas: {índice de LF: precisión fija}. Para LF de una sola clase (las reglas) la precisión
        # no se aprende: si los modelos cometen errores correlacionados (p. ej. los dos leen un
        # marcador "Magic win!" como elogio), EM sin anclas se los cree y arrastra a las reglas.
        self.iters, self.a, self.anclas = iters, suavizado, anclas or {}

    def _anclar(self, V: np.ndarray, emite: np.ndarray) -> None:
        for j, p in self.anclas.items():
            (c,) = np.flatnonzero(emite[j, :K])
            pi = self.prior[c]
            r = pi * (1 - p) / (p * (1 - pi))          # P(vota c | k≠c) / P(vota c | c) que da precisión p
            cov = V[:, j, c].mean()
            a = min(cov / (pi + r * (1 - pi)), 0.999 / max(1.0, r))
            self.conf[j] = 1e-6
            self.conf[j, :, c] = a * r
            self.conf[j, c, c] = a
            self.conf[j, :, K] = 1 - self.conf[j, :, c]
            self.conf[j] /= self.conf[j].sum(axis=1, keepdims=True)

    @staticmethod
    def _onehot(L: np.ndarray) -> np.ndarray:
        n, m = L.shape
        V = np.zeros((n, m, K + 1))
        idx = np.where(L == ABST, K, L)
        V[np.arange(n)[:, None], np.arange(m)[None, :], idx] = 1
        return V

    def _posterior(self, V: np.ndarray) -> np.ndarray:
        logp = np.log(self.prior)[None, :] + np.einsum("njv,jkv->nk", V, np.log(self.conf))
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p / p.sum(axis=1, keepdims=True)

    def fit(self, L: np.ndarray) -> "DawidSkene":
        V = self._onehot(L)
        emite = V.sum(axis=0) > 0  # (m, K+1): qué votos produce cada LF alguna vez
        # inicio: voto mayoritario (sin abstenciones), uniforme si nadie vota
        T = V[:, :, :K].sum(axis=1) + 1e-3
        T /= T.sum(axis=1, keepdims=True)
        for _ in range(self.iters):
            self.prior = (T.sum(axis=0) + self.a) / (len(T) + K * self.a)
            # suavizado solo sobre votos que la LF puede emitir (el léxico positivo nunca vota "negative")
            cnt = np.einsum("nk,njv->jkv", T, V) + self.a * emite[:, None, :] + 1e-6
            # sesgo hacia la diagonal: una LF debe acertar más de lo que falla (rompe la simetría)
            for k in range(K):
                cnt[:, k, k] += self.a * 5 * emite[:, k]
            self.conf = cnt / cnt.sum(axis=2, keepdims=True)
            self._anclar(V, emite)
            T_new = self._posterior(V)
            if np.abs(T_new - T).max() < 1e-5:
                T = T_new
                break
            T = T_new
        return self

    def predict_proba(self, L: np.ndarray) -> np.ndarray:
        return self._posterior(self._onehot(L))

    def resumen(self, nombres: list[str]) -> pd.DataFrame:
        """Precisión estimada de cada LF cuando vota (P(clase verdadera = voto | voto))."""
        filas = []
        for j, n in enumerate(nombres):
            joint = self.prior[:, None] * self.conf[j][:, :K]  # P(k, v)
            votos = joint.sum(axis=0)
            prec = np.diag(joint) / np.maximum(votos, 1e-12)
            cobertura = 1 - (self.prior * self.conf[j][:, K]).sum()
            filas.append({"lf": n, "cobertura": cobertura,
                          **{f"prec_{c}": (prec[k] if votos[k] > 1e-3 else np.nan) for k, c in enumerate(CLASES)}})
        return pd.DataFrame(filas)


def votos_modelo(probs: np.ndarray, minimo: float) -> np.ndarray:
    v = probs.argmax(axis=1)
    return np.where(probs.max(axis=1) >= minimo, v, ABST)


def build(umbral: float = UMBRAL) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .sentiment import SCORED

    pool = pd.read_parquet(POOL)
    zs = pd.read_parquet(ZERO_SHOT)
    cf = pd.read_parquet(SCORED)[["uri", "p_negative", "p_neutral", "p_positive"]].drop_duplicates("uri")
    d = pool.merge(zs, on="pid").merge(cf, on="uri", how="left")
    if d["p_neutral"].isna().any():
        raise SystemExit("Faltan probabilidades de cardiffnlp: corre primero hype.sentiment")

    votos = lf_reglas(d["text"])
    votos["zero_shot"] = votos_modelo(d[[f"zs_{c}" for c in CLASES]].to_numpy(), 0.5)
    votos["cardiff"] = votos_modelo(d[["p_negative", "p_neutral", "p_positive"]].to_numpy(), 0.5)
    lfs = list(votos.columns)
    L = votos.to_numpy()

    reglas = [j for j, f in enumerate(lfs) if f not in ("zero_shot", "cardiff")]
    lm = DawidSkene(anclas={j: PREC_REGLAS for j in reglas}).fit(L)
    P = lm.predict_proba(L)
    d = pd.concat([d, votos.add_prefix("lf_")], axis=1)
    for k, c in enumerate(CLASES):
        d[f"weak_{c}"] = P[:, k]
    d["weak_label"] = np.array(CLASES)[P.argmax(axis=1)]
    d["weak_conf"] = P.max(axis=1)
    # cardiff vota, pero no tiene la última palabra: una etiqueta confiable necesita el
    # respaldo de al menos otra LF (zero-shot o una regla) que vote lo mismo
    otras = L[:, [j for j, f in enumerate(lfs) if f != "cardiff"]]
    d["respaldo"] = (otras == P.argmax(axis=1)[:, None]).any(axis=1)
    d["confident"] = (d["weak_conf"] >= umbral) & d["respaldo"]
    d.drop(columns=["text"]).to_parquet(VOTES, index=False)

    res = lm.resumen(lfs)
    print("Label model (precisión estimada por LF, sin etiquetas humanas):")
    print(res.round(3).to_string(index=False))
    print(f"\nPrior de clases: " + ", ".join(f"{c} {p:.1%}" for c, p in zip(CLASES, lm.prior)))
    print(f"Confiables (≥{umbral:.0%}): {d['confident'].mean():.1%} de {len(d)}")
    print(d[d["confident"]]["weak_label"].value_counts().to_string())
    return d, res


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["pool"]:
        build_pool()
    elif sys.argv[1:2] == ["zeroshot"]:
        zero_shot(pd.read_parquet(POOL))
    else:
        build()
