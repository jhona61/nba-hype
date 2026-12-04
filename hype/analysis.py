"""Hype vs realidad: atención y opinión en redes frente al rendimiento real.

Preguntas:
  1. Atención: ¿quién recibe más (o menos) atención de la que su rendimiento explica?
     índice de atención = promedio de z(log vistas Wikipedia) y z(log posts en Bluesky),
     regresado sobre z(Game Score); el residuo es la "brecha de exposición".
  2. Opinión: ¿el sentimiento sigue el nivel del jugador o la sorpresa (vs. la temporada pasada)?
     sentimiento neto ~ z(Game Score) + z(sorpresa), con IC por bootstrap.
  3. Reacción partido a partido (dentro de cada jugador): ¿el sentimiento después de un
     partido sigue a ese Game Score? ¿el sentimiento previo lo anticipa?

Sentimiento neto = (E[positivos] - E[negativos]) / (E[positivos] + E[negativos]),
con conteos esperados a partir de las probabilidades del modelo (no del argmax).
Los posts "no es opinión" (noticias, lesiones, fantasy) no cuentan para el sentimiento.

  python -m hype.analysis roberta_ajustado     # ganador -> data/processed/analysis.json
  python -m hype.analysis cardiff_generico     # robustez -> data/processed/analysis_cardiff_generico.json
Solo agregados: sin texto ni autores. --rescore vuelve a clasificar los posts.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .paths import PLAYER_GAMES, PLAYERS, POSTS, PROCESSED, RAW, WIKI
from .weak_labels import CLASES

GANADOR = "roberta_ajustado"   # elegido en hype.evaluate contra la revisión humana


def _final(modelo: str):
    return RAW / f"posts_scored_{modelo}.parquet"


def _salida(modelo: str):
    # el ganador va a analysis.json; el otro, a analysis_<modelo>.json (chequeo de robustez)
    return PROCESSED / ("analysis.json" if modelo == GANADOR else f"analysis_{modelo}.json")
INICIO = pd.Timestamp("2026-10-20", tz="UTC")
MIN_OPINIONES = 25      # por jugador, para el análisis de temporada
MIN_OPINIONES_PARTIDO = 5
N_BOOT = 2000


def pares() -> pd.DataFrame:
    posts = pd.read_parquet(POSTS)
    posts = posts[posts["uri"].notna()].copy()
    posts["text"] = posts["text"].fillna("").str.strip()
    posts = posts[posts["text"].str.len() >= 20]
    posts = posts.drop_duplicates(["player_id", "uri"]).drop_duplicates(["player_id", "text"])
    nombres = pd.read_csv(PLAYERS, dtype={"player_id": str}).set_index("player_id")["player"]
    posts["player"] = posts["player_id"].map(nombres)
    return posts.reset_index(drop=True)


def score_all(modelo: str) -> pd.DataFrame:
    p = pares()
    if modelo == "roberta_ajustado":
        from .finetune import predict
        P = predict(p["player"], p["text"])
    elif modelo == "cardiff_generico":
        from .sentiment import SCORED
        cf = pd.read_parquet(SCORED).drop_duplicates("uri").set_index("uri")
        P = cf.loc[p["uri"], ["p_negative", "p_neutral", "p_positive"]].to_numpy()
    else:
        raise SystemExit(f"Modelo desconocido: {modelo}")
    out = p.drop(columns=["text"]).copy()
    for k, c in enumerate(CLASES):
        out[f"p_{c}"] = P[:, k]
    out["modelo"] = modelo
    out.to_parquet(_final(modelo), index=False)
    return out


# --------------------------------------------------------------------------- helpers

def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def _sin_nan(x):
    """NaN no es JSON válido (la web lo rechaza): -> null."""
    if isinstance(x, dict):
        return {k: _sin_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sin_nan(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _neto(g: pd.DataFrame) -> float:
    pos, neg = g["p_positive"].sum(), g["p_negative"].sum()
    return (pos - neg) / (pos + neg) if pos + neg > 0 else np.nan


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    X1 = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(X1, y, rcond=None)[0]


def _boot_ols(y, X, rng) -> list[list[float]]:
    n, b = len(y), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        b.append(_ols(y[i], X[i])[1:])
    b = np.array(b)
    return [[round(float(np.percentile(b[:, j], 2.5)), 3), round(float(np.percentile(b[:, j], 97.5)), 3)]
            for j in range(b.shape[1])]


def _boot_corr(x, y, rng) -> list[float]:
    x, y, n = np.asarray(x), np.asarray(y), len(x)
    c = [np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    return [round(float(np.nanpercentile(c, 2.5)), 3), round(float(np.nanpercentile(c, 97.5)), 3)]


def _partial_within(df: pd.DataFrame, x: str, y: str, w: str, rng) -> dict:
    """Correlación dentro de jugador (ambas variables centradas por jugador), IC por bootstrap de jugadores."""
    d = df.copy()
    for c in (x, y):
        d[c + "_dm"] = d[c] - d.groupby("player_id")[c].transform("mean")
    d = d[d.groupby("player_id")["player_id"].transform("size") >= 3]

    def corr(dd):
        return float(np.corrcoef(dd[x + "_dm"], dd[y + "_dm"])[0, 1])

    jug = d["player_id"].unique()
    grupos = {j: g for j, g in d.groupby("player_id")}
    boot = []
    for _ in range(N_BOOT):
        s = rng.choice(jug, len(jug))
        boot.append(corr(pd.concat([grupos[j] for j in s])))
    return {"r": round(corr(d), 3), "ic95": [round(float(np.nanpercentile(boot, 2.5)), 3),
                                            round(float(np.nanpercentile(boot, 97.5)), 3)],
            "n_partidos": int(len(d)), "n_jugadores": int(len(jug))}


# --------------------------------------------------------------------------- análisis

def run(modelo: str = GANADOR) -> dict:
    rng = np.random.default_rng(42)
    s = pd.read_parquet(_final(modelo))
    s["ts"] = pd.to_datetime(s["created_at"], utc=True, errors="coerce", format="ISO8601")
    s = s[s["ts"] >= INICIO]
    pl = pd.read_csv(PLAYERS, dtype={"player_id": str})
    wiki = pd.read_csv(WIKI, dtype={"player_id": str}, parse_dates=["date"])
    wiki = wiki[wiki["date"] >= INICIO.tz_localize(None)]

    # ---- 1. temporada por jugador
    g = s.groupby("player_id")
    por_jug = pd.DataFrame({
        "posts": g.size(),
        "opiniones": g.apply(lambda x: x["p_positive"].sum() + x["p_negative"].sum(), include_groups=False),
        "share_opinion": g.apply(lambda x: (x["p_positive"] + x["p_negative"]).mean(), include_groups=False),
        "sentimiento": g.apply(_neto, include_groups=False),
    })
    por_jug["wiki_diarias"] = wiki.groupby("player_id")["views"].mean()
    p = pl.set_index("player_id").join(por_jug, how="inner").reset_index()
    p["atencion"] = (_z(np.log(p["wiki_diarias"])) + _z(np.log(p["posts"]))) / 2
    b = _ols(p["atencion"].to_numpy(), _z(p["gs"]).to_numpy()[:, None])
    p["brecha"] = p["atencion"] - (b[0] + b[1] * _z(p["gs"]))
    r_att = float(np.corrcoef(p["atencion"], p["gs"])[0, 1])

    # ---- 2. sentimiento: nivel vs sorpresa
    q = p[(p["opiniones"] >= MIN_OPINIONES) & p["surprise"].notna()].copy()
    X = np.column_stack([_z(q["gs"]), _z(q["surprise"])])
    y = q["sentimiento"].to_numpy()
    coef = _ols(y, X)
    ic = _boot_ols(y, X, rng)
    sent = {
        "n_jugadores": int(len(q)),
        "corr_nivel": round(float(np.corrcoef(q["sentimiento"], q["gs"])[0, 1]), 3),
        "corr_nivel_ic95": _boot_corr(q["sentimiento"], q["gs"], rng),
        "corr_sorpresa": round(float(np.corrcoef(q["sentimiento"], q["surprise"])[0, 1]), 3),
        "corr_sorpresa_ic95": _boot_corr(q["sentimiento"], q["surprise"], rng),
        "regresion": {"beta_nivel": round(float(coef[1]), 3), "beta_nivel_ic95": ic[0],
                      "beta_sorpresa": round(float(coef[2]), 3), "beta_sorpresa_ic95": ic[1],
                      "nota": "sentimiento neto ~ z(Game Score) + z(sorpresa); betas en puntos de sentimiento por 1 DE"},
    }

    # ---- 3. partido a partido
    pg = pd.read_csv(PLAYER_GAMES, dtype={"player_id": str, "game_id": str})
    pg = pg[(pg["season"] == 2027) & pg["player_id"].isin(p["player_id"])].copy()
    pg["tip"] = pd.to_datetime(pg["date_utc"], utc=True)
    s_by = {j: d.sort_values("ts") for j, d in s.groupby("player_id")}
    filas = []
    for r in pg.itertuples():
        d = s_by.get(r.player_id)
        if d is None:
            continue
        # después: desde ~el final del partido (tip + 2.5 h) hasta 24 h más; antes: 24 h previas al tip
        desp = d[(d["ts"] > r.tip + pd.Timedelta(hours=2.5)) & (d["ts"] <= r.tip + pd.Timedelta(hours=26.5))]
        ant = d[(d["ts"] > r.tip - pd.Timedelta(hours=24)) & (d["ts"] <= r.tip)]
        op_d = desp["p_positive"].sum() + desp["p_negative"].sum()
        op_a = ant["p_positive"].sum() + ant["p_negative"].sum()
        filas.append({"player_id": r.player_id, "game_score": r.game_score, "tip": r.tip,
                      "sent_despues": _neto(desp) if op_d >= MIN_OPINIONES_PARTIDO else np.nan,
                      "sent_antes": _neto(ant) if op_a >= MIN_OPINIONES_PARTIDO else np.nan,
                      "posts_despues": len(desp)})
    gm = pd.DataFrame(filas)
    reaccion = _partial_within(gm.dropna(subset=["sent_despues"]), "game_score", "sent_despues", "posts_despues", rng)
    anticipa = _partial_within(gm.dropna(subset=["sent_antes"]), "sent_antes", "game_score", "posts_despues", rng)
    volumen = _partial_within(gm.assign(lp=np.log1p(gm["posts_despues"])), "game_score", "lp", "posts_despues", rng)

    # ---- serie semanal de toda la liga (para el gráfico)
    s["semana"] = s["ts"].dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    semanal = (s.groupby("semana")
                .apply(lambda x: pd.Series({"posts": len(x), "sentimiento": _neto(x),
                                            "share_opinion": (x["p_positive"] + x["p_negative"]).mean()}),
                       include_groups=False).reset_index())

    cols = ["player", "team", "gp", "gs", "gs_prev", "surprise", "posts", "opiniones", "share_opinion",
            "sentimiento", "wiki_diarias", "atencion", "brecha"]
    out = {
        "modelo": s["modelo"].iloc[0],
        "periodo": [str(s["ts"].min().date()), str(s["ts"].max().date())],
        "totales": {"jugadores": int(len(p)), "posts": int(len(s)),
                    "share_opinion": round(float((s["p_positive"] + s["p_negative"]).mean()), 3),
                    "sentimiento_liga": round(float(_neto(s)), 3)},
        "atencion": {"corr_atencion_rendimiento": round(r_att, 3),
                     "corr_ic95": _boot_corr(p["atencion"], p["gs"], rng),
                     "sobreexpuestos": p.nlargest(10, "brecha")[cols].round(3).to_dict("records"),
                     "subexpuestos": p.nsmallest(10, "brecha")[cols].round(3).to_dict("records")},
        "sentimiento": sent,
        "partidos": {"reaccion_gs_a_sentimiento": reaccion, "anticipacion_sentimiento_a_gs": anticipa,
                     "reaccion_gs_a_volumen": volumen,
                     "ventanas": "después: tip+2.5h a tip+26.5h · antes: 24h previas al tip · mín. 5 opiniones esperadas"},
        "semanal": [{"semana": str(r.semana.date()), "posts": int(r.posts), "sentimiento": round(float(r.sentimiento), 3),
                     "share_opinion": round(float(r.share_opinion), 3)} for r in semanal.itertuples()],
        "jugadores": p[cols + ["player_id"]].round(3).replace({np.nan: None}).to_dict("records"),
    }
    _salida(modelo).write_text(json.dumps(_sin_nan(out), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    modelo = sys.argv[1] if len(sys.argv) > 1 else GANADOR
    if not _final(modelo).exists() or "--rescore" in sys.argv:
        score_all(modelo)
    res = run(modelo)
    print(json.dumps({k: v for k, v in res.items() if k not in ("jugadores", "semanal")}, indent=2, ensure_ascii=False)[:4000])
