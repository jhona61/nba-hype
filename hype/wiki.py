"""Atención: vistas diarias del artículo de Wikipedia (en inglés) de cada jugador.

El cruce ESPN → Wikipedia sale de Wikidata (propiedad P3685, "ESPN NBA player ID").
"""
from __future__ import annotations

import time
from datetime import date, timedelta
from urllib.parse import quote, unquote

import pandas as pd
import requests

from .paths import WIKI

UA = {"User-Agent": "nba-hype/1.0 (proyecto de portafolio)"}
SPARQL = """SELECT ?espn ?article WHERE {
  ?p wdt:P3685 ?espn . ?article schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> . }"""


def espn_to_wiki() -> dict[str, str]:
    r = requests.get("https://query.wikidata.org/sparql", params={"query": SPARQL},
                     headers={**UA, "Accept": "application/sparql-results+json"}, timeout=90)
    r.raise_for_status()
    return {b["espn"]["value"]: unquote(b["article"]["value"].rsplit("/wiki/", 1)[1])
            for b in r.json()["results"]["bindings"]}


def pageviews(article: str, start: date, end: date) -> pd.DataFrame:
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
           f"{quote(article, safe='')}/daily/{start:%Y%m%d}/{end:%Y%m%d}")
    for intento in range(6):
        r = requests.get(url, headers=UA, timeout=30)
        time.sleep(0.5)
        if r.status_code != 429:
            break
        time.sleep(int(r.headers.get("retry-after", 0)) or 5 * 2 ** intento)
    if r.status_code == 404:
        return pd.DataFrame()
    r.raise_for_status()
    return pd.DataFrame([{"date": i["timestamp"][:8], "views": i["views"]} for i in r.json()["items"]])


def download(player_ids: list[str], start: date, end: date) -> pd.DataFrame:
    mapa = espn_to_wiki()
    partes = []
    for pid in player_ids:
        art = mapa.get(pid)
        if not art:
            print(f"  sin artículo de Wikipedia para {pid}")
            continue
        pv = pageviews(art, start, end)
        if len(pv):
            pv["player_id"], pv["article"] = pid, art
            partes.append(pv)
    df = pd.concat(partes, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.date
    df.to_csv(WIKI, index=False)
    print(f"Wikipedia: {df['player_id'].nunique()} jugadores, {len(df)} filas")
    return df


if __name__ == "__main__":
    import sys

    from .paths import PLAYERS

    # uso: python -m hype.wiki [inicio] [fin]   (fechas ISO; por defecto 2025-10-01 a ayer)
    inicio = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2025, 10, 1)
    fin = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today() - timedelta(days=1)
    ids = pd.read_csv(PLAYERS, dtype={"player_id": str})["player_id"].tolist()
    download(ids, inicio, fin)
