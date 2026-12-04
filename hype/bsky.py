"""Conversación: posts públicos de Bluesky que mencionan a cada jugador (API oficial).

Credenciales: BSKY_HANDLE y BSKY_APP_PASSWORD en el archivo .env (no se sube a git).
El texto de los posts se guarda solo en data/raw/ (ignorado por git); lo que se
publica son agregados por jugador y semana, sin texto ni autores.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

from .paths import POSTS, RAIZ, RAW

PDS = "https://bsky.social/xrpc"
UA = {"User-Agent": "nba-hype/1.0 (proyecto de portafolio)"}
PAUSA_S = 0.25


class Bluesky:
    def __init__(self) -> None:
        load_dotenv(RAIZ / ".env")
        handle, password = os.getenv("BSKY_HANDLE"), os.getenv("BSKY_APP_PASSWORD")
        if not handle or not password:
            raise SystemExit("Faltan BSKY_HANDLE / BSKY_APP_PASSWORD en el archivo .env")
        r = requests.post(f"{PDS}/com.atproto.server.createSession",
                          json={"identifier": handle, "password": password}, headers=UA, timeout=30)
        if r.status_code != 200:
            raise SystemExit(f"No se pudo iniciar sesión en Bluesky ({r.status_code}). Revisa el handle y la app password.")
        self.s = requests.Session()
        self.s.headers.update({**UA, "Authorization": f"Bearer {r.json()['accessJwt']}"})

    def search(self, q: str, since: datetime, until: datetime, max_posts: int) -> list[dict]:
        posts, cursor = [], None
        while len(posts) < max_posts:
            params = {"q": q, "sort": "latest", "lang": "en", "limit": 100,
                      "since": since.isoformat().replace("+00:00", "Z"),
                      "until": until.isoformat().replace("+00:00", "Z")}
            if cursor:
                params["cursor"] = cursor
            for intento in range(5):
                r = self.s.get(f"{PDS}/app.bsky.feed.searchPosts", params=params, timeout=30)
                if r.status_code == 429:
                    espera = int(r.headers.get("ratelimit-reset", 0)) - int(time.time())
                    time.sleep(max(espera, 10))
                    continue
                break
            r.raise_for_status()
            data = r.json()
            posts.extend(data.get("posts", []))
            cursor = data.get("cursor")
            time.sleep(PAUSA_S)
            if not cursor or not data.get("posts"):
                break
        return posts[:max_posts]


def collect(players: pd.DataFrame, start: datetime, end: datetime, max_per_week: int = 300) -> pd.DataFrame:
    """Busca el nombre completo entre comillas, semana por semana (lunes a lunes, UTC)."""
    bs = Bluesky()
    RAW.mkdir(parents=True, exist_ok=True)
    previo = pd.read_parquet(POSTS) if POSTS.exists() else pd.DataFrame()
    hechos = set(zip(previo["player_id"], previo["week"])) if len(previo) else set()
    filas = []
    semanas = []
    w = start - timedelta(days=start.weekday())
    while w < end:
        semanas.append(w)
        w += timedelta(days=7)
    for i, p in enumerate(players.itertuples(), 1):
        for w in semanas:
            clave = (p.player_id, w.date().isoformat())
            if clave in hechos:
                continue
            fin = min(w + timedelta(days=7), end)
            for post in bs.search(f'"{p.player}"', w, fin, max_per_week):
                filas.append({
                    "player_id": p.player_id, "week": w.date().isoformat(), "uri": post["uri"],
                    "created_at": post["record"].get("createdAt"), "text": post["record"].get("text", ""),
                    "likes": post.get("likeCount", 0), "reposts": post.get("repostCount", 0),
                })
            # marca la semana como consultada aunque no haya posts
            filas.append({"player_id": p.player_id, "week": w.date().isoformat(), "uri": None,
                          "created_at": None, "text": None, "likes": 0, "reposts": 0})
        if i % 10 == 0 or i == len(players):
            df = pd.concat([previo, pd.DataFrame(filas)], ignore_index=True)
            df.to_parquet(POSTS, index=False)
            print(f"  {i}/{len(players)} jugadores · {df['uri'].notna().sum()} posts")
    return pd.read_parquet(POSTS)


def utc(d: str) -> datetime:
    return datetime.fromisoformat(d).replace(tzinfo=timezone.utc)


if __name__ == "__main__":
    import sys

    from .paths import PLAYERS

    # uso: python -m hype.bsky [inicio] [fin]   (fechas ISO; reanuda las semanas ya consultadas)
    inicio = utc(sys.argv[1] if len(sys.argv) > 1 else "2026-10-20")
    fin = utc(sys.argv[2]) if len(sys.argv) > 2 else datetime.now(timezone.utc)
    collect(pd.read_csv(PLAYERS, dtype={"player_id": str}), inicio, fin)
