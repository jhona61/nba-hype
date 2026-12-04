"""Universo del análisis: jugadores con rol importante en la temporada 2026-27."""
from __future__ import annotations

import pandas as pd

from .paths import PLAYER_GAMES, PLAYERS

TEMPORADA = 2027        # ESPN: 2027 = 2026-27
PREVIA = 2026
MIN_PARTIDOS = 8
MIN_MINUTOS = 24.0
MIN_PARTIDOS_PREVIA = 20


def select() -> pd.DataFrame:
    d = pd.read_csv(PLAYER_GAMES, dtype={"player_id": str, "game_id": str})
    now = d[d["season"] == TEMPORADA].groupby("player_id").agg(
        player=("player", "last"), team=("team", "last"), gp=("game_id", "size"),
        mpg=("min", "mean"), gs=("game_score", "mean"), ppg=("pts", "mean"))
    prev = d[d["season"] == PREVIA].groupby("player_id").agg(
        gp_prev=("game_id", "size"), gs_prev=("game_score", "mean"), mpg_prev=("min", "mean"))
    prev = prev[prev["gp_prev"] >= MIN_PARTIDOS_PREVIA]
    p = now[(now["gp"] >= MIN_PARTIDOS) & (now["mpg"] >= MIN_MINUTOS)].join(prev, how="left")
    p["surprise"] = p["gs"] - p["gs_prev"]  # NaN para novatos o jugadores sin temporada previa
    p = p.reset_index().sort_values("gs", ascending=False)
    p.round(3).to_csv(PLAYERS, index=False)
    return p


if __name__ == "__main__":
    p = select()
    print(f"{len(p)} jugadores ({p['gs_prev'].isna().sum()} sin temporada previa comparable)")
