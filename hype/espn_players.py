"""Estadísticas por jugador y partido desde la API pública de ESPN ("la realidad").

Uso:  python -m hype.espn_players 2026 2027
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .paths import PLAYER_GAMES, PROCESSED

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
_s = requests.Session()
_s.headers.update({"User-Agent": "nba-hype/1.0 (proyecto de portafolio)"})
PAUSA_S = 0.35
WORKERS = 4


def _get(path: str, params: dict | None = None, intentos: int = 4) -> dict:
    for i in range(intentos):
        try:
            r = _s.get(f"{BASE}/{path}", params=params, timeout=30)
            if r.status_code == 200:
                time.sleep(PAUSA_S)
                return r.json()
            if r.status_code == 404:
                raise LookupError(path)
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f"No se pudo obtener {path}")


def season_games(season: int) -> list[dict]:
    """Partidos terminados de temporada regular (ESPN: 2027 = 2026-27)."""
    teams = _get("teams")["sports"][0]["leagues"][0]["teams"]
    juegos = {}
    for t in teams:
        data = _get(f"teams/{t['team']['id']}/schedule", {"season": season, "seasontype": 2})
        for ev in data.get("events", []):
            comp = ev["competitions"][0]
            if comp["status"]["type"].get("completed"):
                juegos[ev["id"]] = {"game_id": ev["id"], "date_utc": ev["date"]}
    return sorted(juegos.values(), key=lambda g: g["date_utc"])


def _split(v: str) -> tuple[float, float]:
    a, b = v.split("-")
    return float(a), float(b)


def player_rows(game: dict, season: int) -> list[dict]:
    data = _get("summary", {"event": game["game_id"]})
    filas = []
    for team in data["boxscore"].get("players", []):
        bloque = team["statistics"][0]
        keys = bloque["keys"]
        for a in bloque["athletes"]:
            if a.get("didNotPlay") or not a.get("stats"):
                continue
            s = dict(zip(keys, a["stats"]))
            try:
                minutos = float(s["minutes"])
            except (ValueError, KeyError):
                continue
            if minutos <= 0:
                continue
            fgm, fga = _split(s["fieldGoalsMade-fieldGoalsAttempted"])
            f3m, f3a = _split(s["threePointFieldGoalsMade-threePointFieldGoalsAttempted"])
            ftm, fta = _split(s["freeThrowsMade-freeThrowsAttempted"])
            filas.append({
                "game_id": game["game_id"], "season": season, "date_utc": game["date_utc"],
                "player_id": str(a["athlete"]["id"]), "player": a["athlete"]["displayName"],
                "team": team["team"]["abbreviation"], "starter": bool(a.get("starter")),
                "min": minutos, "pts": float(s["points"]), "fgm": fgm, "fga": fga, "fg3m": f3m, "fg3a": f3a,
                "ftm": ftm, "fta": fta, "reb": float(s["rebounds"]), "oreb": float(s["offensiveRebounds"]),
                "dreb": float(s["defensiveRebounds"]), "ast": float(s["assists"]), "stl": float(s["steals"]),
                "blk": float(s["blocks"]), "tov": float(s["turnovers"]), "pf": float(s["fouls"]),
                "plus_minus": float(str(s["plusMinus"]).replace("+", "") or 0),
            })
    return filas


def game_score(df: pd.DataFrame) -> pd.Series:
    """Game Score de Hollinger: resume el impacto de un jugador en un partido en un solo número."""
    return (df.pts + 0.4 * df.fgm - 0.7 * df.fga - 0.4 * (df.fta - df.ftm) + 0.7 * df.oreb + 0.3 * df.dreb
            + df.stl + 0.7 * df.ast + 0.7 * df.blk - 0.4 * df.pf - df.tov)


def main(seasons: list[int]) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PLAYER_GAMES, dtype={"game_id": str, "player_id": str}) if PLAYER_GAMES.exists() else pd.DataFrame()
    for season in seasons:
        juegos = season_games(season)
        vistos = set(df["game_id"]) if len(df) else set()
        pendientes = [g for g in juegos if g["game_id"] not in vistos]
        print(f"{season}: {len(juegos)} partidos terminados, {len(pendientes)} por descargar")

        def bajar(g):
            try:
                return player_rows(g, season)
            except (LookupError, KeyError, ValueError) as e:
                print(f"  ! {g['game_id']}: {e}")
                return []

        nuevas = []
        with ThreadPoolExecutor(WORKERS) as pool:
            for i, filas in enumerate(pool.map(bajar, pendientes), 1):
                nuevas.extend(filas)
                if i % 100 == 0:
                    print(f"  {i}/{len(pendientes)}")
        if nuevas:
            df = pd.concat([df, pd.DataFrame(nuevas)], ignore_index=True)
        df["game_score"] = game_score(df).round(2)
        df = df.drop_duplicates(["game_id", "player_id"]).sort_values(["date_utc", "game_id"])
        df.to_csv(PLAYER_GAMES, index=False)
        print(f"  guardado: {len(df)} filas")


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [2026, 2027])
