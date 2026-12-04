from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"            # datos crudos (no se suben a git: incluye texto de posts)
PROCESSED = RAIZ / "data" / "processed"  # agregados por jugador/semana (sí se publican)

PLAYER_GAMES = PROCESSED / "player_games.csv"
PLAYERS = PROCESSED / "players.csv"
WIKI = PROCESSED / "wiki_pageviews.csv"
POSTS = RAW / "bsky_posts.parquet"
SENTIMENT = PROCESSED / "player_week_sentiment.csv"
