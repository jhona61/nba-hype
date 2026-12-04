"""Revisión humana de las etiquetas débiles: la vara con la que se mide todo.

Muestra estratificada por etiqueta propuesta (negative / other / positive / incierta),
~20 por estrato y como máximo un post por jugador. Cada post lleva su peso
(tamaño del estrato / tamaño de la muestra) para poder dar métricas ponderadas
que representen al pool completo y no a la muestra balanceada.

La app muestra la etiqueta propuesta: Enter la confirma, 1-4 la corrige.

  python -m hype.labeling sample      # arma la muestra fija (una vez)
  python label_app.py                 # http://127.0.0.1:8765

Todo vive en data/raw/labeling/ (ignorado por git: contiene texto de posts).
Estos posts NO se usan para entrenar.
"""
from __future__ import annotations

import csv
import json
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from .paths import RAW
from .weak_labels import POOL, VOTES

DIR = RAW / "labeling"
SAMPLE = DIR / "review_sample.csv"
LABELS = DIR / "review_labels.csv"
ETIQUETAS = ("positive", "negative", "other", "unsure")
POR_ESTRATO = 20
SEMILLA = 7


def sample(por_estrato: int = POR_ESTRATO, seed: int = SEMILLA) -> pd.DataFrame:
    if SAMPLE.exists():
        raise SystemExit(f"La muestra ya existe ({SAMPLE}). Bórrala a mano si de verdad quieres rehacerla.")
    v = pd.read_parquet(VOTES).merge(pd.read_parquet(POOL)[["pid", "text"]], on="pid")
    v["stratum"] = v["weak_label"].where(v["confident"], "uncertain")
    partes = []
    for s, g in v.groupby("stratum"):
        g = g.sample(frac=1, random_state=seed)
        uno = g.drop_duplicates("player_id")  # un post por jugador si alcanza
        elegidos = pd.concat([uno, g.drop(uno.index)]).head(por_estrato)
        partes.append(elegidos.assign(weight=len(g) / len(elegidos)))
    m = pd.concat(partes).sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    m.insert(0, "id", range(1, len(m) + 1))
    DIR.mkdir(parents=True, exist_ok=True)
    m[["id", "pid", "player_id", "player", "week", "uri", "text", "weak_label", "weak_conf",
       "stratum", "weight"]].to_csv(SAMPLE, index=False)
    print(f"Muestra de revisión: {len(m)} posts de {m['player_id'].nunique()} jugadores")
    print(m["stratum"].value_counts().to_string())
    return m


def labels() -> pd.DataFrame:
    """Última etiqueta por id (las correcciones sobrescriben)."""
    if not LABELS.exists():
        return pd.DataFrame(columns=["id", "pid", "label", "ts"])
    return pd.read_csv(LABELS).drop_duplicates("id", keep="last").reset_index(drop=True)


def reviewed() -> pd.DataFrame:
    """Muestra + etiqueta humana (solo los revisados)."""
    m = pd.read_csv(SAMPLE, dtype={"player_id": str})
    return m.merge(labels()[["id", "label"]], on="id").rename(columns={"label": "human"})


# --------------------------------------------------------------------------- app

_lock = threading.Lock()
_HTML = Path(__file__).with_name("labeling.html")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, _HTML.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/items":
            items = pd.read_csv(SAMPLE, dtype={"player_id": str})
            lab = labels().set_index("id")["label"].to_dict()
            data = [{"id": int(r.id), "player": r.player, "week": r.week, "text": r.text,
                     "proposed": r.weak_label, "confident": r.stratum != "uncertain",
                     "conf": round(float(r.weak_conf), 2), "label": lab.get(int(r.id))}
                    for r in items.itertuples()]
            self._send(200, json.dumps(data).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/api/label":
            return self._send(404, b"not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        item_id, label = int(body.get("id", 0)), body.get("label")
        if label not in ETIQUETAS:
            return self._send(400, b"bad label", "text/plain")
        items = pd.read_csv(SAMPLE).set_index("id")
        if item_id not in items.index:
            return self._send(400, b"bad id", "text/plain")
        with _lock:
            nuevo = not LABELS.exists()
            with LABELS.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if nuevo:
                    w.writerow(["id", "pid", "label", "ts"])
                w.writerow([item_id, int(items.loc[item_id, "pid"]), label,
                            datetime.now(timezone.utc).isoformat(timespec="seconds")])
        self._send(200, b'{"ok":true}', "application/json")


def serve(port: int = 8765) -> None:
    if not SAMPLE.exists():
        raise SystemExit("Primero arma la muestra: python -m hype.labeling sample")
    srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)  # solo local
    print(f"App de revisión en http://127.0.0.1:{port}  (Ctrl+C para salir)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    if sys.argv[1:2] == ["sample"]:
        sample()
    else:
        serve()
