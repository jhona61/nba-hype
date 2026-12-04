"""Resumen para la página del portafolio: solo agregados (sin texto de posts ni autores).

  python -m hype.export_web ../Portafolio/data/nba-hype.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .paths import PROCESSED

TOP = 5


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def build() -> dict:
    a = json.loads((PROCESSED / "analysis.json").read_text(encoding="utf-8"))
    g = json.loads((PROCESSED / "analysis_cardiff_generico.json").read_text(encoding="utf-8"))
    e = json.loads((PROCESSED / "model_eval.json").read_text(encoding="utf-8"))

    def jug(p):
        return {"player": p["player"], "team": p["team"], "gs": _r(p["gs"], 1), "atencion": _r(p["atencion"], 2),
                "brecha": _r(p["brecha"], 2), "posts": p["posts"], "wiki": round(p["wiki_diarias"] or 0),
                "sentimiento": _r(p["sentimiento"], 2), "opiniones": round(p["opiniones"] or 0)}

    modelos = {k: {"acc": m["acc_pond"], "acc_ic": m["acc_pond_ic95"], "f1": m["f1_macro_pond"],
                   "f1_ic": m["f1_macro_pond_ic95"], "f1_clase": m["f1_por_clase"]}
               for k, m in e["modelos"].items()}
    return {
        "modelo": a["modelo"],
        "periodo": a["periodo"],
        "totales": a["totales"],
        "evaluacion": {"n": e["n_revisados"], "modelos": modelos, "diferencia": e["ajustado_menos_generico"],
                       "debil": e["etiquetado_debil"]},
        "atencion": {"r": a["atencion"]["corr_atencion_rendimiento"], "ic": a["atencion"]["corr_ic95"],
                     "sobre": [jug(p) for p in a["atencion"]["sobreexpuestos"][:TOP]],
                     "sub": [jug(p) for p in a["atencion"]["subexpuestos"][:TOP]],
                     "puntos": [jug(p) for p in a["jugadores"]]},
        "sentimiento": a["sentimiento"],
        "partidos": a["partidos"],
        "semanal": a["semanal"],
        "robustez_generico": {"sentimiento_liga": g["totales"]["sentimiento_liga"],
                              "corr_nivel": g["sentimiento"]["corr_nivel"],
                              "corr_sorpresa": g["sentimiento"]["corr_sorpresa"],
                              "reaccion": g["partidos"]["reaccion_gs_a_sentimiento"]["r"],
                              "anticipacion": g["partidos"]["anticipacion_sentimiento_a_gs"]["r"]},
    }


if __name__ == "__main__":
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else PROCESSED / "web.json"
    destino.write_text(json.dumps(build(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {destino}")
