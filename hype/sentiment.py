"""Clasifica el sentimiento de cada post y lo agrega por jugador y semana.

Modelo: cardiffnlp/twitter-roberta-base-sentiment-latest (RoBERTa entrenado con
~124M tweets; etiquetas negativo / neutral / positivo).
score = P(positivo) - P(negativo), en [-1, 1].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import POSTS, RAW, SENTIMENT

MODELO = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SCORED = RAW / "bsky_scored.parquet"


def _limpiar(texto: str) -> str:
    # Mismo preprocesamiento que el modelo: usuarios y links anonimizados
    palabras = []
    for w in texto.split():
        if w.startswith("@") and len(w) > 1:
            w = "@user"
        elif w.startswith("http"):
            w = "http"
        palabras.append(w)
    return " ".join(palabras)


def score_posts(batch_size: int = 64) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    posts = pd.read_parquet(POSTS)
    posts = posts[posts["uri"].notna() & posts["text"].str.strip().astype(bool)]
    posts = posts.drop_duplicates(["player_id", "uri"])
    previo = pd.read_parquet(SCORED) if SCORED.exists() else pd.DataFrame(columns=["uri"])
    textos = posts.drop_duplicates("uri")
    textos = textos[~textos["uri"].isin(set(previo["uri"]))]
    print(f"Posts por clasificar: {len(textos)} (ya clasificados: {len(previo)})")

    if len(textos):
        tok = AutoTokenizer.from_pretrained(MODELO)
        model = AutoModelForSequenceClassification.from_pretrained(MODELO).eval()
        etiquetas = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
        textos = textos.iloc[textos["text"].str.len().argsort()]  # lotes de largo parecido: menos relleno
        lista = [_limpiar(t) for t in textos["text"]]
        uris = textos["uri"].to_numpy()
        nuevos = []
        with torch.inference_mode():
            for i in range(0, len(lista), batch_size):
                enc = tok(lista[i:i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")
                p = torch.softmax(model(**enc).logits, dim=-1).numpy()
                nuevos.append(pd.DataFrame({"uri": uris[i:i + batch_size],
                                            **{f"p_{e}": p[:, k] for k, e in enumerate(etiquetas)}}))
                if (i // batch_size) % 50 == 0 or i + batch_size >= len(lista):
                    pd.concat([previo, *nuevos], ignore_index=True).to_parquet(SCORED, index=False)
                    print(f"  {i + len(p)}/{len(lista)}", flush=True)
        previo = pd.concat([previo, *nuevos], ignore_index=True)
        previo.to_parquet(SCORED, index=False)

    out = posts.merge(previo, on="uri", how="inner")
    out["score"] = out["p_positive"] - out["p_negative"]
    out["label"] = out[["p_negative", "p_neutral", "p_positive"]].idxmax(axis=1).str[2:]
    return out


def aggregate(scored: pd.DataFrame) -> pd.DataFrame:
    """Agregado por jugador y semana. Solo números: sin texto ni autores."""
    scored = scored.assign(peso=np.log1p(scored["likes"] + scored["reposts"]) + 1)
    g = scored.groupby(["player_id", "week"])
    agg = pd.DataFrame({
        "posts": g.size(),
        "sentiment": g["score"].mean(),
        "sentiment_weighted": g.apply(lambda x: np.average(x["score"], weights=x["peso"]), include_groups=False),
        "share_positive": g["label"].apply(lambda s: (s == "positive").mean()),
        "share_negative": g["label"].apply(lambda s: (s == "negative").mean()),
        "engagement": g["likes"].sum() + g["reposts"].sum(),
    }).reset_index()
    agg.round(4).to_csv(SENTIMENT, index=False)
    return agg


if __name__ == "__main__":
    agg = aggregate(score_posts())
    print(agg.describe().round(3).to_string())
