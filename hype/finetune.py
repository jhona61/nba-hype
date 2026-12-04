"""Fine-tuning del RoBERTa de cardiffnlp con las etiquetas débiles confiables.

- Las clases están en el mismo orden que las del modelo original (negative, other≈neutral,
  positive), así que se reutiliza su cabeza como punto de partida.
- La entrada incluye al jugador ("Victor Wembanyama: <post>") porque la etiqueta es
  relativa a él: un mismo post puede elogiar a uno y criticar a otro.
- Los posts de la muestra de revisión humana quedan fuera del entrenamiento.
- La validación (10 % de las etiquetas débiles, agrupada por post) elige la mejor época;
  las etiquetas humanas no se tocan hasta la evaluación final.

  python -m hype.finetune            # entrena y guarda en models/hype_sentiment/
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from .paths import RAIZ
from .sentiment import MODELO as BASE, _limpiar
from .weak_labels import CLASES, POOL, VOTES

SALIDA = RAIZ / "models" / "hype_sentiment"
MAX_POR_CLASE = 1500  # CPU: ~1 h de entrenamiento
EPOCAS = 2
LR = 2e-5
BATCH = 16
MAX_LEN = 128
SEMILLA = 42


def entrada(player: str, text: str) -> str:
    return f"{player}: {_limpiar(text)}"


def _datos() -> tuple[pd.DataFrame, pd.DataFrame]:
    from .labeling import SAMPLE

    if not SAMPLE.exists():
        raise SystemExit("Arma primero la muestra de revisión (hype.labeling sample) para excluirla del entrenamiento.")
    revision = set(pd.read_csv(SAMPLE)["uri"])
    v = pd.read_parquet(VOTES).merge(pd.read_parquet(POOL)[["pid", "text"]], on="pid")
    v = v[v["confident"] & ~v["uri"].isin(revision)]
    v["y"] = v["weak_label"].map({c: k for k, c in enumerate(CLASES)})
    v = (v.sample(frac=1, random_state=SEMILLA)
          .groupby("y", group_keys=False).head(MAX_POR_CLASE))
    uris = v["uri"].drop_duplicates().sample(frac=1, random_state=SEMILLA)
    val_uris = set(uris.head(int(len(uris) * 0.1)))
    return v[~v["uri"].isin(val_uris)], v[v["uri"].isin(val_uris)]


def _orden(x: list[str], shuffle: bool, rng: np.random.Generator) -> list[np.ndarray]:
    """Lotes de textos de largo parecido (menos relleno = mucho más rápido en CPU).
    Al entrenar: se baraja, se ordena dentro de bloques de 50 lotes y se barajan los lotes."""
    largo = np.array([len(t) for t in x])
    if not shuffle:
        idx = np.argsort(largo)
        return [idx[i:i + BATCH] for i in range(0, len(idx), BATCH)]
    idx = rng.permutation(len(x))
    lotes = []
    for i in range(0, len(idx), BATCH * 50):
        bloque = idx[i:i + BATCH * 50]
        bloque = bloque[np.argsort(largo[bloque])]
        lotes += [bloque[j:j + BATCH] for j in range(0, len(bloque), BATCH)]
    return [lotes[k] for k in rng.permutation(len(lotes))]


def _batches(df: pd.DataFrame, tok, shuffle: bool, rng: np.random.Generator):
    x = [entrada(p, t) for p, t in zip(df["player"], df["text"])]
    for b in _orden(x, shuffle, rng):
        enc = tok([x[j] for j in b], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        yield enc, (df["y"].to_numpy()[b] if "y" in df else None)


def _evaluar(model, tok, df) -> dict:
    import torch
    from sklearn.metrics import accuracy_score, f1_score

    pred, ys = [], []
    with torch.inference_mode():
        for enc, y in _batches(df, tok, False, np.random.default_rng(0)):
            pred.append(model(**enc).logits.argmax(-1).numpy())
            ys.append(y)
    pred, ys = np.concatenate(pred), np.concatenate(ys)
    return {"acc": accuracy_score(ys, pred), "f1_macro": f1_score(ys, pred, average="macro")}


def train() -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(SEMILLA)
    rng = np.random.default_rng(SEMILLA)
    tr, va = _datos()
    print(f"Entrenamiento: {len(tr)} | validación: {len(va)}")
    print(tr["weak_label"].value_counts().to_string(), flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    # pesos de clase: compensan que haya menos negativos
    frec = np.bincount(tr["y"], minlength=len(CLASES))
    pesos = torch.tensor(len(tr) / (len(CLASES) * np.maximum(frec, 1)), dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=pesos)

    pasos = EPOCAS * math.ceil(len(tr) / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)

    base = _evaluar(model.eval(), tok, va)
    print(f"Época 0 (sin ajustar) val: acc {base['acc']:.3f} f1 {base['f1_macro']:.3f}", flush=True)
    historia, mejor = [{"epoca": 0, **base}], -1.0
    t0, paso = time.time(), 0
    for ep in range(1, EPOCAS + 1):
        model.train()
        for enc, y in _batches(tr, tok, True, rng):
            loss = loss_fn(model(**enc).logits, torch.tensor(y))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            paso += 1
            if paso % 50 == 0:
                print(f"  paso {paso}/{pasos} · loss {loss.item():.3f} · {time.time() - t0:.0f}s", flush=True)
        m = _evaluar(model.eval(), tok, va)
        historia.append({"epoca": ep, **m})
        print(f"Época {ep} val: acc {m['acc']:.3f} f1 {m['f1_macro']:.3f}", flush=True)
        if m["f1_macro"] > mejor:
            mejor = m["f1_macro"]
            model.config.id2label = dict(enumerate(CLASES))
            model.config.label2id = {c: k for k, c in enumerate(CLASES)}
            model.save_pretrained(SALIDA)
            tok.save_pretrained(SALIDA)
    info = {"base": BASE, "n_train": len(tr), "n_val": len(va), "epocas": EPOCAS, "lr": LR,
            "batch": BATCH, "max_por_clase": MAX_POR_CLASE, "historia": historia,
            "segundos": round(time.time() - t0)}
    (SALIDA / "train_info.json").write_text(json.dumps(info, indent=2))
    return info


def predict(players, texts, modelo=SALIDA, batch_size: int = 64) -> np.ndarray:
    """Probabilidades (n, 3) en el orden de CLASES."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelo)
    model = AutoModelForSequenceClassification.from_pretrained(modelo).eval()
    x = [entrada(p, t) for p, t in zip(players, texts)]
    orden = np.argsort([len(t) for t in x])
    out = np.zeros((len(x), len(CLASES)), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(x), batch_size):
            b = orden[i:i + batch_size]
            enc = tok([x[j] for j in b], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            out[b] = torch.softmax(model(**enc).logits, -1).numpy()
            if (i // batch_size) % 100 == 0:
                print(f"  {i}/{len(x)}", flush=True)
    return out


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
