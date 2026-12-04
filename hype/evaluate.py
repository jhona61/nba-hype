"""Evaluación contra la revisión humana.

Compara, sobre los posts revisados (sin los marcados "no sé"):
  - label model (etiquetas débiles): acuerdo con el humano, total y solo en los confiables
  - zero-shot (BART-MNLI) solo
  - cardiffnlp genérico (neutral -> other)
  - RoBERTa ajustado con etiquetas débiles

Métricas en la muestra y ponderadas por estrato (la muestra está balanceada por
etiqueta propuesta; el peso la lleva a la proporción real del pool). IC 95 % por
bootstrap estratificado. Solo se guardan números.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .finetune import SALIDA, predict
from .labeling import reviewed
from .paths import PROCESSED
from .sentiment import SCORED
from .weak_labels import CLASES, POOL, VOTES, ZERO_SHOT

SALIDA_EVAL = PROCESSED / "model_eval.json"
N_BOOT = 2000


def _metricas(y, p, w) -> dict:
    return {"acc": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro", labels=CLASES, zero_division=0),
            "acc_pond": accuracy_score(y, p, sample_weight=w),
            "f1_macro_pond": f1_score(y, p, average="macro", labels=CLASES, sample_weight=w, zero_division=0)}


def _ic(y, p, w, estrato, rng) -> dict:
    y, p, w, estrato = map(np.asarray, (y, p, w, estrato))
    grupos = [np.where(estrato == s)[0] for s in np.unique(estrato)]
    acc, f1 = [], []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(g, len(g)) for g in grupos])
        acc.append(accuracy_score(y[i], p[i], sample_weight=w[i]))
        f1.append(f1_score(y[i], p[i], average="macro", labels=CLASES, sample_weight=w[i], zero_division=0))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]
    return {"acc_pond_ic95": q(acc), "f1_macro_pond_ic95": q(f1)}


def run() -> dict:
    r = reviewed()
    r = r[r["human"] != "unsure"].copy()
    v = pd.read_parquet(VOTES)[["pid"] + [c for c in pd.read_parquet(VOTES).columns if c.startswith("lf_")]]
    r = r.merge(pd.read_parquet(ZERO_SHOT), on="pid").merge(v, on="pid")
    cf = pd.read_parquet(SCORED).drop_duplicates("uri")
    r = r.merge(cf[["uri", "p_negative", "p_neutral", "p_positive"]], on="uri", how="left")

    preds = {
        "label_model": r["weak_label"],
        "zero_shot": pd.Series(np.array(CLASES)[r[[f"zs_{c}" for c in CLASES]].to_numpy().argmax(1)], index=r.index),
        "cardiff_generico": pd.Series(np.array(CLASES)[r[["p_negative", "p_neutral", "p_positive"]].to_numpy().argmax(1)], index=r.index),
    }
    if SALIDA.exists():
        P = predict(r["player"], r["text"])
        preds["roberta_ajustado"] = pd.Series(np.array(CLASES)[P.argmax(1)], index=r.index)

    rng = np.random.default_rng(0)
    res = {"n_revisados": int(len(r)), "n_no_se": int((reviewed()["human"] == "unsure").sum()),
           "distribucion_humana": r["human"].value_counts().to_dict(), "modelos": {}}
    for nombre, p in preds.items():
        m = _metricas(r["human"], p, r["weight"])
        m.update(_ic(r["human"], p, r["weight"], r["stratum"], rng))
        m["f1_por_clase"] = dict(zip(CLASES, f1_score(r["human"], p, average=None, labels=CLASES, zero_division=0).round(3).tolist()))
        res["modelos"][nombre] = {k: (round(x, 3) if isinstance(x, float) else x) for k, x in m.items()}

    # matrices de confusión (filas: humano, columnas: modelo)
    res["confusion"] = {n: pd.crosstab(r["human"], p).reindex(index=CLASES, columns=CLASES, fill_value=0).values.tolist()
                        for n, p in preds.items()}
    # diferencia pareada ajustado - genérico (mismos posts en cada remuestreo)
    if "roberta_ajustado" in preds:
        y, w, est = (np.asarray(x) for x in (r["human"], r["weight"], r["stratum"]))
        a, b = np.asarray(preds["roberta_ajustado"]), np.asarray(preds["cardiff_generico"])
        grupos = [np.where(est == s)[0] for s in np.unique(est)]
        rng2, dacc, df1 = np.random.default_rng(1), [], []
        for _ in range(N_BOOT):
            i = np.concatenate([rng2.choice(g, len(g)) for g in grupos])
            dacc.append(accuracy_score(y[i], a[i], sample_weight=w[i]) - accuracy_score(y[i], b[i], sample_weight=w[i]))
            df1.append(f1_score(y[i], a[i], average="macro", labels=CLASES, sample_weight=w[i], zero_division=0)
                       - f1_score(y[i], b[i], average="macro", labels=CLASES, sample_weight=w[i], zero_division=0))
        q = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
        res["ajustado_menos_generico"] = {
            "acc_pond": round(res["modelos"]["roberta_ajustado"]["acc_pond"] - res["modelos"]["cardiff_generico"]["acc_pond"], 3),
            "acc_pond_ic95": q(dacc), "p_mejora_acc": round(float(np.mean(np.array(dacc) > 0)), 3),
            "f1_macro_pond": round(res["modelos"]["roberta_ajustado"]["f1_macro_pond"] - res["modelos"]["cardiff_generico"]["f1_macro_pond"], 3),
            "f1_macro_pond_ic95": q(df1), "p_mejora_f1": round(float(np.mean(np.array(df1) > 0)), 3),
            "aciertos_solo_ajustado": int(((a == y) & (b != y)).sum()), "aciertos_solo_generico": int(((b == y) & (a != y)).sum()),
        }

    conf = r[r["stratum"] != "uncertain"]
    res["etiquetado_debil"] = {
        "acuerdo_en_confiables": round(accuracy_score(conf["human"], conf["weak_label"]), 3),
        "acuerdo_en_confiables_pond": round(accuracy_score(conf["human"], conf["weak_label"], sample_weight=conf["weight"]), 3),
        "n_confiables_revisados": int(len(conf)),
        "acuerdo_en_inciertos": round(accuracy_score(r.loc[r["stratum"] == "uncertain", "human"],
                                                     r.loc[r["stratum"] == "uncertain", "weak_label"]), 3),
        "cobertura_pool": round(float(pd.read_parquet(VOTES)["confident"].mean()), 3),
        "acuerdo_por_estrato": {s: round(float((g["human"] == g["weak_label"]).mean()), 3) for s, g in r.groupby("stratum")},
    }
    # precisión real de cada LF cuando vota
    lfs = {}
    for c in [c for c in r.columns if c.startswith("lf_")]:
        vota = r[c] >= 0
        if vota.any():
            lfs[c[3:]] = {"votos": int(vota.sum()),
                          "precision": round(float((np.array(CLASES)[r.loc[vota, c]] == r.loc[vota, "human"]).mean()), 3)}
    res["lfs"] = lfs
    SALIDA_EVAL.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
