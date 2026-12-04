# Hype vs realidad — NBA 2026-27 (NLP)

¿La conversación sobre un jugador sigue a lo que hace en la cancha, o va por su cuenta?
Este proyecto cruza tres fuentes para 160 jugadores con rol importante en el arranque de
la temporada 2026-27 (20 oct – 26 nov 2026):

| Dimensión | Fuente | Medida |
|---|---|---|
| **Realidad** | API pública de ESPN (box scores) | Game Score de Hollinger por partido |
| **Atención** | Wikipedia (API de pageviews; cruce ESPN → Wikipedia vía Wikidata P3685) | vistas diarias del artículo |
| **Opinión** | Bluesky (API oficial AT Protocol, `searchPosts`) | sentimiento de 43,586 posts en inglés |

El núcleo del proyecto es el clasificador de opinión: un RoBERTa ajustado **sin etiquetar
datos a mano para entrenar**, con supervisión débil, y evaluado contra una revisión humana.

---

## Resultados

**1. La atención sigue al rendimiento, con excepciones claras.** El índice de atención
(promedio de z(log vistas en Wikipedia) y z(log posts)) correlaciona r = 0.69
(IC 95 % 0.60–0.76) con el Game Score. El residuo es la *brecha de exposición*:

- Sobreexpuestos (más atención de la que su rendimiento explica): LeBron James, Yaxel
  Lendeborg (novato), Draymond Green, LaMelo Ball, Klay Thompson.
- Subexpuestos: Day'Ron Sharpe, Naji Marshall, Trey Murphy III, Isaac Okoro, Collin
  Gillespie. Entre las estrellas destaca Alperen Sengun (Game Score 20.9, brecha −0.99 DE).
  Luguentz Dort también aparece, pero en parte por un artefacto de búsqueda (ver
  Limitaciones).

**2. La opinión premia más la sorpresa que el nivel.** Entre 122 jugadores con ≥25
opiniones, el sentimiento neto correlaciona con el Game Score (r = 0.28, IC 0.16–0.40) y
algo más con la *sorpresa* frente a su temporada anterior (r = 0.37, IC 0.23–0.50). En la
regresión conjunta, +1 DE de sorpresa mueve el sentimiento +0.088 (IC 0.044–0.130) y +1 DE
de nivel, +0.055 (IC 0.015–0.098).

**3. Partido a partido, la conversación reacciona pero no anticipa.** Dentro de cada jugador:

| Relación (dentro de jugador) | r | IC 95 % | partidos |
|---|---|---|---|
| Game Score → sentimiento en las 24 h siguientes | **0.42** | 0.33 – 0.49 | 421 |
| Game Score → volumen de posts en las 24 h siguientes | **0.36** | 0.31 – 0.40 | 2,595 |
| Sentimiento en las 24 h previas → Game Score | −0.06 | −0.26 – 0.13 | 152 |

El hype previo no predice el partido; la conversación va detrás del resultado.

**Robustez.** Con el modelo genérico en lugar del ajustado las conclusiones no cambian
(nivel r = 0.38, sorpresa r = 0.38, reacción r = 0.46, anticipación r = −0.07), pero el
sentimiento promedio de la liga sube de +0.08 a +0.27: el modelo genérico lee marcadores y
resultados ("Magic win!") como elogio e infla el hype. Elegir bien el modelo importa más
para los niveles que para las relaciones.

---

## Metodología del clasificador

Tres clases, siempre **respecto al jugador mencionado**: `positive` (opinión positiva
sobre su juego), `negative` (opinión negativa) y `other` (no opina sobre su juego:
noticias, lesiones, traspasos, estadísticas sin juicio, apuestas, otra persona con el
mismo nombre).

### 1. Etiquetas débiles (`hype/weak_labels.py`)

Pool de 6,345 pares (post, jugador), con tope de 40 por jugador para que las estrellas no
dominen. Siete funciones de etiquetado (LF) votan una clase o se abstienen:

| LF | Vota | Qué detecta |
|---|---|---|
| `lexico_pos` | positive | jerga NBA: *cheat code, cooking, nasty, filthy, he's HIM, built different, elite*, 🐐, 🔥… |
| `lexico_neg` | negative | *washed, brick, choke, overrated, fraud, bum, trash*, 🤡… |
| `noticia` | other | lesiones, traspasos, contratos, rumores, *according to / sources* |
| `fantasy` | other | fantasy, props, momios, picks de apuestas, proyecciones |
| `marcador` | other | marcadores y líneas de estadísticas ("25 pts, 9 reb", "HOU 147 WSH 119") |
| `zero_shot` | las 3 | `facebook/bart-large-mnli` |
| `cardiff` | las 3 | `cardiffnlp/twitter-roberta-base-sentiment-latest` (neutral → other) |

**Zero-shot en dos preguntas.** La formulación directa de 3 etiquetas casi nunca elegía
`other` y leía noticias y picks como positivos. Se reemplazó por dos hipótesis NLI sobre el
jugador: P(opinión) = "This is a personal opinion about {player}." y la polaridad
= "{player} played well." vs. "… played badly.", combinadas como
P(neg) = op·(1−elogio), P(other) = 1−op y P(pos) = op·elogio. En 16 ejemplos escritos a
mano, esta variante fue la mejor de cuatro (0.75 de accuracy).

**Label model.** Los votos se combinan con un modelo de Dawid-Skene (EM) que aprende la
matriz de confusión de cada LF, incluida su tasa de abstención por clase. Eso es lo que hace
informativas a las LF de una sola clase. Dos decisiones importantes:

- **Reglas ancladas.** El zero-shot y cardiff cometen errores *correlacionados*: los dos
  leen un marcador como elogio. Con EM libre, el modelo concluía que la regla `marcador`
  se equivocaba el 92 % de las veces. Por eso la precisión de las reglas se fija en 0.85, un
  supuesto explícito que la revisión humana mide después. EM solo aprende las matrices de
  los dos modelos.
- **cardiff no tiene la última palabra.** Una etiqueta solo es *confiable* si su
  probabilidad posterior es ≥ 0.80 **y** al menos otra LF vota lo mismo. Así, de 815 posts
  donde solo cardiff decía "positivo", 741 quedaron como inciertos.

El resultado es que el 74.7 % de los pares tienen etiqueta confiable; el resto queda
"incierto" y no entra al entrenamiento.

### 2. Revisión humana (`hype/labeling.py`, `label_app.py`)

Una muestra aleatoria estratificada de 80 posts (20 por estrato: negative / other /
positive / incierto; como máximo uno por jugador) se revisó en una app local que muestra
la etiqueta propuesta: Enter la confirma y 1–4 la corrige. Cada post lleva un peso
(tamaño del estrato / tamaño de la muestra), así que las métricas ponderadas representan
al pool completo y no a la muestra balanceada. Estos posts **no se usan para entrenar**.

### 3. Fine-tuning (`hype/finetune.py`)

El modelo base es `cardiffnlp/twitter-roberta-base-sentiment-latest`. Se reutiliza su
cabeza, porque sus clases están en el mismo orden (negative / neutral≈other / positive). La
entrada es `"{jugador}: {post}"`, porque un mismo post puede elogiar a uno y criticar a otro.

- Datos: 2,123 etiquetas confiables (tope de 1,500 por clase) y 235 de validación,
  separadas por post.
- Entrenamiento: pérdida con pesos de clase, AdamW con lr 2e-5, 2 épocas, CPU, 13 minutos.
- La validación con etiquetas débiles eligió la época 1 (F1 macro 0.78 → 0.87).

### 4. Evaluación contra la revisión humana (`hype/evaluate.py`)

Son 78 posts revisados (2 marcados como "no sé"). Las métricas están ponderadas por
estrato, con IC 95 % por bootstrap estratificado:

| Modelo | Accuracy | F1 macro |
|---|---|---|
| Zero-shot (BART-MNLI) solo | 0.590 (0.45–0.72) | 0.529 (0.43–0.65) |
| cardiffnlp genérico | 0.737 (0.60–0.87) | 0.739 (0.62–0.85) |
| **RoBERTa ajustado (etiquetas débiles)** | **0.770** (0.64–0.90) | **0.765** (0.65–0.89) |
| Label model (referencia; no clasifica posts nuevos) | 0.764 (0.63–0.90) | 0.769 (0.65–0.89) |

- **Ajustado − genérico, pareado:** +3.3 puntos de accuracy (IC +0.8 a +6.5) y +2.6 de
  F1 macro (IC −1.1 a +6.9). El ajustado acierta 7 posts en los que el genérico falla, y el
  genérico solo 1 en sentido contrario. La mejora es real pero modesta; la mayor parte
  viene de negativos que el genérico daba como neutros (F1 negative: 0.86 → 0.93).
- **Acuerdo del etiquetado débil con el humano:** 89.8 % en los posts confiables revisados
  (75.6 % ponderado) y 78.9 % en los inciertos. Por estrato, las etiquetas `negative` y
  `positive` confiables coincidieron al 100 % y `other`, al 70 %.
- **Precisión real de las reglas** (pocos votos en la muestra, solo orientativa): `noticia`
  2/7, `marcador` 2/6 y `fantasy` 3/5. Están por debajo del 0.85 supuesto, porque los
  términos de noticia y las estadísticas aparecen también en posts que opinan.

El modelo ajustado es el que se usa en el análisis.

---

## Limitaciones

- **Una sola persona revisó**, sin medir acuerdo entre anotadores, y la app mostraba la
  etiqueta propuesta, lo que puede anclar la respuesta. Con 78 posts los intervalos son
  anchos.
- **Frontera de `other`.** Una línea de estadísticas espectacular ("20/22 en tiros de
  campo") puede leerse como elogio implícito. El criterio escrito la pone en `other`, pero
  el revisor marcó varias como positivas: es la clase más difícil y la que más baja las
  métricas.
- **Búsqueda por nombre.** Los jugadores cuyo nombre común difiere del de ESPN quedan
  subrepresentados (Luguentz Dort: 7 posts, porque se le conoce como "Lu Dort"), y los
  homónimos meten ruido. 12 de 954 jugador-semanas llegaron al tope de 300 posts de la API.
- **Bluesky no es toda la conversación.** Es una muestra de una red con su propio público,
  no de X ni de Reddit.
- **Mes y medio de temporada.** El Game Score de noviembre aún es ruidoso.

---

## Reproducir

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
cp .env.example .env          # BSKY_HANDLE y BSKY_APP_PASSWORD (app password de Bluesky)

python -m hype.espn_players 2026 2027     # realidad: box scores
python -m hype.players                    # universo de jugadores
python -m hype.wiki                       # atención: Wikipedia
python -m hype.bsky                       # conversación: Bluesky
python -m hype.sentiment                  # cardiff genérico sobre todos los posts

python -m hype.weak_labels pool           # pool para supervisión débil
python -m hype.weak_labels zeroshot       # BART-MNLI (lento en CPU; reanuda desde caché)
python -m hype.weak_labels                # label model -> etiquetas débiles
python -m hype.labeling sample            # muestra de revisión (80)
python label_app.py                       # revisión humana en http://127.0.0.1:8765
python -m hype.finetune                   # RoBERTa ajustado -> models/
python -m hype.evaluate                   # -> data/processed/model_eval.json
python -m hype.analysis roberta_ajustado  # -> data/processed/analysis.json
```

## Privacidad

El texto de los posts y sus autores se guardan solo en `data/raw/` (ignorado por git). El
repositorio publica únicamente agregados por jugador y semana y métricas de evaluación:
ningún post, handle ni etiqueta individual.
