# Handoff — Actividad Individual M6-PNL (Milano Cortina 2026)

**Última actualización:** 2026-12-02  
**Estado:** Proyecto COMPLETADO (Fases 1 a 6 ejecutadas, verificadas y documentadas) · Listo para entrega / Git push

---

## 1. Entregables completados (`Actividad-Individual/`)

- `notebooks/GuiaM6ActInd.ipynb` — cuaderno principal 100 % ejecutado de punta a punta (Fases 1 a 6), sin *warnings*, con todas las salidas, gráficas, respuestas teóricas (Fases 1–6) y conclusión crítica final.
- `src/extract_youtube.py` — pipeline modular de extracción, trazabilidad criptográfica **SHA-256** (`comment_hash`), clasificador binario `es_ingles` (`langdetect` determinista `seed=42` + rescate corto) y muestreo estratificado por bloque.
- `data/raw/milano_cortina_raw.db` — base SQLite cruda (**9,336 comentarios** anotados con `lang_detected`, `en_prob` e `is_english`).
- `data/processed/milano_cortina_work.db` — base de trabajo con `comments_work` (1,500 en inglés: 900 Dep + 600 Ext), `comments_classified` (1,500 con DistilBERT SST-2) y `comments_clean` (1,500 auditados; 1,406 válidos 50/50 para modelado).
- `data/processed/`: `comments_work.csv`, `comments_classified.csv`, `comments_clean.csv`.
- `models/`: `vocab_fase4.json`, `splits_fase4.csv`, `rnn_simple_keras3_best.keras`, `rnn_simple_pytorch_best.pt`, `seq2seq_lstm_keras3_best.keras`, `seq2seq_lstm_pytorch_best.pt`.
- `outputs/tables/`: `fase2_distilbert_resumen_por_video.csv`, `fase3_auditoria_falsos_positivos_negativos.csv`, `fase5_grid_hiperparametros_keras_vs_pytorch.csv`, `fase6_evaluacion_test_comparativa.csv`, `fase6_auditoria_errores_test.csv`.
- `outputs/figures/`: 9 figuras de publicación verificadas visualmente (Fases 2, 3, 5 y 6).
- `README.md`, `requirements.txt`, `.gitignore`.

## 2. Resultados clave de Fases 1, 2 y 3 (con filtro binario `es_ingles` pre-muestreo)

- **Fase 1 (Extracción + Clasificador binario `es_ingles` en `src/extract_youtube.py`):**
  - Base cruda (`comments_raw`): **9,336 comentarios** anotados con `lang_detected`, `en_prob` e `is_english` (`langdetect` determinista `seed=42` + pre-reglas anti no-latino/solo-emoji + rescate corto 1–4 palabras).
  - Muestra de trabajo (`comments_work`, `n = 1,500`, 100% inglés: `1,404` `en` + `96` `en_short`): **900 Deportivo** (`Alysa Liu 167`, `Vonn 167`, `Hockey 168`, `Shaidorov 168`, `Braathen 113`, `Klæbo 117`) + **600 Extradeportivo** (`150` exactos por video).
- **Fase 2 (DistilBERT SST-2 en Apple Silicon `mps`, 6.40 s):**
  - Distribución global (`n = 1,500`): **50.47% Positivo (757)** vs. **49.53% Negativo (743)** — equilibrio prácticamente perfecto y confianza media de **`0.9761` (pos) / `0.9633` (neg)** (desapareció por completo el pico artificial de `[UNK]` en `0.6971`).
  - Impacto dramático del filtro de idioma en la validez real: *Mikhail Shaidorov* pasó de `49.3%` → **`80.36%` positivo** (#1), *Lucas Pinheiro Braathen* de `38.0%` → **`70.80%` positivo**, *Alysa Liu* **`74.25%` positivo**; en el extremo negativo, *Protestas en Milán / ICE* **`81.33%` negativo**, *Polémica arbitral curling* **`77.33%` negativo** y *Caída de Lindsey Vonn* **`69.46%` negativo**.
- **Fase 3.1 (Limpieza + Auditoría de falsos positivos/negativos):**
  - Limpieza preservando partículas de negación (`not`, `no`, `never`, `cant`, `dont`, etc.) y colapsando `!!!` → `!` (sin destruir `!` único como en `'Bingo!'`).
  - **89.1% (`1,336/1,500`)** clasificados como alta calidad; los *flips* por formato/estilo cayeron de `4.22%` (61) a solo **`2.27%` (34)** (`27 neg→pos`, `7 pos→neg`), y los vacíos tras limpieza bajaron de `192` a **`5`**.
  - **Corpus depurado para modelado RNN/Seq2Seq (`valido_para_modelado`):** **1,406 comentarios** con `>= 2` tokens limpios y balance exacto **`50.00%` Positivo (703) / `50.00%` Negativo (703)**.
- **Fase 3.2 (EDA y correlación longitud–sentimiento sobre `n = 1,406`):**
  - Relación inversa estadísticamente significativa: **Spearman $\rho = -0.1029$ ($p = 1.11 \times 10^{-4}$)** con `P(positivo)` y **Mann-Whitney $U = 228,201.0$ ($p = 0.0130$)**.

- **Fase 4 (Construcción dual de arquitecturas: Keras 3 sobre backend `torch` + PyTorch puro `mps`):**
  - Split estratificado sin *data leakage* (`seed=42`, vocabulario ajustado solo en train: `3,371` tokens, `MAX_SEQ_LEN=37`, `P95=32`): **Train 984** (`50.00%` pos), **Val 211** (`50.24%` pos), **Test 211** (`49.76%` pos), trazables en `models/splits_fase4.csv` y `models/vocab_fase4.json`.
  - **RNN Simple:** Keras 3 (`224,065` params) vs. PyTorch puro (`224,129` params) — *forward pass* verificado.
  - **Seq2Seq Encoder–Decoder LSTM:** Keras 3 (`281,857` params) vs. PyTorch puro (`282,369` params) — *forward pass* verificado.
  - Preguntas teóricas de Fase 4 respondidas.

- **Fases 5 y 6 (Entrenamiento, Benchmark Keras 3 vs. PyTorch MPS y Evaluación en Test, `n = 211`):**
  - Grid de 16 corridas (`bs ∈ {32, 64}`, `units ∈ {32, 64}`, `Adam lr=1e-3`, `EarlyStopping patience=4`):
    - **`Seq2Seq_LSTM (Keras3_Torch)` (`bs=32, u=32`) — GANADOR:** Test Acc **`66.35%`**, F1 **`0.6926`**, ROC-AUC **`0.7387`**, `7.68 s` (`844 ms/época` media).
    - **`Seq2Seq_LSTM (PyTorch_MPS)` (`bs=64, u=64`):** Test Acc `57.82%`, F1 `0.5822`, ROC-AUC `0.6137`, `6.75 s` (`1,037 ms/época` media).
    - **`RNN_Simple (Keras3_Torch)` (`bs=64, u=64`):** Test Acc `49.76%`, F1 `0.5470`, ROC-AUC `0.4534`, `2.08 s` (`631 ms/época` media).
    - **`RNN_Simple (PyTorch_MPS)` (`bs=64, u=32`):** Test Acc `48.82%`, F1 `0.5462`, ROC-AUC `0.5011`, `4.91 s` (`637 ms/época` media).

## 3. Pendiente opcional

1. **Git:** hacer `git add` + `git commit` del trabajo final y configurar `git remote add origin <URL>` si deseas subir el repositorio.
