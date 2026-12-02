# Análisis de Sentimientos — JJ. OO. de Invierno Milano Cortina 2026 (NLP, DistilBERT, RNN, Seq2Seq y Bi-LSTM+Atención)

Proyecto integral de Procesamiento del Lenguaje Natural (**Módulo 6 — Máster en Inteligencia Artificial Aplicada al Deporte**, Sports Data Campus) orientado al análisis de sentimientos sobre comentarios de YouTube acerca de los **XXV Juegos Olímpicos de Invierno Milano Cortina 2026**.

---

## Resumen Ejecutivo y Hallazgos Clave

- **Corpus y Trazabilidad SHA-256:** se extrajeron **9,336 comentarios crudos** de 10 videos (6 deportivos + 4 extradeportivos) hacia SQLite sin requerir API Key, asignando a cada registro un identificador criptográfico determinista `SHA-256` (`comment_hash`) para auditar cualquier comentario de extremo a extremo.
- **Data-Centric AI — Clasificador binario `es_ingles` previo al muestreo:** la auditoría de falsos positivos/negativos reveló que los comentarios en ruso, portugués, español y los compuestos únicamente por emojis colapsaban a `[UNK]` (`score = 0.6971`) en `distilbert-base-uncased-finetuned-sst-2-english`, generando un sesgo artificial hacia negativo. Al integrar un detector híbrido `es_ingles` (`langdetect` determinista `seed=42` + pre-reglas + rescate corto) previo al muestreo y ampliar la muestra a **3,000 comentarios 100 % en inglés** (`1,800` Deportivo + `1,200` Extradeportivo; `2,826` válidos tras limpieza), los *flips* por formato cayeron a **2.37 %** y la confianza media alcanzó **`0.974` (pos) / `0.966` (neg)**.
- **Correlación Longitud–Sentimiento:** relación inversa y estadísticamente significativa (**Spearman $\rho = -0.0948, p = 4.39 \times 10^{-7}$**; **Mann-Whitney $U = 913{,}401.5, p = 2.02 \times 10^{-4}$**): los elogios deportivos tienden a ser breves y directos, mientras que la indignación arbitral/política motiva comentarios extensos.
- **Benchmark Dual en Apple Silicon (`Keras 3` sobre backend `torch` vs. `PyTorch` puro en `mps`):** se entrenaron e hiperparametrizaron **3 arquitecturas** (`RNN_Simple`, `Seq2Seq_LSTM` y la mejora **`BiLSTM_Attention`** con atención aditiva de Bahdanau) en ambos frameworks (**24 corridas**).

---

## Resultados Comparativos en Test (`n = 424` comentarios inéditos)

| Modelo (Framework) | Mejor Config | Entren. | Accuracy | Macro-F1 | Macro-F1 ($\tau^*$) | MCC | ROC-AUC | PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BiLSTM_Attention (Keras3_Torch)`** 🏆 | `bs=64, u=64` | `7.26 s` | **`73.82%`** | **`0.7211`** | **`0.7282`** (`0.33`) | **`0.4942`** | **`0.7882`** | **`0.7990`** | `0.1982` |
| `Seq2Seq_LSTM (Keras3_Torch)` | `bs=64, u=32` | `6.99 s` | `73.11%` | `0.7172` | `0.7056` (`0.42`) | `0.4709` | `0.7867` | `0.7928` | **`0.1969`** |
| `BiLSTM_Attention (PyTorch_MPS)` | `bs=64, u=64` | **`1.63 s`** | `67.45%` | `0.6562` | `0.6495` (`0.42`) | `0.3501` | `0.7095` | `0.7016` | `0.2192` |
| `RNN_Simple (Keras3_Torch)` | `bs=64, u=32` | `4.62 s` | `67.92%` | `0.6552` | `0.6646` (`0.47`) | `0.3677` | `0.6971` | `0.6933` | `0.2244` |
| `Seq2Seq_LSTM (PyTorch_MPS)` | `bs=64, u=32` | `12.97 s` | `65.80%` | `0.6526` | `0.6486` (`0.41`) | `0.3091` | `0.7088` | `0.7022` | `0.2194` |
| `RNN_Simple (PyTorch_MPS)` | `bs=32, u=32` | `16.18 s` | `62.26%` | `0.6065` | `0.6101` (`0.48`) | `0.2358` | `0.6640` | `0.6612` | `0.2427` |

### Problemas Ocultos Destapados por el Diagnóstico Avanzado (*Slice Analysis*)
1. **Asimetría de Recall al umbral fijo `0.50`:** pese al `73.82 %` de exactitud, `BiLSTM_Attention` presentó `F1 Negativo = 0.790` (`Recall = 92.1 %`) frente a `F1 Positivo = 0.652` (`Recall = 52.8 %`). Calibrar el umbral $\tau^* = 0.33$ sobre Validación elevó el `Macro-F1` en Test a **`0.7282`**.
2. **Sesgo temático en el bloque Extradeportivo:** mientras en **Deportivo** el modelo es simétrico (`F1 Pos ≈ 0.72`, `F1 Neg ≈ 0.72`, `MCC ≈ 0.49`), en **Extradeportivo** `F1 Positivo` cae a `~0.50` frente a `F1 Negativo ≈ 0.84` por asociación léxica con videos polémicos (*ICE*, *curling*).
3. **Superioridad en comentarios largos (`>20 tokens`):** `BiLSTM_Attention` alcanzó **`F1 Pos ≈ 0.83`**, **`F1 Neg ≈ 0.92`** y **`MCC ≈ 0.78`** en comentarios extensos, validando empíricamente el valor de la atención sobre el vector fijo.

---

## Visualizaciones Destacadas

| Polaridad por Video y Bloque (Fase 2) | Curvas ROC y Precision-Recall en Test (Fase 6) |
| :---: | :---: |
| ![Polaridad por video](outputs/figures/fase2_distilbert_por_video_bloque.png) | ![Curvas ROC y PR](outputs/figures/fase6_curvas_roc_y_pr.png) |

| Diagnóstico Oculto: Slice Analysis por Bloque y Longitud (Fase 6) | Benchmark de Velocidad y Macro-F1: Keras 3 vs. PyTorch (Fase 5) |
| :---: | :---: |
| ![Slice analysis](outputs/figures/fase6_diagnostico_oculto_slices.png) | ![Benchmark Keras vs PyTorch](outputs/figures/fase5_benchmark_keras_vs_pytorch.png) |

---

## Estructura del Proyecto

```text
Actividad-Individual/
├── README.md                              # Documentación general y resultados
├── HANDOFF.md                             # Bitácora técnica de progreso y decisiones
├── requirements.txt                       # Dependencias Python reproducibles
├── .gitignore                             # Exclusiones de pesos pesados y temporales
├── data/
│   ├── raw/milano_cortina_raw.db          # 9,336 comentarios crudos + SHA-256 + idioma
│   └── processed/                         # milano_cortina_work.db (n=3,000) y CSVs
├── notebooks/
│   └── GuiaM6ActInd.ipynb                 # Cuaderno principal ejecutado (Fases 1–6)
├── src/
│   └── extract_youtube.py                 # Extracción, SHA-256, es_ingles y muestreo
├── models/                                # Vocabulario, splits SHA-256 y checkpoints locales
└── outputs/
    ├── GuiaM6ActInd.html                  # Exportación interactiva HTML
    ├── GuiaM6ActInd.pdf                   # Exportación lista para entrega PDF
    ├── figures/                           # 10 figuras de publicación (Fases 2, 3, 5 y 6)
    └── tables/                            # 5 tablas CSV de métricas y auditoría
```

## Reproducción Rápida

```bash
pip install -r requirements.txt

# Opcional: regenerar la muestra estratificada en inglés (n=3,000) desde la BD raw
python src/extract_youtube.py --resample-only --sample-per-video 300

# Abrir y ejecutar el cuaderno principal (compatible Local Apple Silicon / Google Colab)
jupyter notebook notebooks/GuiaM6ActInd.ipynb
```
