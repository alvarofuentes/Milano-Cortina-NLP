# Análisis de Sentimientos — JJ. OO. de Invierno Milano Cortina 2026 (NLP, DistilBERT, RNN y Seq2Seq)

Proyecto de Procesamiento del Lenguaje Natural (Módulo 6 — Máster en Inteligencia Artificial Aplicada al Deporte) orientado al análisis de sentimientos sobre comentarios de YouTube acerca de los **XXV Juegos Olímpicos de Invierno Milano Cortina 2026**.

## Estructura del Proyecto

```text
Actividad-Individual/
├── README.md                 # Documentación general del proyecto
├── requirements.txt          # Dependencias Python reproducibles
├── .gitignore                # Exclusiones de archivos temporales y pesos pesados
├── data/
│   ├── raw/                  # Base SQLite cruda (todos los comentarios extraídos por video)
│   └── processed/            # Base SQLite de trabajo (muestra aleatoria estratificada) y CSVs
├── notebooks/
│   └── GuiaM6ActInd.ipynb    # Cuaderno principal de la actividad
├── src/                      # Scripts reutilizables de extracción y muestreo
│   └── extract_youtube.py    # Pipeline de extracción completa (raw) y muestreo (work)
├── models/                   # Modelos entrenados (RNN, Seq2Seq, tokenizers)
└── outputs/
    ├── figures/              # Gráficos exportados (EDA, curvas, matrices de confusión)
    └── tables/               # Tablas de resultados y métricas comparativas
```

## Flujo de Datos

1. **Extracción completa (`data/raw/milano_cortina_raw.db`):** descarga todos los comentarios disponibles (con tope de seguridad por video masivo si aplica) desde YouTube sin requerir API Key mediante `youtube-comment-downloader`, preservando metadatos del video de origen (`videos` + `comments_raw`).
2. **Muestreo estratificado (`data/processed/milano_cortina_work.db`):** genera una muestra aleatoria reproducible (`seed=42`) de igual tamaño por video para equilibrar la representación entre hechos deportivos y temas extradeportivos, exportando también `data/processed/comments_work.csv`.
3. **Clasificación, EDA y Modelado:** clasificación con DistilBERT, limpieza textual, análisis exploratorio y entrenamiento comparativo de arquitecturas RNN Simple y Seq2Seq (LSTM Encoder-Decoder).
