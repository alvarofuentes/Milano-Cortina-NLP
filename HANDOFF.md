# Handoff — Actividad Individual M6-PNL (Milano Cortina 2026)

**Última actualización:** 2026-12-01  
**Estado:** Fase 1 completada y verificada · Listo para iniciar Fase 2 (DistilBERT)

---

## 1. Lo completado hoy

- **Estructura del proyecto (`Actividad-Individual/`):**
  - `notebooks/GuiaM6ActInd.ipynb` — cuaderno principal reconstruido (JSON válido `nbformat 4.5`) con celda de contexto de los JJ. OO. Milano Cortina 2026, catálogo de 10 videos, celda de librerías/arquitectura (inspirada en el proyecto previo de Simone Biles), configuración híbrida Local/Colab y Fase 1 lista para ejecutar.
  - `src/extract_youtube.py` — pipeline modular de extracción, trazabilidad criptográfica **SHA-256** (`comment_hash`) y muestreo estratificado.
  - `data/raw/milano_cortina_raw.db` — base SQLite cruda (**9,336 comentarios** de 10 videos, 9,336 hashes SHA-256 únicos).
  - `data/processed/milano_cortina_work.db` y `data/processed/comments_work.csv` — base de trabajo equilibrada (**1,500 comentarios**: exactamente 150 aleatorios por video, `seed=42`, 1,500 hashes SHA-256 únicos).
  - `README.md`, `requirements.txt`, `.gitignore`, más carpetas `models/`, `outputs/figures/` y `outputs/tables/`.

## 2. Decisiones metodológicas clave

- **Corpus equilibrado (6 deportivos + 4 extradeportivos, todos en inglés):** garantiza balance entre euforia/admiración (Alysa Liu, Shaidorov, Braathen, Klæbo), drama/rivalidad (Lindsey Vonn, EE. UU.–Canadá OT) y temas extradeportivos/polémicos (protestas en Milán/ICE, escándalo de curling, gastronomía/ambiente, Ceremonia de Apertura), además de compatibilidad directa con DistilBERT en inglés.
- **Extracción sin API Key:** mediante `youtube-comment-downloader` (como en el cuaderno de Simone Biles), evitando cuotas de Google Cloud y permitiendo reproducibilidad inmediata.
- **Trazabilidad extremo a extremo (`comment_hash`):** cada comentario tiene un hash determinista `SHA-256(f"{video_id}|{comment_id}|{comentario}")` indexado como clave única en ambas bases SQLite para auditar cualquier registro a través de DistilBERT, limpieza, RNN y Seq2Seq.

## 3. Próximos pasos (mañana)

1. **Fase 2 — Clasificación con DistilBERT:**
   - Cargar `comments_work` desde `data/processed/milano_cortina_work.db` conservando `comment_hash` y `video_id`.
   - **Nota crítica a documentar:** la plantilla menciona `distilbert-base-uncased` (checkpoint base sin fine-tuning de sentimiento, que inicializa una cabeza clasificadora aleatoria); conviene contrastar o usar `distilbert-base-uncased-finetuned-sst-2-english` y reflexionar sobre ello en las preguntas teóricas.
   - Persistir resultados (`sentiment_label`, `sentiment_score`) en `milano_cortina_work.db` (tabla `comments_classified`) y CSV, y graficar la distribución global y por bloque (`Deportivo` vs. `Extradeportivo`).
2. **Fase 3 — Limpieza y EDA:**
   - Implementar limpieza completa (URLs, emojis, caracteres especiales, stopwords) preservando el texto original para comparar impacto (ej. comentarios solo con emojis como `😂`).
   - Analizar distribución de sentimientos por video/bloque, longitud de comentarios (histograma) y correlación longitud–sentimiento (dispersión + verificación de temas extradeportivos emergentes como precios, hoteles o transporte).
3. **Fases 4, 5 y 6 — RNN Simple vs. Seq2Seq (LSTM Encoder–Decoder):**
   - Tokenización, padding y `train_test_split` estratificado preservando `comment_hash` en test para auditoría de errores.
   - Entrenar e hiperparametrizar (batch size, unidades, dropout/early stopping) ambos modelos con `adam` + `binary_crossentropy`.
   - Evaluar con exactitud, precisión/recall/F1 y matrices de confusión, responder todas las preguntas teóricas y redactar la conclusión crítica final.
4. **Git remoto:** configurar `git remote add origin <URL>` y subir el repositorio cuando esté definido el remoto.
