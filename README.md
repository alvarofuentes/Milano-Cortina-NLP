# Análisis de sentimientos en los Juegos Olímpicos de Invierno Milano Cortina 2026

Proyecto de Procesamiento del Lenguaje Natural desarrollado para el Módulo 6 del Máster en Inteligencia Artificial Aplicada al Deporte (Sports Data Campus). El repositorio implementa un flujo trazable de extracción, filtrado lingüístico, etiquetado con DistilBERT SST-2, limpieza selectiva, análisis exploratorio dual (bloque deportivo frente a bloque extradeportivo), auditoría humana y comparación de arquitecturas neuronales en Keras 3 (backend PyTorch) y PyTorch puro sobre Apple Silicon MPS.

## Diseño del corpus y alcance metodológico

A partir de 16 videos de YouTube en inglés (ocho del bloque deportivo y ocho del bloque extradeportivo) se descargaron 13.247 comentarios crudos mediante el criterio de relevancia de la plataforma (SORT_BY_POPULAR), aplicando topes operativos en videos virales para evitar bloqueos y asegurar reproducibilidad mediante la base congelada `data/raw/milano_cortina_raw.db`. Cada registro recibió un identificador criptográfico determinista SHA-256 (`comment_hash`). Sobre esa base, un clasificador binario de idioma (`es_ingles`, construido con `langdetect` determinista y reglas estructurales) retuvo 10.888 comentarios identificados en inglés (el 82,2%).

Con el fin de impedir que los videos más masivos dominaran el análisis y mantener una simetría exacta entre bloques, se extrajo una muestra de trabajo de 2.400 comentarios (1.200 deportivos y 1.200 extradeportivos, `seed=42`). Los ocho videos extradeportivos aportaron exactamente 150 comentarios cada uno, mientras que en el bloque deportivo el déficit conjunto de 70 registros de los videos de Johannes Høsflot Klæbo (117 en inglés) y Lucas Pinheiro Braathen (113 en inglés) se compensó de forma equiproporcional entre los otros seis videos deportivos (entre 161 y 162 registros por video). En el bloque deportivo, DistilBERT SST-2 asignó polaridad positiva al 62,1% de los textos, mientras que en el extradeportivo dicha proporción se situó en el 42,6% (una diferencia de 19,5 puntos porcentuales que describe los 16 videos seleccionados y no representa una estimación poblacional de toda la afición olímpica).

Tras la limpieza textual (preservando partículas de negación y signos de exclamación simples) se conservaron 2.248 comentarios válidos con al menos dos tokens útiles (1.122 deportivos y 1.126 extradeportivos), excluyéndose 152 observaciones breves (el 6,33%). Para evitar solapamiento textual entre particiones sin reducir el tamaño de la muestra, los 15 grupos de texto limpio repetido identificados (33 registros en total) se asignaron íntegros a una sola partición mediante `StratifiedGroupKFold` (1.575 en entrenamiento, 337 en validación y 336 en prueba, con cero duplicados textuales entre entrenamiento y prueba).

## Resultados en prueba (`RUN_ID: 20261204T020654Z`, n = 336)

En el cuadro siguiente se ordenan los ocho modelos entrenados según su concordancia con las etiquetas automáticas de DistilBERT SST-2 en el conjunto de prueba de 336 comentarios inéditos de los 16 videos. La exactitud frente a una referencia humana independiente no fue evaluada para estos modelos entrenados.

| **Modelo (Framework)** | **Entren. (s)** | **Accuracy** | **F1 Pos** | **F1 Neg** | **Macro-F1** | **MCC** | **Kappa** | **ROC-AUC** | **AP** | **Brier** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DistilBERT_LoRA (PyTorch_PEFT, 1,09% params) | 72,04 | 0,9226 | 0,9231 | 0,9222 | 0,9226 | 0,8463 | 0,8453 | 0,9774 | 0,9816 | 0,0605 |
| BiLSTM_Att_GloVe (Keras3_Torch, GloVe 100d) | 28,92 | 0,7411 | 0,7549 | 0,7256 | 0,7402 | 0,4816 | 0,4809 | 0,8247 | 0,8630 | 0,1716 |
| Seq2Seq_LSTM (Keras3_Torch, encoder-decoder) | 10,68 | 0,7173 | 0,7077 | 0,7262 | 0,7170 | 0,4396 | 0,4361 | 0,7784 | 0,8140 | 0,1942 |
| BiLSTM_Attention (Keras3_Torch, pooling aditivo) | 21,34 | 0,7054 | 0,7211 | 0,6877 | 0,7044 | 0,4098 | 0,4092 | 0,7813 | 0,7979 | 0,1956 |
| RNN_Simple (Keras3_Torch) | 7,04 | 0,6667 | 0,6667 | 0,6667 | 0,6667 | 0,3345 | 0,3339 | 0,7188 | 0,7108 | 0,2203 |
| Seq2Seq_LSTM (PyTorch_MPS) | 10,26 | 0,6220 | 0,5636 | 0,6667 | 0,6151 | 0,2650 | 0,2507 | 0,6615 | 0,6978 | 0,2319 |
| BiLSTM_Attention (PyTorch_MPS) | 12,83 | 0,6071 | 0,5217 | 0,6667 | 0,5942 | 0,2450 | 0,2232 | 0,6534 | 0,6921 | 0,2371 |
| RNN_Simple (PyTorch_MPS) | 8,49 | 0,5982 | 0,5455 | 0,6400 | 0,5927 | 0,2117 | 0,2026 | 0,6115 | 0,6441 | 0,2493 |

En el análisis segmentado por componente (168 comentarios deportivos y 168 extradeportivos en prueba), el modelo `BiLSTM_Att_GloVe` entrenado sobre el corpus global superó a las variantes entrenadas por separado en ambos bloques (Macro-F1 de 0,7555 frente a 0,7388 en deportivo, y de 0,7006 frente a 0,6884 en extradeportivo), mientras que `DistilBERT_LoRA` registró un Macro-F1 de 0,9243 en deportivo (MCC de 0,8489) y de 0,9122 en extradeportivo (MCC de 0,8315).

## Auditoría humana sobre 80 comentarios

Para examinar el comportamiento del etiquetador inicial DistilBERT SST-2 se revisaron manualmente 80 comentarios (`data/processed/human_audit_80.csv`), combinando 40 casos de una zona de riesgo (signos de interrogación, comillas o probabilidad inferior a 0,85) con 40 casos tomados al azar del remanente. Entre los 67 comentarios clasificados en categorías binarias claras, la coincidencia con SST-2 fue de 58 sobre 67 (exactitud del 86,57%, Macro-F1 de 0,8637 y Kappa de Cohen de 0,7280), alcanzando el 93,94% (Kappa de 0,8789) en el estrato remanente y el 79,41% (Kappa de 0,5613) en el estrato de riesgo. Los 13 casos restantes fueron etiquetados como neutros, mixtos o potencialmente sarcásticos (categoría N), y DistilBERT SST-2 los asignó en 11 de los 13 casos a la clase negativa (probabilidad mediana de 0,9967). Por estar enriquecida en casos de riesgo y compartir 49 registros con el conjunto de entrenamiento, esta auditoría caracteriza el comportamiento de SST-2 en la muestra revisada, pero no estima la prevalencia global de neutralidad ni constituye una prueba independiente de los modelos entrenados.

## Validación fuera de tiempo (OOT) sobre 445 comentarios recientes

Como prueba adicional frente a un posible sobreentrenamiento, el script `src/validate_oot.py` guarda el adaptador entrenado (`models/lora_distilbert/`, 3,51 MB) y lo evalúa sobre una muestra fuera de tiempo de 445 comentarios recientes en inglés (`SORT_BY_RECENT`, hasta 30 por video, cero solapamiento por hash o texto limpio con el corpus de desarrollo; `data/processed/comments_oot.csv`). En esta muestra inédita, DistilBERT con LoRA obtuvo una exactitud del 88,09% (una caída contenida de 4,17 puntos porcentuales frente al 92,26% en prueba), un Macro-F1 de 0,8807, un MCC de 0,7618, un ROC-AUC de 0,9555 (0,9583 en el bloque deportivo y 0,9518 en el extradeportivo) y una precisión media (AP) de 0,9569. Adicionalmente, la muestra reciente replicó la brecha descriptiva de positividad estimada por SST-2 a favor del bloque deportivo (58,05% frente a 40,42%, una diferencia de 17,63 puntos porcentuales).

## Visualizaciones principales

| **Arquitectura del repositorio** | **Pipeline metodológico (flujo en serpentín)** |
| :---: | :---: |
| ![Arquitectura del repositorio](outputs/figures/arquitectura_repositorio.png) | ![Pipeline metodológico](outputs/figures/pipeline_metodologico.png) |

| **Contraste por video y bloque (Fase 2)** | **Curvas ROC y Precisión-Exhaustividad (Fase 6)** |
| :---: | :---: |
| ![Contraste 16 videos](outputs/figures/fase2_distilbert_por_video_bloque.png) | ![Curvas ROC y AP](outputs/figures/fase6_curvas_roc_y_pr.png) |

| **Curvas de entrenamiento Train/Val (Fase 5)** | **Auditoría humana sobre 80 comentarios (Fase 6.2)** |
| :---: | :---: |
| ![Curvas de entrenamiento](outputs/figures/fase5_curvas_evolucion_entrenamiento.png) | ![Auditoría humana](outputs/figures/fase6_auditoria_humana_gold_standard.png) |

| **Validación fuera de tiempo OOT (Fase 6.3, n = 445)** |
| :---: |
| ![Validación OOT DistilBERT LoRA](outputs/figures/validacion_oot_distilbert_lora.png) |

## Reproducción paso a paso

El paquete de entrega y el repositorio utilizan rutas relativas (`Path.cwd()`), por lo que el cuaderno puede ejecutarse desde cualquier carpeta local sin modificar el código. Se requiere Python 3.10 o superior (probado en Python 3.12 sobre macOS Apple Silicon MPS, y compatible con CPU o GPU CUDA). Las bases SQLite congeladas (`data/raw/milano_cortina_raw.db` y `data/processed/milano_cortina_work.db`), la auditoría humana (`data/processed/human_audit_80.csv`), la muestra fuera de tiempo (`data/processed/comments_oot.csv`) y los embeddings GloVe 100d del vocabulario del corpus (`models/glove/glove.6B.100d.txt`, incluidos en el paquete ZIP) permiten reproducir el flujo íntegro manteniendo `FORCE_REEXTRACT = False` en el cuaderno. Únicamente se requiere conexión a internet la primera vez que Hugging Face descarga los pesos base de DistilBERT (`distilbert-base-uncased` y `distilbert-base-uncased-finetuned-sst-2-english`).

```bash
# 1. Descomprimir el paquete (si se parte del ZIP) y ubicarse en la raíz del proyecto
unzip Milano_Cortina_2026_PNL_Entrega.zip
cd Milano_Cortina_2026_PNL

# 2. Crear y activar un entorno virtual limpio
python3 -m venv .venv
source .venv/bin/activate          # En Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt

# 4. Evitar errores de descarga XET en Hugging Face (recomendado)
export HF_HUB_DISABLE_XET=1        # En Windows PowerShell: $env:HF_HUB_DISABLE_XET="1"

# 5. Abrir y ejecutar el cuaderno principal (Kernel -> Restart & Run All)
jupyter notebook notebooks/GuiaM6ActInd.ipynb
```

Si en lugar de partir del paquete ZIP se clona directamente el repositorio desde GitHub, basta con descargar `glove.6B.100d.txt` (Stanford NLP GloVe 6B) y ubicarlo en `models/glove/glove.6B.100d.txt` antes de ejecutar la Fase 4. Adicionalmente, se incluyen tres scripts opcionales ejecutables desde la raíz del proyecto:

```bash
# Regenerar la muestra de trabajo (2.400 comentarios en inglés) desde la base congelada
python src/extract_youtube.py --resample-only --sample-per-video 150

# Regenerar los diagramas infográficos (300 dpi)
python src/render_diagrams.py

# Re-ejecutar la validación fuera de tiempo (OOT) y guardar el adaptador LoRA
python src/validate_oot.py
```

Para revisión inmediata sin ejecutar código, los entregables autocontenidos con todas las tablas y figuras embebidas se encuentran en `outputs/GuiaM6ActInd.html` y `outputs/GuiaM6ActInd.pdf`.
