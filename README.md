# Análisis de Sentimientos — JJ. OO. de Invierno Milano Cortina 2026
**De la recolección trazable (SHA-256) al contraste Deportivo vs. Extradeportivo con DistilBERT, RNN, Seq2Seq LSTM, Bi-LSTM + Atención + GloVe 100d y Fine-Tuning LoRA**

Proyecto integral de Procesamiento del Lenguaje Natural (**Módulo 6 — Máster en Inteligencia Artificial Aplicada al Deporte**, Sports Data Campus).

---

## Resumen Ejecutivo y Hallazgos Clave

- **Catálogo Equilibrado de 16 Videos (8 Deportivo + 8 Extradeportivo):** se extrajeron **13,247 comentarios crudos** hacia SQLite sin API Key, indexados con hash criptográfico **`SHA-256`** (`comment_hash`). Un **clasificador binario `es_ingles`** (`langdetect` determinista `seed=42` + pre-reglas anti no-latino/solo-emoji + rescate corto) filtró **10,888 comentarios en inglés (82.2 %)** y construyó una **muestra homogénea (Criterio M1) de 2,400 comentarios exactos (`1,200` Deportivo + `1,200` Extradeportivo, 50 % / 50 %)**.
- **Brecha Emocional Deportivo vs. Extradeportivo (+19.5 pp):**
  - **Componente A — Deportivo (`n = 1,200`):** **`62.1 %` Positivo** vs. `37.9 %` Negativo (liderado por *Mikhail Shaidorov* `80.2 %`, *Hockey Femenino OT* `74.5 %`, *Alysa Liu* `73.5 %` y *Lucas Pinheiro Braathen* `70.8 %`).
  - **Componente B — Extradeportivo (`n = 1,200`):** `42.6 %` Positivo vs. **`57.4 %` Negativo** — con una bifurcación nítida entre el polo cultural positivo (*Clausura en Verona* `74.0 %`, *Mariah Carey* `71.3 %`, *gastronomía* `56.0 %`) y el polo polémico negativo (*Protestas Milán/ICE* `81.3 %` neg, *curling* `77.3 %` neg, *descalificación Heraskevych* `74.7 %` neg, *Medal-Gate* `73.3 %` neg).
- **Auditoría Humana *Gold Standard* (`data/processed/human_audit_80.csv`, `n = 80`):**
  - En los `67` casos binarios claros (`0` vs. `1`), DistilBERT SST-2 alcanzó **86.57 % de exactitud**, **Macro-F1 = `0.864`** y **Cohen's Kappa $\kappa = 0.728$** (*acuerdo sustancial*).
  - **Validación del diagnóstico de riesgo:** en la muestra `base_aleatoria` el acuerdo llegó a **`93.9 %` ($\kappa = 0.879$, casi perfecto)**, mientras que en la `zona_riesgo` (`?`, comillas, baja confianza) cayó a **`79.4 %` ($\kappa = 0.561$)**.
  - **El costo oculto de omitir la clase Neutro (`N`):** un **16.2 % (`13/80`)** fueron mensajes mixtos o sarcásticos (`N`), de los cuales DistilBERT forzó el **84.6 % (`11/13`) a `negativo`** con confianza mediana de **`0.997`**.
- **Escalera Evolutiva Completa (5 niveles · 29 modelos entrenados en Apple Silicon):** desde `RNN_Simple` hasta **`BiLSTM + Atención + GloVe 100d`** (94.8 % de cobertura) y **`DistilBERT + LoRA`** (`peft`, entrenando solo el **1.09 %** de los parámetros en `74 s`).

---

## Tabla Maestra de Evaluación en Test (`n = 338` comentarios inéditos)

| Modelo (Framework) | Entren. | Accuracy | F1 Pos | F1 Neg | Macro-F1 | MCC | Kappa | ROC-AUC | PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DistilBERT_LoRA (PyTorch_PEFT)`** 🏆 | `74.0 s` | **`89.05%`** | **`0.8952`** | **`0.8854`** | **`0.8903`** | **`0.7808`** | **`0.7807`** | **`0.9650`** | **`0.9702`** | **`0.0777`** |
| **`BiLSTM_Att_GloVe (Keras3_Torch)`** | `9.0 s` | **`78.70%`** | `0.7831` | `0.7907` | **`0.7869`** | `0.5783` | `0.5750` | `0.8611` | `0.8834` | `0.1492` |
| `Seq2Seq_LSTM (Keras3_Torch)` | `10.8 s` | `77.51%` | `0.7697` | `0.7803` | `0.7750` | `0.5555` | `0.5516` | `0.8299` | `0.8323` | `0.1693` |
| `BiLSTM_Attention (Keras3_Torch)` | `9.9 s` | `73.37%` | `0.7239` | `0.7429` | `0.7334` | `0.4742` | `0.4695` | `0.8185` | `0.8294` | `0.1777` |
| `RNN_Simple (Keras3_Torch)` | `7.6 s` | `72.78%` | `0.7089` | `0.7444` | `0.7267` | `0.4683` | `0.4588` | `0.7655` | `0.7899` | `0.2056` |
| `Seq2Seq_LSTM (PyTorch_MPS)` | `13.4 s` | `65.09%` | `0.6093` | `0.6845` | `0.6469` | `0.3209` | `0.3079` | `0.7245` | `0.7354` | `0.2180` |
| `BiLSTM_Attention (PyTorch_MPS)` | **`2.1 s`** | `64.50%` | `0.5946` | `0.6842` | `0.6394` | `0.3131` | `0.2970` | `0.7292` | `0.7539` | `0.2123` |
| `RNN_Simple (PyTorch_MPS)` | `10.5 s` | `60.36%` | `0.6171` | `0.5890` | `0.6030` | `0.2061` | `0.2061` | `0.6480` | `0.6459` | `0.2377` |

---

## Visualizaciones Destacadas

| Contraste Deportivo vs. Extradeportivo — 16 Videos (Fase 2) | Curvas ROC y Precision-Recall — Escalera Evolutiva (Fase 6) |
| :---: | :---: |
| ![Contraste 16 videos](outputs/figures/fase2_distilbert_por_video_bloque.png) | ![Curvas ROC y PR](outputs/figures/fase6_curvas_roc_y_pr.png) |

| Diagnóstico Oculto: Global vs. Especializado vs. LoRA (Fase 6) | Auditoría Humana Gold Standard `n = 80` (Fase 6.2) |
| :---: | :---: |
| ![Slice analysis](outputs/figures/fase6_diagnostico_oculto_slices.png) | ![Auditoría Humana Gold Standard](outputs/figures/fase6_auditoria_humana_gold_standard.png) |

---

## Estructura del Repositorio

```text
Actividad-Individual/
├── README.md                              # Documentación y resultados principales
├── HANDOFF.md                             # Bitácora técnica de iteraciones
├── requirements.txt                       # Dependencias reproducibles
├── .gitignore                             # Exclusiones de pesos pesados (GloVe, .keras, .pt)
├── data/
│   ├── raw/milano_cortina_raw.db          # 13,247 comentarios crudos + SHA-256 + idioma
│   └── processed/                         # milano_cortina_work.db (n=2,400), CSVs y human_audit_80.csv
├── notebooks/
│   └── GuiaM6ActInd.ipynb                 # Cuaderno unificado v2 ejecutado (Fases 1–6)
├── src/
│   └── extract_youtube.py                 # Extracción, SHA-256, es_ingles y muestreo M1
├── models/                                # Vocabulario y splits trazables por SHA-256
└── outputs/
    ├── GuiaM6ActInd.html                  # Exportación interactiva HTML
    ├── GuiaM6ActInd.pdf                   # Exportación lista para entrega PDF
    ├── figures/                           # Figuras de publicación (Fases 2, 3, 5 y 6)
    └── tables/                            # Tablas CSV de resultados y auditoría
```

## Reproducción Rápida

```bash
pip install -r requirements.txt

# Opcional: regenerar muestra homogénea M1 (16 videos x 150 = 2,400 en inglés)
python src/extract_youtube.py --resample-only --sample-per-video 150

# Abrir y ejecutar el cuaderno principal (Local Apple Silicon o Google Colab)
jupyter notebook notebooks/GuiaM6ActInd.ipynb
```
