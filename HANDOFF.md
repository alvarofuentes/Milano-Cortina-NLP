# Handoff — Actividad Individual M6-PNL (Milano Cortina 2026)

**Última actualización:** 2026-12-02  
**Estado:** Proyecto FINALIZADO (Muestra ampliada `n=3,000`, mejora `BiLSTM_Attention`, diagnóstico avanzado, README, HTML y PDF exportados) · Listo para `git push` a GitHub

---

## 1. Entregables finales (`Actividad-Individual/`)

- `notebooks/GuiaM6ActInd.ipynb` — cuaderno principal ejecutado de punta a punta (Fases 1–6) sobre `n = 3,000` comentarios en inglés.
- `outputs/GuiaM6ActInd.html` (2.1 MB) y `outputs/GuiaM6ActInd.pdf` (4.9 MB) — exportaciones listas para entrega.
- `README.md` — documentación final estilo portafolio GitHub con tabla comparativa, hallazgos ocultos y figuras embebidas.
- `src/extract_youtube.py` — extracción YouTube sin API Key, trazabilidad `SHA-256`, clasificador binario `es_ingles` y muestreo estratificado por bloque (`1,800` Dep + `1,200` Ext).
- `data/raw/milano_cortina_raw.db` (9,336 comentarios crudos + idioma) y `data/processed/milano_cortina_work.db` (`comments_work`, `comments_classified`, `comments_clean`: 3,000 registros; `2,826` válidos para modelado).
- `outputs/tables/` (5 CSVs) y `outputs/figures/` (10 figuras de publicación).

## 2. Resumen de resultados finales (Test `n = 424`)

| Modelo (Framework) | Entren. | Accuracy | Macro-F1 | Macro-F1 ($\tau^*$) | MCC | ROC-AUC | PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BiLSTM_Attention (Keras3_Torch)`** 🏆 | `7.26 s` | **`73.82%`** | **`0.7211`** | **`0.7282`** (`0.33`) | **`0.4942`** | **`0.7882`** | **`0.7990`** | `0.1982` |
| `Seq2Seq_LSTM (Keras3_Torch)` | `6.99 s` | `73.11%` | `0.7172` | `0.7056` (`0.42`) | `0.4709` | `0.7867` | `0.7928` | **`0.1969`** |
| `BiLSTM_Attention (PyTorch_MPS)` | **`1.63 s`** | `67.45%` | `0.6562` | `0.6495` (`0.42`) | `0.3501` | `0.7095` | `0.7016` | `0.2192` |
| `RNN_Simple (Keras3_Torch)` | `4.62 s` | `67.92%` | `0.6552` | `0.6646` (`0.47`) | `0.3677` | `0.6971` | `0.6933` | `0.2244` |
| `Seq2Seq_LSTM (PyTorch_MPS)` | `12.97 s` | `65.80%` | `0.6526` | `0.6486` (`0.41`) | `0.3091` | `0.7088` | `0.7022` | `0.2194` |
| `RNN_Simple (PyTorch_MPS)` | `16.18 s` | `62.26%` | `0.6065` | `0.6101` (`0.48`) | `0.2358` | `0.6640` | `0.6612` | `0.2427` |

## 3. Pendiente único

- Subir a GitHub (`git remote add origin <URL>` y `git push -u origin main`, o crear repo con `gh repo create`).
