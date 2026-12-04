"""Genera diagramas infográficos de alta resolución (2x Retina / ~300 dpi)
para la Arquitectura del Repositorio y el Pipeline Metodológico (flujo serpentín).

Usa HTML/CSS + Google Chrome Headless para obtener tipografía editorial nítida
sin dependencias externas pesadas.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

COMMON_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #F8FAFC;
    color: #1E293B;
    width: 1400px;
    padding: 28px 32px 24px 32px;
  }
  .header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 3px solid #264653;
    padding-bottom: 10px;
    margin-bottom: 22px;
  }
  .header h1 {
    font-size: 23px;
    font-weight: 800;
    color: #264653;
    letter-spacing: -0.3px;
  }
  .header .badge {
    font-size: 12.5px;
    font-weight: 700;
    color: #FFFFFF;
    background: #2A9D8F;
    padding: 5px 12px;
    border-radius: 999px;
  }
"""

ARCH_HTML = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><style>
{COMMON_CSS}
  body {{ height: 740px; }}
  .grid-4 {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 22px;
    position: relative;
    margin-top: 10px;
  }}
  .card {{
    background: #FFFFFF;
    border-radius: 14px;
    border: 1.5px solid #CBD5E1;
    border-top: 6px solid var(--accent);
    padding: 18px 18px 16px 18px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
    display: flex;
    flex-direction: column;
    min-height: 495px;
  }}
  .card-num {{
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: var(--accent);
    margin-bottom: 4px;
  }}
  .card h2 {{
    font-size: 17px;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid #E2E8F0;
  }}
  .section-title {{
    font-size: 12.5px;
    font-weight: 700;
    color: #264653;
    background: #F1F5F9;
    padding: 4px 8px;
    border-radius: 6px;
    margin: 10px 0 6px 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  ul {{
    list-style: none;
    padding-left: 2px;
    font-size: 13px;
    line-height: 1.48;
    color: #334155;
  }}
  ul li {{
    margin-bottom: 6px;
    padding-left: 14px;
    position: relative;
  }}
  ul li::before {{
    content: "▸";
    color: var(--accent);
    font-weight: 700;
    position: absolute;
    left: 0;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 1px 4px;
    border-radius: 4px;
    color: #0F172A;
  }}
  .pill-note {{
    margin-top: auto;
    font-size: 11.5px;
    font-weight: 600;
    color: #475569;
    background: #F8FAFC;
    border-left: 3px solid var(--accent);
    padding: 7px 9px;
    border-radius: 0 6px 6px 0;
  }}
  .footer-bar {{
    margin-top: 22px;
    background: linear-gradient(90deg, #264653 0%, #2A9D8F 100%);
    color: #FFFFFF;
    border-radius: 10px;
    padding: 13px 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13.5px;
    font-weight: 600;
  }}
  .footer-bar span.tag {{
    background: rgba(255,255,255,0.18);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12.5px;
  }}
</style></head><body>
  <div class="header">
    <h1>Arquitectura Modular del Repositorio — Milano Cortina 2026 (M6-PNL)</h1>
    <div class="badge">Actividad-Individual/ · GitHub Ready</div>
  </div>

  <div class="grid-4">
    <div class="card" style="--accent: #264653;">
      <div class="card-num">Capa 1 · Persistencia</div>
      <h2>Datos (data/)</h2>
      <div class="section-title">data/raw/</div>
      <ul>
        <li><code>milano_cortina_raw.db</code><br>13,247 comentarios crudos + <code>SHA-256</code> + idioma (<code>es_ingles</code>).</li>
      </ul>
      <div class="section-title">data/processed/</div>
      <ul>
        <li><code>milano_cortina_work.db</code><br>Tablas <code>comments_work</code>, <code>classified</code> y <code>clean</code>.</li>
        <li><code>comments_*.csv</code><br>Snapshots tabulares por fase (2,400 registros).</li>
        <li><code>human_audit_80.csv</code><br>Validación <em>Gold Standard</em> (40 Dep + 40 Ext).</li>
      </ul>
      <div class="pill-note">Separación estricta entre insumos crudos inmutables y tablas procesadas.</div>
    </div>

    <div class="card" style="--accent: #2A9D8F;">
      <div class="card-num">Capa 2 · Lógica y Análisis</div>
      <h2>Código y Cuaderno</h2>
      <div class="section-title">src/</div>
      <ul>
        <li><code>extract_youtube.py</code><br>Descarga sin API Key, hashing <code>SHA-256</code>, filtro binario <code>es_ingles</code> y muestreo M1.</li>
        <li><code>render_diagrams.py</code><br>Generación reproducible de diagramas 300 dpi.</li>
      </ul>
      <div class="section-title">notebooks/</div>
      <ul>
        <li><code>GuiaM6ActInd.ipynb</code><br>Cuaderno unificado (Fases 1–6) con lectura interpretativa tras cada tabla/gráfico.</li>
      </ul>
      <div class="pill-note">Modularización: ETL desacoplado en Python + análisis narrativo en Jupyter.</div>
    </div>

    <div class="card" style="--accent: #457B9D;">
      <div class="card-num">Capa 3 · Artefactos ML</div>
      <h2>Modelos (models/)</h2>
      <div class="section-title">Versionados en Git</div>
      <ul>
        <li><code>vocab_fase4.json</code><br>Vocabulario de Train (4,546 tokens, cero <em>leakage</em>).</li>
        <li><code>splits_fase4.csv</code><br>Particiones estratificadas (Bloque × Clase) por <code>comment_hash</code>.</li>
      </ul>
      <div class="section-title">Excluidos (.gitignore)</div>
      <ul>
        <li>Checkpoints locales (<code>*.keras</code>, <code>*.pt</code>, <code>lora_distilbert/</code>).</li>
        <li><code>glove/glove.6B.100d.txt</code><br>Vectores Stanford GloVe 100d (94.8 % cobertura).</li>
      </ul>
      <div class="pill-note">Repositorio liviano: trazabilidad versionada, pesos pesados excluidos.</div>
    </div>

    <div class="card" style="--accent: #E76F51;">
      <div class="card-num">Capa 4 · Divulgación</div>
      <h2>Salidas y Gobierno</h2>
      <div class="section-title">outputs/</div>
      <ul>
        <li><code>GuiaM6ActInd.html</code> y <code>.pdf</code><br>Entregables autocontenidos (imágenes embebidas).</li>
        <li><code>figures/</code> · 12 PNG de publicación (EDA, curvas, ROC/PR, Slices, Gold Standard).</li>
        <li><code>tables/</code> · 6 CSV de métricas y auditoría.</li>
      </ul>
      <div class="section-title">Raíz del proyecto</div>
      <ul>
        <li><code>README.md</code>, <code>HANDOFF.md</code>, <code>requirements.txt</code> y <code>.gitignore</code>.</li>
      </ul>
      <div class="pill-note">Listo para entrega académica, GitHub y artículo COPE en LinkedIn.</div>
    </div>
  </div>

  <div class="footer-bar">
    <div>🔗 Trazabilidad criptográfica extremo a extremo: <strong>comment_hash = SHA-256(video_id | comment_id | texto)</strong></div>
    <span class="tag">Ejecutado en Local (Apple Silicon MPS) · Compatible con Colab</span>
  </div>
</body></html>
"""

PIPE_HTML = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><style>
{COMMON_CSS}
  body {{ height: 780px; }}
  .row {{
    display: grid;
    grid-template-columns: 1fr 42px 1fr 42px 1fr;
    align-items: stretch;
  }}
  .phase {{
    background: #FFFFFF;
    border-radius: 14px;
    border: 1.5px solid #CBD5E1;
    border-left: 7px solid var(--accent);
    padding: 16px 18px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
    min-height: 270px;
    display: flex;
    flex-direction: column;
  }}
  .phase-tag {{
    display: inline-block;
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #FFFFFF;
    background: var(--accent);
    padding: 3px 9px;
    border-radius: 6px;
    margin-bottom: 8px;
    width: fit-content;
  }}
  .phase h2 {{
    font-size: 16.5px;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 10px;
  }}
  .phase ul {{
    list-style: none;
    font-size: 13px;
    line-height: 1.48;
    color: #334155;
  }}
  .phase ul li {{
    margin-bottom: 6px;
    padding-left: 14px;
    position: relative;
  }}
  .phase ul li::before {{
    content: "•";
    color: var(--accent);
    font-size: 16px;
    line-height: 1;
    position: absolute;
    left: 0;
    top: 1px;
  }}
  .metric-box {{
    margin-top: auto;
    background: #F1F5F9;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12.2px;
    font-weight: 700;
    color: #0F172A;
    border-left: 3px solid var(--accent);
  }}
  .arrow-h {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 28px;
    font-weight: 900;
    color: #457B9D;
  }}
  .connector-row {{
    display: grid;
    grid-template-columns: 1fr 42px 1fr 42px 1fr;
    height: 46px;
    align-items: center;
  }}
  .arrow-v {{
    grid-column: 5;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 28px;
    font-weight: 900;
    color: #2A9D8F;
  }}
  .flow-hint {{
    grid-column: 1 / 5;
    font-size: 12.5px;
    font-weight: 600;
    color: #64748B;
    padding-left: 6px;
  }}
  .footer-bar {{
    margin-top: 18px;
    background: #264653;
    color: #FFFFFF;
    border-radius: 10px;
    padding: 11px 20px;
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    font-weight: 600;
  }}
</style></head><body>
  <div class="header">
    <h1>Pipeline Metodológico de Extremo a Extremo — Flujo en Serpentín (Fases 1 → 6)</h1>
    <div class="badge">16 Videos · 2,400 Comentarios (50/50) · 29 Modelos</div>
  </div>

  <!-- FILA SUPERIOR: FASE 1 -> FASE 2 -> FASE 3 -->
  <div class="row">
    <div class="phase" style="--accent: #264653;">
      <div class="phase-tag">Fase 1 · Ingesta y Muestreo</div>
      <h2>Extracción, SHA-256 y Filtro es_ingles</h2>
      <ul>
        <li><strong>16 videos</strong> (8 Deportivo + 8 Extradeportivo) sin API Key → <strong>13,247</strong> comentarios crudos.</li>
        <li>Clasificador binario <code>es_ingles</code> (<code>langdetect</code> + reglas) → <strong>10,888 en inglés (82.2 %)</strong>.</li>
        <li>Muestreo homogéneo <strong>M1</strong> (150/video + compensación intra-bloque videos 7 y 8).</li>
      </ul>
      <div class="metric-box">Salida: 2,400 comentarios (1,200 Dep / 1,200 Ext)</div>
    </div>

    <div class="arrow-h">➜</div>

    <div class="phase" style="--accent: #2A9D8F;">
      <div class="phase-tag">Fase 2 · Transformer + Auditoría</div>
      <h2>DistilBERT SST-2 y Gold Standard</h2>
      <ul>
        <li>Inferencia por lotes en Apple Silicon <strong>MPS</strong> (9.3 s, 258 com/s; confianza media <code>0.971</code>).</li>
        <li>Contraste temático: <strong>Deportivo 62.1 % pos</strong> vs. <strong>Extradeportivo 42.6 % pos</strong> (+19.5 pp).</li>
        <li>Auditoría humana <code>n = 80</code>: <strong>Acc 86.6 % · κ = 0.728</strong> (base aleatoria <code>κ = 0.879</code>).</li>
      </ul>
      <div class="metric-box">Hallazgo: 16.2 % casos 'N' forzados 84.6 % a negativo</div>
    </div>

    <div class="arrow-h">➜</div>

    <div class="phase" style="--accent: #457B9D;">
      <div class="phase-tag">Fase 3 · Limpieza y EDA Dual</div>
      <h2>Limpieza Selectiva y Contraste</h2>
      <ul>
        <li>Remueve URLs, <code>@menciones</code> y emojis <strong>preservando negaciones</strong> (<code>not/dont/no</code>) y <code>!</code> único.</li>
        <li>Prueba de sensibilidad: solo <strong>2.21 %</strong> de <em>flips</em> por estilo tipográfico.</li>
        <li>EDA separado Dep vs. Ext: correlación inversa longitud–positividad (<strong>Spearman ρ = −0.098</strong>).</li>
      </ul>
      <div class="metric-box">Salida: 2,248 válidos (≥ 2 tokens · 1,122 Dep / 1,126 Ext)</div>
    </div>
  </div>

  <!-- CONECTOR SERPENTÍN (FASE 3 baja a FASE 4 a la derecha) -->
  <div class="connector-row">
    <div class="flow-hint">↳ Flujo en serpentín: la fila superior (datos, etiquetado y EDA) conecta por la derecha con la fila inferior (modelado, entrenamiento y diagnóstico: 4 → 5 → 6)</div>
    <div class="arrow-v">⬇</div>
  </div>

  <!-- FILA INFERIOR EN SERPENTÍN: FASE 6 <- FASE 5 <- FASE 4 -->
  <div class="row">
    <div class="phase" style="--accent: #E76F51;">
      <div class="phase-tag">Fase 6 · Diagnóstico y Cierre</div>
      <h2>Evaluación Exhaustiva y Slice Analysis</h2>
      <ul>
        <li><strong>DistilBERT + LoRA (Test n=336, vs. SST-2):</strong> Acc <strong>92,26 %</strong> · Macro-F1 <strong>0,923</strong> · MCC <strong>0,846</strong>.</li>
        <li>Ordenamiento y error: <strong>ROC-AUC 0,977</strong> · <strong>AP 0,982</strong> · <strong>Brier 0,061</strong>.</li>
        <li><em>Slice Analysis</em>: global supera a especializado en recurrentes; <strong>LoRA</strong> supera 0,91 en ambos bloques.</li>
      </ul>
      <div class="metric-box">Entregables: Notebook + HTML/PDF + README + GitHub</div>
    </div>

    <div class="arrow-h">⬅</div>

    <div class="phase" style="--accent: #F4A261;">
      <div class="phase-tag">Fase 5 · Escalera Experimental</div>
      <h2>Benchmark Dual, GloVe y LoRA</h2>
      <ul>
        <li>Grid <strong>Keras 3 (backend Torch)</strong> vs. <strong>PyTorch MPS</strong> + <code>EarlyStopping</code> y curvas Train/Val.</li>
        <li>Acuerdo SST-2 (Keras 3): <code>RNN</code> (66,7 %) · <code>Seq2Seq</code> (71,7 %) · <code>BiLSTM</code> (70,5 %) · <code>+GloVe</code> (<strong>74,1 %</strong>).</li>
        <li><strong>DistilBERT + LoRA</strong> (<code>r=8, α=16</code>): solo <strong>1,09 %</strong> parámetros entrenables (72,0 s en MPS).</li>
      </ul>
      <div class="metric-box">Corrida única trazable: RUN_ID 20261204T020654Z</div>
    </div>

    <div class="arrow-h">⬅</div>

    <div class="phase" style="--accent: #2A9D8F;">
      <div class="phase-tag">Fase 4 · Split y Embeddings</div>
      <h2>Tensores sin Duplicados y GloVe</h2>
      <ul>
        <li><code>StratifiedGroupKFold</code> (Bloque × Clase): Train <strong>1.575</strong> · Val <strong>337</strong> · Test <strong>336</strong> (0 duplicados Train-Test).</li>
        <li>Vocabulario ajustado solo en Train (<strong>4.514 tokens</strong>, <code>MAX_SEQ_LEN = 36</code>, P95 = 31).</li>
        <li><strong>GloVe 100d</strong> verificado (<strong>94,7 %</strong> cobertura) + máscara de padding real en <code>BiLSTM</code>.</li>
      </ul>
      <div class="metric-box">15 grupos repetidos (33 filas) auditados con SHA-256</div>
    </div>
  </div>

  <div class="footer-bar">
    <div>📊 Regla de sistematicidad: cada tabla, figura e indicador responde a una pregunta explícita e incluye su lectura interpretativa.</div>
    <div>Milano Cortina 2026 · NLP</div>
  </div>
</body></html>
"""

def render_html_to_png(html: str, out_png: Path, width: int, height: int) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            f"--screenshot={out_png}",
            f"file://{tmp_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[OK] Renderizado: {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")
    finally:
        tmp_path.unlink(missing_ok=True)

if __name__ == "__main__":
    render_html_to_png(ARCH_HTML, FIGURES_DIR / "arquitectura_repositorio.png", 1400, 740)
    render_html_to_png(PIPE_HTML, FIGURES_DIR / "pipeline_metodologico.png", 1400, 780)
