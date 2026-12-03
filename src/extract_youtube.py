"""Pipeline de extracción de comentarios de YouTube (Milano Cortina 2026).

Extrae los comentarios disponibles de los 10 videos seleccionados hacia una base
de datos SQLite cruda (data/raw/milano_cortina_raw.db) identificando el video de
procedencia y asignando un identificador criptográfico SHA-256 (comment_hash) a
cada comentario para trazabilidad extremo a extremo. Luego genera una muestra
aleatoria estratificada de igual tamaño por video en la base de trabajo
(data/processed/milano_cortina_work.db) y CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langdetect import DetectorFactory, detect_langs
from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader

DetectorFactory.seed = 42

_LANG_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_LANG_EMAIL_RE = re.compile(r"\b[\w.-]+@[\w.-]+\.\w+\b")
_LANG_MENTION_RE = re.compile(r"@[\w\-\.]+")
_LANG_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_LANG_NON_LATIN_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
_NON_EN_WORDS = {
    "una", "uno", "que", "para", "muy", "pero", "como", "esta", "este", "gracias",
    "maravilla", "hermoso", "felicidades", "vamos", "bien", "todo", "todos", "nada",
    "valeu", "muito", "obrigado", "obrigada", "parabens", "ainda", "esse", "essa",
    "voce", "nao", "brasil", "arrasou", "garoto", "melhor", "lindo", "orgulho",
    "das", "der", "die", "und", "ist", "nicht", "sehr", "aber", "mit", "ein", "eine",
    "merci", "tres", "cest", "avec", "pour", "dans", "mais", "bravo", "magnifique",
    "bellissimo", "forza", "grazie", "che", "sono", "tutto", "sempre",
}
_EN_SHORT_LEXICON = {
    "the", "and", "is", "are", "was", "were", "that", "this", "for", "with", "have",
    "has", "not", "but", "you", "they", "she", "he", "her", "his", "it", "in", "on",
    "of", "to", "so", "very", "just", "what", "who", "why", "how", "all", "from",
    "bingo", "goat", "legend", "proud", "love", "amazing", "awesome", "great", "best",
    "win", "won", "gold", "medal", "save", "yes", "no", "wow", "congrats",
    "congratulations", "incredible", "insane", "respect", "hero", "queen", "king",
    "champion", "champions", "team", "usa", "canada", "norway", "brazil", "italy",
    "shame", "sad", "sorry", "terrible", "horrible", "cheat", "cheating", "fake",
    "disgusting", "awful", "wtf", "lol", "lmao", "nice", "cool", "fire", "epic",
    "brilliant", "deserved", "beast", "unreal", "beautiful", "pure", "class",
    "trash", "joke", "embarrassing", "pathetic", "crazy", "insane", "sick", "wild",
    "true", "facts", "exactly", "agree", "agreed", "nope", "yep", "yeah", "damn",
}


def classify_english_comment(
    text: str,
    min_en_prob: float = 0.70,
) -> tuple[str, float, int]:
    """Clasificador binario determinista de idioma inglés para comentarios de YouTube.

    Combina:
      1) Filtro estructural determinista (descarta alfabetos no latinos y solo emojis/símbolos).
      2) Pre-limpieza de @menciones, URLs y timestamps para evitar ruido en el detector.
      3) Clasificación probabilística con langdetect (seed=42) + regla de rescate para
         comentarios breves inequívocamente en inglés (1–4 palabras, ej. 'Bingo!', 'So proud!').

    Retorna: (lang_detected, en_prob, is_english [0|1]).
    """
    raw = text if isinstance(text, str) else ""
    if _LANG_NON_LATIN_RE.search(raw):
        return ("non_latin", 0.0, 0)

    cleaned = _LANG_URL_RE.sub(" ", raw)
    cleaned = _LANG_EMAIL_RE.sub(" ", cleaned)
    cleaned = _LANG_MENTION_RE.sub(" ", cleaned)
    cleaned = _LANG_TIMESTAMP_RE.sub(" ", cleaned)
    words = re.findall(r"[A-Za-zÀ-ÿ]+", cleaned)
    if not words:
        return ("no_text", 0.0, 0)

    lower_words = [w.lower() for w in words]
    joined = " ".join(words)

    try:
        probs = detect_langs(joined)
        top_lang = probs[0].lang
        en_prob = next((float(p.prob) for p in probs if p.lang == "en"), 0.0)
    except Exception:
        top_lang, en_prob = "err", 0.0

    # Si langdetect confirma inglés con confianza suficiente
    if top_lang == "en" and en_prob >= min_en_prob:
        # Evitar falsos positivos si el texto corto tiene palabras claramente ES/PT/DE/FR
        if len(lower_words) <= 5 and any(w in _NON_EN_WORDS for w in lower_words):
            return ("non_en_short", round(en_prob, 4), 0)
        return ("en", round(en_prob, 4), 1)

    # Regla de rescate para frases ultra-cortas (1–4 palabras) en inglés
    # donde los n-gramas de caracteres de langdetect pierden precisión (ej. "Bingo!", "So proud!")
    if 1 <= len(lower_words) <= 4:
        has_non_en_diacritic = bool(re.search(r"[ñ¿¡ãõçßäöüáéíóúâêîôû]", joined.lower()))
        has_non_en_word = any(w in _NON_EN_WORDS for w in lower_words)
        has_en_anchor = any(w in _EN_SHORT_LEXICON for w in lower_words)
        if has_en_anchor and not has_non_en_diacritic and not has_non_en_word:
            return ("en_short", round(max(en_prob, 0.75), 4), 1)

    return (top_lang, round(en_prob, 4), 0)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DB_PATH = PROJECT_ROOT / "data" / "raw" / "milano_cortina_raw.db"
WORK_DB_PATH = PROJECT_ROOT / "data" / "processed" / "milano_cortina_work.db"
WORK_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "comments_work.csv"

VIDEOS_CORPUS: list[dict[str, str]] = [
    {
        "video_id": "Dg0h9iZ1ZAg",
        "bloque": "Deportivo",
        "tema": "Oro de Alysa Liu en patinaje artístico femenino",
        "canal": "Team USA",
        "url": "https://www.youtube.com/watch?v=Dg0h9iZ1ZAg",
    },
    {
        "video_id": "kk8mvmcyvro",
        "bloque": "Deportivo",
        "tema": "Caída de Lindsey Vonn en el descenso alpino",
        "canal": "NBC 7 San Diego",
        "url": "https://www.youtube.com/watch?v=kk8mvmcyvro",
    },
    {
        "video_id": "5m_C0vZWurI",
        "bloque": "Deportivo",
        "tema": "Final Hockey Masculino EE. UU. vs. Canadá (2-1 OT)",
        "canal": "Olympic Games",
        "url": "https://www.youtube.com/watch?v=5m_C0vZWurI",
    },
    {
        "video_id": "8sygyprOF1c",
        "bloque": "Deportivo",
        "tema": "Mikhail Shaidorov (Kazajistán) oro en patinaje masculino",
        "canal": "Olympic Games",
        "url": "https://www.youtube.com/watch?v=8sygyprOF1c",
    },
    {
        "video_id": "sVxp5fYfVHk",
        "bloque": "Deportivo",
        "tema": "Lucas Pinheiro Braathen: primer oro invernal de Brasil",
        "canal": "Olympic Games",
        "url": "https://www.youtube.com/watch?v=sVxp5fYfVHk",
    },
    {
        "video_id": "A042bvJPWSI",
        "bloque": "Deportivo",
        "tema": "Johannes Høsflot Klæbo: dominio histórico (6 oros)",
        "canal": "FIS Cross Country",
        "url": "https://www.youtube.com/watch?v=A042bvJPWSI",
    },
    {
        "video_id": "qPzw0DRBmlg",
        "bloque": "Deportivo",
        "tema": "Final Hockey Femenino EE. UU. vs. Canadá (2-1 OT)",
        "canal": "Team USA",
        "url": "https://www.youtube.com/watch?v=qPzw0DRBmlg",
    },
    {
        "video_id": "Qq6269aWBc4",
        "bloque": "Deportivo",
        "tema": "Ilia Malinin sella el oro por equipos para EE. UU. en patinaje",
        "canal": "Team USA",
        "url": "https://www.youtube.com/watch?v=Qq6269aWBc4",
    },
    {
        "video_id": "GcP_03CiKYo",
        "bloque": "Extradeportivo",
        "tema": "Opinión local y protestas en Milán (ICE e impacto)",
        "canal": "CNN",
        "url": "https://www.youtube.com/watch?v=GcP_03CiKYo",
    },
    {
        "video_id": "8APbIzQ1OYI",
        "bloque": "Extradeportivo",
        "tema": "Polémica arbitral en curling (double-touch Canadá/GB)",
        "canal": "Associated Press",
        "url": "https://www.youtube.com/watch?v=8APbIzQ1OYI",
    },
    {
        "video_id": "awrfCJ7FZuk",
        "bloque": "Extradeportivo",
        "tema": "Ambiente, gastronomía y experiencia de visitante",
        "canal": "Mark Wiens",
        "url": "https://www.youtube.com/watch?v=awrfCJ7FZuk",
    },
    {
        "video_id": "iBUBd2qy94s",
        "bloque": "Extradeportivo",
        "tema": "Ceremonia de Apertura en San Siro: concurrencia y recepción",
        "canal": "Olympic Games",
        "url": "https://www.youtube.com/watch?v=iBUBd2qy94s",
    },
    {
        "video_id": "N87njSh0gK0",
        "bloque": "Extradeportivo",
        "tema": "Medal-Gate: medallas defectuosas que se rompen",
        "canal": "CNN",
        "url": "https://www.youtube.com/watch?v=N87njSh0gK0",
    },
    {
        "video_id": "lmYwHog8tfA",
        "bloque": "Extradeportivo",
        "tema": "Descalificación de Vladyslav Heraskevych por casco homenaje",
        "canal": "CNN",
        "url": "https://www.youtube.com/watch?v=lmYwHog8tfA",
    },
    {
        "video_id": "i9mZIIi3tgE",
        "bloque": "Extradeportivo",
        "tema": "Mariah Carey en la Ceremonia de Apertura (Volare / espectáculo)",
        "canal": "Mariah Carey",
        "url": "https://www.youtube.com/watch?v=i9mZIIi3tgE",
    },
    {
        "video_id": "LY0XM_DfgDo",
        "bloque": "Extradeportivo",
        "tema": "Ceremonia de Clausura en la Arena de Verona",
        "canal": "Olympic Games",
        "url": "https://www.youtube.com/watch?v=LY0XM_DfgDo",
    },
]


def compute_comment_sha256(video_id: str, comment_id: str, comentario: str) -> str:
    """Genera un hash SHA-256 determinista para trazabilidad única por comentario."""
    payload = f"{video_id}|{comment_id}|{comentario}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _download_single_video(
    video: dict[str, str],
    max_per_video: int | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Descarga los comentarios de un video usando youtube-comment-downloader."""
    downloader = YoutubeCommentDownloader()
    extracted_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    gen = downloader.get_comments_from_url(video["url"], sort_by=SORT_BY_POPULAR)
    for idx, c in enumerate(gen):
        text = (c.get("text") or "").strip()
        if not text:
            continue
        cid = str(c.get("cid") or f"{video['video_id']}_{idx}")
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        chash = compute_comment_sha256(video["video_id"], cid, text)
        rows.append(
            {
                "comment_hash": chash,
                "comment_id": cid,
                "video_id": video["video_id"],
                "bloque": video["bloque"],
                "tema": video["tema"],
                "canal": video["canal"],
                "autor": c.get("author") or "",
                "comentario": text,
                "likes": str(c.get("votes") or "0"),
                "fecha_relativa": c.get("time") or "",
                "es_respuesta": 1 if c.get("reply") else 0,
                "extracted_at": extracted_at,
            }
        )
        if max_per_video is not None and len(rows) >= max_per_video:
            break

    print(
        f"[OK] {video['video_id']} ({video['canal']}): {len(rows)} comentarios descargados",
        flush=True,
    )
    return video, rows


def init_raw_db(conn: sqlite3.Connection) -> None:
    """Inicializa el esquema relacional en la base de datos SQLite cruda."""
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            bloque TEXT NOT NULL,
            tema TEXT NOT NULL,
            canal TEXT NOT NULL,
            url TEXT NOT NULL,
            raw_comment_count INTEGER DEFAULT 0,
            extracted_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS comments_raw (
            comment_hash TEXT PRIMARY KEY,
            comment_id TEXT UNIQUE NOT NULL,
            video_id TEXT NOT NULL,
            bloque TEXT NOT NULL,
            tema TEXT NOT NULL,
            canal TEXT NOT NULL,
            autor TEXT,
            comentario TEXT NOT NULL,
            likes TEXT,
            fecha_relativa TEXT,
            es_respuesta INTEGER DEFAULT 0,
            extracted_at TEXT NOT NULL,
            FOREIGN KEY (video_id) REFERENCES videos(video_id)
        );

        CREATE INDEX IF NOT EXISTS idx_comments_raw_video_id
            ON comments_raw(video_id);
        """
    )


def ensure_sha256_in_raw_db(raw_db_path: Path = RAW_DB_PATH) -> int:
    """Asegura que la tabla comments_raw tenga la columna SHA-256 comment_hash poblada."""
    with sqlite3.connect(raw_db_path) as conn:
        cols = [
            r[1] for r in conn.execute("PRAGMA table_info(comments_raw)").fetchall()
        ]
        if "comment_hash" not in cols:
            conn.execute("ALTER TABLE comments_raw ADD COLUMN comment_hash TEXT")
        rows = conn.execute(
            "SELECT comment_id, video_id, comentario FROM comments_raw WHERE comment_hash IS NULL OR comment_hash = ''"
        ).fetchall()
        if rows:
            updates = [
                (compute_comment_sha256(vid, cid, txt), cid)
                for cid, vid, txt in rows
            ]
            conn.executemany(
                "UPDATE comments_raw SET comment_hash = ? WHERE comment_id = ?",
                updates,
            )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_comments_raw_hash ON comments_raw(comment_hash)"
        )
        conn.commit()
        return len(rows)


def extract_all_to_raw_db(
    raw_db_path: Path = RAW_DB_PATH,
    max_per_video: int | None = None,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Extrae comentarios de todos los videos y los persiste en la BD raw."""
    raw_db_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_db_path.exists():
        raw_db_path.unlink()

    all_rows: list[dict[str, Any]] = []
    video_counts: dict[str, int] = {}
    extracted_at = datetime.now(timezone.utc).isoformat()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_download_single_video, v, max_per_video): v
            for v in VIDEOS_CORPUS
        }
        for fut in as_completed(futures):
            v = futures[fut]
            try:
                _, rows = fut.result()
                all_rows.extend(rows)
                video_counts[v["video_id"]] = len(rows)
            except Exception as exc:
                print(f"[ERROR] {v['video_id']}: {exc}", flush=True)
                video_counts[v["video_id"]] = 0

    with sqlite3.connect(raw_db_path) as conn:
        init_raw_db(conn)
        conn.executemany(
            """
            INSERT OR REPLACE INTO videos
                (video_id, bloque, tema, canal, url, raw_comment_count, extracted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    v["video_id"],
                    v["bloque"],
                    v["tema"],
                    v["canal"],
                    v["url"],
                    video_counts.get(v["video_id"], 0),
                    extracted_at,
                )
                for v in VIDEOS_CORPUS
            ],
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO comments_raw
                (comment_hash, comment_id, video_id, bloque, tema, canal, autor,
                 comentario, likes, fecha_relativa, es_respuesta, extracted_at)
            VALUES (:comment_hash, :comment_id, :video_id, :bloque, :tema, :canal,
                    :autor, :comentario, :likes, :fecha_relativa, :es_respuesta, :extracted_at)
            """,
            all_rows,
        )
        conn.commit()
        df_summary = pd.read_sql_query(
            "SELECT video_id, bloque, canal, raw_comment_count FROM videos", conn
        )

    print(
        f"\nBase RAW guardada en {raw_db_path} ({len(all_rows)} comentarios totales).",
        flush=True,
    )
    return df_summary


def annotate_language_in_raw_db(
    raw_db_path: Path = RAW_DB_PATH,
    min_en_prob: float = 0.70,
    force_reannotate: bool = False,
) -> pd.DataFrame:
    """Clasifica y persiste lang_detected, en_prob e is_english en comments_raw y videos."""
    with sqlite3.connect(raw_db_path) as conn:
        cols_raw = {
            r[1] for r in conn.execute("PRAGMA table_info(comments_raw)").fetchall()
        }
        if "lang_detected" not in cols_raw:
            conn.execute("ALTER TABLE comments_raw ADD COLUMN lang_detected TEXT")
        if "en_prob" not in cols_raw:
            conn.execute("ALTER TABLE comments_raw ADD COLUMN en_prob REAL")
        if "is_english" not in cols_raw:
            conn.execute("ALTER TABLE comments_raw ADD COLUMN is_english INTEGER")

        cols_vid = {
            r[1] for r in conn.execute("PRAGMA table_info(videos)").fetchall()
        }
        if "english_comment_count" not in cols_vid:
            conn.execute("ALTER TABLE videos ADD COLUMN english_comment_count INTEGER DEFAULT 0")

        where_clause = "" if force_reannotate else "WHERE is_english IS NULL"
        rows = conn.execute(
            f"SELECT comment_hash, comentario FROM comments_raw {where_clause}"
        ).fetchall()

        if rows:
            DetectorFactory.seed = 42
            updates = []
            for chash, txt in rows:
                lang, prob, is_en = classify_english_comment(txt, min_en_prob=min_en_prob)
                updates.append((lang, prob, is_en, chash))
            conn.executemany(
                "UPDATE comments_raw SET lang_detected = ?, en_prob = ?, is_english = ? WHERE comment_hash = ?",
                updates,
            )

        conn.execute(
            """
            UPDATE videos
               SET english_comment_count = (
                   SELECT COUNT(*) FROM comments_raw c
                    WHERE c.video_id = videos.video_id AND c.is_english = 1
               )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_comments_raw_is_english ON comments_raw(is_english)"
        )
        conn.commit()
        df_lang_summary = pd.read_sql_query(
            "SELECT video_id, bloque, tema, raw_comment_count, english_comment_count FROM videos",
            conn,
        )
    return df_lang_summary


def build_stratified_work_db(
    raw_db_path: Path = RAW_DB_PATH,
    work_db_path: Path = WORK_DB_PATH,
    work_csv_path: Path = WORK_CSV_PATH,
    sample_per_video: int = 150,
    seed: int = 42,
    english_only: bool = True,
    min_en_prob: float = 0.70,
    preserve_block_totals: bool = True,
) -> pd.DataFrame:
    """Crea la base SQLite de trabajo y CSV con muestreo estratificado en inglés.

    Si `english_only=True`, clasifica primero el idioma de todos los comentarios en la
    base raw y muestrea únicamente sobre `is_english = 1`. Si algún video tiene menos
    comentarios en inglés que `sample_per_video` y `preserve_block_totals=True`, toma
    el 100 % disponible de ese video y redistribuye el déficit de manera equitativa
    entre los demás videos del mismo bloque (manteniendo 900 Deportivo + 600 Extradeportivo).
    """
    ensure_sha256_in_raw_db(raw_db_path)
    annotate_language_in_raw_db(raw_db_path, min_en_prob=min_en_prob)
    work_db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(raw_db_path) as raw_conn:
        df_videos = pd.read_sql_query("SELECT * FROM videos", raw_conn)
        df_raw = pd.read_sql_query("SELECT * FROM comments_raw", raw_conn)

    # Coloca comment_hash como primera columna para trazabilidad inmediata
    ordered_cols = ["comment_hash"] + [c for c in df_raw.columns if c != "comment_hash"]
    df_raw = df_raw[ordered_cols]

    df_pool = df_raw[df_raw["is_english"] == 1].copy() if english_only else df_raw.copy()

    # Calcular cuotas por video dentro de cada bloque (preservando el total por bloque)
    available_by_vid = df_pool.groupby("video_id").size().to_dict()
    quotas: dict[str, int] = {}

    for bloque, grp_v in df_videos.groupby("bloque", sort=False):
        vids = grp_v["video_id"].tolist()
        target_block = sample_per_video * len(vids)
        for vid in vids:
            quotas[vid] = min(sample_per_video, int(available_by_vid.get(vid, 0)))

        if preserve_block_totals:
            deficit = target_block - sum(quotas[v] for v in vids)
            # Redistribución determinista round-robin entre videos del mismo bloque con excedente
            while deficit > 0:
                progressed = False
                for vid in sorted(vids):
                    if quotas[vid] < int(available_by_vid.get(vid, 0)) and deficit > 0:
                        quotas[vid] += 1
                        deficit -= 1
                        progressed = True
                if not progressed:
                    break

    sampled_parts = []
    for vid in df_videos["video_id"].tolist():
        grp = df_pool[df_pool["video_id"] == vid]
        q = quotas.get(vid, 0)
        if q > 0:
            sampled_parts.append(grp.sample(n=q, random_state=seed))

    df_work = pd.concat(sampled_parts, ignore_index=True)

    sample_counts = df_work.groupby("video_id").size().to_dict()
    df_videos["sampled_comment_count"] = df_videos["video_id"].map(
        lambda x: int(sample_counts.get(x, 0))
    )

    if work_db_path.exists():
        work_db_path.unlink()

    with sqlite3.connect(work_db_path) as work_conn:
        df_videos.to_sql("videos", work_conn, index=False)
        df_work.to_sql("comments_work", work_conn, index=False)
        work_conn.execute(
            "CREATE UNIQUE INDEX idx_comments_work_hash ON comments_work(comment_hash)"
        )
        work_conn.execute(
            "CREATE INDEX idx_comments_work_video_id ON comments_work(video_id)"
        )
        work_conn.commit()

    df_work.to_csv(work_csv_path, index=False, encoding="utf-8")
    bloque_summary = df_work.groupby("bloque").size().to_dict()
    print(
        f"Base de TRABAJO guardada en {work_db_path} y CSV en {work_csv_path} "
        f"({len(df_work)} comentarios | english_only={english_only} | bloques={bloque_summary} | seed={seed}).",
        flush=True,
    )
    return df_work


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrae comentarios de YouTube a SQLite con SHA-256.")
    parser.add_argument(
        "--max-per-video",
        type=int,
        default=None,
        help="Tope opcional por video para la extracción raw (None = todos los disponibles).",
    )
    parser.add_argument(
        "--sample-per-video",
        type=int,
        default=150,
        help="Número de comentarios aleatorios por video en la base de trabajo.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria.")
    parser.add_argument(
        "--resample-only",
        action="store_true",
        help="No vuelve a descargar; asegura SHA-256 en la BD raw y regenera la BD de trabajo.",
    )
    args = parser.parse_args()

    if not args.resample_only:
        extract_all_to_raw_db(max_per_video=args.max_per_video)
    build_stratified_work_db(sample_per_video=args.sample_per_video, seed=args.seed)


if __name__ == "__main__":
    main()
