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
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader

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


def build_stratified_work_db(
    raw_db_path: Path = RAW_DB_PATH,
    work_db_path: Path = WORK_DB_PATH,
    work_csv_path: Path = WORK_CSV_PATH,
    sample_per_video: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    """Crea una base SQLite de trabajo y un CSV con muestreo aleatorio igual por video."""
    ensure_sha256_in_raw_db(raw_db_path)
    work_db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(raw_db_path) as raw_conn:
        df_videos = pd.read_sql_query("SELECT * FROM videos", raw_conn)
        df_raw = pd.read_sql_query("SELECT * FROM comments_raw", raw_conn)

    # Coloca comment_hash como primera columna para trazabilidad inmediata
    ordered_cols = ["comment_hash"] + [c for c in df_raw.columns if c != "comment_hash"]
    df_raw = df_raw[ordered_cols]

    counts = df_raw.groupby("video_id").size()
    effective_n = int(min(sample_per_video, counts.min()))
    if effective_n < sample_per_video:
        print(
            f"[AVISO] Mínimo disponible por video = {effective_n}; "
            f"se muestrean {effective_n} comentarios por video para mantener equilibrio exacto."
        )

    sampled_parts = []
    for vid, grp in df_raw.groupby("video_id", sort=False):
        sampled_parts.append(grp.sample(n=effective_n, random_state=seed))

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
    print(
        f"Base de TRABAJO guardada en {work_db_path} y CSV en {work_csv_path} "
        f"({len(df_work)} comentarios: {effective_n} por video, seed={seed}, con SHA-256).",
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
