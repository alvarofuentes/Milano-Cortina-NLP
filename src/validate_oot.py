"""Validación Out-of-Time (OOT) de seguridad contra sobreentrenamiento para DistilBERT + LoRA.

1) Entrena y guarda el adaptador LoRA (models/lora_distilbert/) sobre la partición congelada
   de models/splits_fase4.csv (exactamente los mismos hiperparámetros de la Fase 5).
2) Descarga hasta 30 comentarios más recientes en inglés (SORT_BY_RECENT) por cada uno de
   los 16 videos, excluyendo cualquier comment_hash o texto limpio presente en Train/Val/Test.
3) Evalúa el adaptador LoRA guardado frente a DistilBERT SST-2 en OOT y compara contra Test
   in-time (Accuracy, Macro-F1, MCC, ROC-AUC, AP, Brier y curvas ROC/PR).
"""
from __future__ import annotations

import copy
import os
import random
import re
import sqlite3
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extract_youtube import VIDEOS_CORPUS, classify_english_comment, compute_comment_sha256

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WORK_DB_PATH = DATA_PROCESSED_DIR / "milano_cortina_work.db"
MODELS_DIR = PROJECT_ROOT / "models"
LORA_DIR = MODELS_DIR / "lora_distilbert"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

SEED = 42
OOT_PER_VIDEO = 30

# Reglas de normalización idénticas a la Fase 3
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.-]+@[\w.-]+\.\w+\b")
MENTION_RE = re.compile(r"@[\w\-\.]+")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
EMOJI_RE = re.compile(
    "[\U0001F1E0-\U0001F1FF\U0001F300-\U0001F9FF\U0001FA00-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+",
    flags=re.UNICODE,
)


def is_mostly_upper(text: str) -> bool:
    letters = [c for c in str(text or "") if c.isalpha()]
    return len(letters) >= 10 and (sum(c.isupper() for c in letters) / len(letters)) >= 0.70


def clean_for_transformer(text: str) -> str:
    t = str(text or "").replace("\u200b", " ").replace("\xa0", " ")
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    t = EMOJI_RE.sub(" ", TIMESTAMP_RE.sub(" ", MENTION_RE.sub(" ", EMAIL_RE.sub(" ", URL_RE.sub(" ", t)))))
    t = re.sub(r'[""]+', " ", t)
    t = re.sub(r"!{2,}", "!", t)
    t = re.sub(r"\?{2,}", "?", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower() if is_mostly_upper(t) else t


def norm_text_key(text: str) -> str:
    t = clean_for_transformer(text).lower()
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(w for w in t.split() if len(w) > 1 or w == "i")


def download_oot_for_video(video: dict, seen_hashes: set[str], seen_texts: set[str], target_n: int = OOT_PER_VIDEO) -> list[dict]:
    downloader = YoutubeCommentDownloader()
    rows: list[dict] = []
    local_texts: set[str] = set()
    try:
        gen = downloader.get_comments_from_url(video["url"], sort_by=SORT_BY_RECENT)
        for idx, c in enumerate(gen):
            if idx >= 450:  # tope de seguridad por video
                break
            text = (c.get("text") or "").strip()
            if not text:
                continue
            cid = str(c.get("cid") or f"oot_{video['video_id']}_{idx}")
            chash = compute_comment_sha256(video["video_id"], cid, text)
            if chash in seen_hashes:
                continue
            lang, en_prob, is_en = classify_english_comment(text)
            if not is_en:
                continue
            t_norm = norm_text_key(text)
            if len(t_norm.split()) < 2 or t_norm in seen_texts or t_norm in local_texts:
                continue
            local_texts.add(t_norm)
            rows.append({
                "comment_hash": chash,
                "video_id": video["video_id"],
                "bloque": video["bloque"],
                "tema": video["tema"],
                "canal": video["canal"],
                "autor": c.get("author") or "",
                "fecha_relativa": c.get("time") or "",
                "comentario": text,
                "comentario_sin_ruido": clean_for_transformer(text),
                "lang_detected": lang,
                "en_prob": en_prob,
            })
            if len(rows) >= target_n:
                break
    except Exception as exc:
        print(f"[WARN] {video['video_id']}: {exc}", flush=True)
    print(f"  [OOT] {video['video_id']} ({video['bloque'][:3]}): {len(rows)} comentarios nuevos en inglés", flush=True)
    return rows


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    # 1. Cargar particiones congeladas y textos existentes para exclusión estricta
    splits = pd.read_csv(MODELS_DIR / "splits_fase4.csv")
    with sqlite3.connect(WORK_DB_PATH) as conn:
        df_clean = pd.read_sql_query(
            "SELECT comment_hash, comentario, comentario_sin_ruido, comentario_limpio, sentiment_encoded FROM comments_clean",
            conn,
        )
    df_m = splits[["comment_hash", "split"]].merge(df_clean, on="comment_hash", how="inner")
    df_tr = df_m[df_m["split"] == "train"].reset_index(drop=True)
    df_va = df_m[df_m["split"] == "val"].reset_index(drop=True)
    df_te = df_m[df_m["split"] == "test"].reset_index(drop=True)

    seen_hashes = set(df_clean["comment_hash"])
    seen_texts = set(df_clean["comentario"].apply(norm_text_key))

    # 2. Entrenar y guardar adaptador LoRA en models/lora_distilbert/ (o cargarlo si ya existe)
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def make_loader(texts, labels, bs, shuffle=False):
        enc = tok(list(texts), truncation=True, padding=True, max_length=128, return_tensors="pt")
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.long))
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, generator=torch.Generator().manual_seed(SEED) if shuffle else None)

    if not (LORA_DIR / "adapter_config.json").exists():
        print("Entrenando y guardando adaptador DistilBERT + LoRA en models/lora_distilbert/...")
        base = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["q_lin", "v_lin"])
        model = get_peft_model(base, cfg).to(device)

        tr_ld = make_loader(df_tr["comentario_sin_ruido"], df_tr["sentiment_encoded"].values, bs=32, shuffle=True)
        va_ld = make_loader(df_va["comentario_sin_ruido"], df_va["sentiment_encoded"].values, bs=64, shuffle=False)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

        best_vl, best_st = float("inf"), copy.deepcopy(model.state_dict())
        t0 = time.perf_counter()
        for ep in range(4):
            model.train()
            for ids, mask, yb in tr_ld:
                ids, mask, yb = ids.to(device), mask.to(device), yb.to(device)
                opt.zero_grad()
                out = model(input_ids=ids, attention_mask=mask, labels=yb)
                out.loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            vl, vt = 0.0, 0
            with torch.no_grad():
                for ids, mask, yb in va_ld:
                    out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=yb.to(device))
                    vl += out.loss.item() * len(yb)
                    vt += len(yb)
            if vl / vt < best_vl:
                best_vl, best_st = vl / vt, copy.deepcopy(model.state_dict())
        if device.type == "mps":
            torch.mps.synchronize()
        print(f"LoRA entrenado en {time.perf_counter() - t0:.2f} s (best val_loss={best_vl:.4f}).")
        model.load_state_dict(best_st)
        LORA_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(LORA_DIR)
        tok.save_pretrained(LORA_DIR)
        adapter_mb = sum(p.stat().st_size for p in LORA_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"Adaptador guardado en {LORA_DIR} ({adapter_mb:.2f} MB).")
    else:
        print(f"Cargando adaptador LoRA guardado desde {LORA_DIR}...")
        base = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
        model = PeftModel.from_pretrained(base, LORA_DIR).to(device)

    model.eval()

    def predict_lora(texts) -> np.ndarray:
        ld = make_loader(texts, np.zeros(len(texts), dtype=int), bs=64, shuffle=False)
        probs = []
        with torch.no_grad():
            for ids, mask, _ in ld:
                p = torch.softmax(model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits, dim=-1)[:, 1]
                probs.append(p.cpu().numpy())
        return np.clip(np.concatenate(probs), 1e-6, 1 - 1e-6)

    # 3. Extraer muestra OOT (hasta 30 comentarios más recientes en inglés por video)
    print("\nDescargando muestra Out-of-Time (OOT, SORT_BY_RECENT, hasta 30/video)...")
    oot_rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(download_oot_for_video, v, seen_hashes, seen_texts, OOT_PER_VIDEO) for v in VIDEOS_CORPUS]
        for f in as_completed(futs):
            oot_rows.extend(f.result())

    df_oot = pd.DataFrame(oot_rows)
    print(f"\nTotal comentarios OOT únicos recolectados: {len(df_oot)} ({df_oot['bloque'].value_counts().to_dict()})")

    # 4. Etiquetar OOT con DistilBERT SST-2 (referencia) y predecir con LoRA guardado
    clf_sst2 = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english", device="mps" if device.type == "mps" else -1)
    res_oot = clf_sst2(df_oot["comentario"].tolist(), batch_size=32, truncation=True, max_length=512)
    df_oot["sst2_label"] = [1 if r["label"] == "POSITIVE" else 0 for r in res_oot]
    df_oot["sst2_score"] = [round(float(r["score"]), 6) for r in res_oot]

    probs_te = predict_lora(df_te["comentario_sin_ruido"])
    probs_oot = predict_lora(df_oot["comentario_sin_ruido"])
    df_oot["lora_prob"] = probs_oot.round(6)
    df_oot["lora_pred"] = (probs_oot >= 0.50).astype(int)
    df_oot.to_csv(DATA_PROCESSED_DIR / "comments_oot.csv", index=False, encoding="utf-8")

    # 5. Tabla comparativa: Test in-time vs. OOT global vs. OOT Deportivo vs. OOT Extradeportivo
    def calc_metrics(name, yt, pr):
        yp = (pr >= 0.50).astype(int)
        return {
            "Conjunto": name,
            "n": len(yt),
            "% Pos (SST-2)": round(float(np.mean(yt) * 100), 2),
            "Accuracy": round(float(accuracy_score(yt, yp)), 4),
            "Balanced Acc": round(float(balanced_accuracy_score(yt, yp)), 4),
            "F1 Pos": round(float(f1_score(yt, yp, pos_label=1)), 4),
            "F1 Neg": round(float(f1_score(yt, yp, pos_label=0)), 4),
            "Macro-F1": round(float(f1_score(yt, yp, average="macro")), 4),
            "MCC": round(float(matthews_corrcoef(yt, yp)), 4),
            "Kappa": round(float(cohen_kappa_score(yt, yp)), 4),
            "ROC-AUC": round(float(roc_auc_score(yt, pr)), 4),
            "AP": round(float(average_precision_score(yt, pr)), 4),
            "Brier": round(float(brier_score_loss(yt, pr)), 4),
            "Log-Loss": round(float(log_loss(yt, pr)), 4),
        }

    m_dep = (df_oot["bloque"] == "Deportivo").to_numpy()
    m_ext = (df_oot["bloque"] == "Extradeportivo").to_numpy()
    rows = [
        calc_metrics("Test In-Time (SORT_BY_POPULAR)", df_te["sentiment_encoded"].values, probs_te),
        calc_metrics("OOT Global (SORT_BY_RECENT)", df_oot["sst2_label"].values, probs_oot),
        calc_metrics("OOT — Deportivo", df_oot.loc[m_dep, "sst2_label"].values, probs_oot[m_dep]),
        calc_metrics("OOT — Extradeportivo", df_oot.loc[m_ext, "sst2_label"].values, probs_oot[m_ext]),
    ]
    df_res = pd.DataFrame(rows)
    df_res.to_csv(TABLES_DIR / "validacion_oot_resultados.csv", index=False, encoding="utf-8")
    print("\n=== COMPARATIVA DE SEGURIDAD: TEST IN-TIME vs. OOT (DistilBERT + LoRA) ===")
    print(df_res.to_string(index=False))

    # 6. Gráfico comparativo (Matriz confusión OOT + Curvas ROC + Curvas Precision-Recall)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    cm_oot = confusion_matrix(df_oot["sst2_label"].values, df_oot["lora_pred"].values)
    ConfusionMatrixDisplay(cm_oot, display_labels=["Negativo", "Positivo"]).plot(
        ax=axes[0], cmap="Oranges", colorbar=False, values_format="d"
    )
    axes[0].set_title(
        f"Matriz OOT (n={len(df_oot)})\nAcc={rows[1]['Accuracy']:.3f} | MCC={rows[1]['MCC']:.3f}",
        fontsize=10.5, fontweight="bold",
    )
    axes[0].grid(False)

    for label_s, yt, pr, col, ls in [
        ("Test In-Time", df_te["sentiment_encoded"].values, probs_te, "#264653", "-"),
        ("OOT Reciente", df_oot["sst2_label"].values, probs_oot, "#E76F51", "--"),
    ]:
        fpr, tpr, _ = roc_curve(yt, pr)
        prec, rec, _ = precision_recall_curve(yt, pr)
        axes[1].plot(fpr, tpr, lw=2.2, ls=ls, color=col, label=f"{label_s} (AUC={roc_auc_score(yt, pr):.3f})")
        axes[2].plot(rec, prec, lw=2.2, ls=ls, color=col, label=f"{label_s} (AP={average_precision_score(yt, pr):.3f})")

    axes[1].plot([0, 1], [0, 1], ":", color="gray")
    axes[1].set_title("Curvas ROC: Test In-Time vs. OOT", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR"); axes[1].legend(loc="lower right", fontsize=8.8)

    axes[2].set_title("Curvas Precision-Recall: Test In-Time vs. OOT", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision"); axes[2].legend(loc="lower left", fontsize=8.8)

    plt.tight_layout()
    out_fig = FIGURES_DIR / "validacion_oot_distilbert_lora.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    print(f"\nFigura OOT guardada en: {out_fig}")


if __name__ == "__main__":
    main()
