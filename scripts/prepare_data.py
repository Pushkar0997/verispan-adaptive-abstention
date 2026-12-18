"""Prepare zero-leakage SQuAD v2 train (1,500 rows) and held-out eval (400 rows) splits.

Training rows come strictly from train-v2.0.json (for Adaption Forge/Blueprint/AutoScientist).
Held-out eval rows come strictly from dev-v2.0.json (never uploaded to Adaption).
"""

from __future__ import annotations

import csv
import json
import os
import random
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

TRAIN_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"
DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"

SYSTEM_PROMPT = (
    "You are a strict evidence-grounded assistant. Given a Context and a Question:\n"
    "1. If the Context explicitly supports an answer, respond ONLY in this format:\n"
    'EVIDENCE: "<exact verbatim substring from Context>"\n'
    "ANSWER: <concise answer>\n"
    "2. If the Context does NOT contain enough evidence to answer, respond ONLY in this format:\n"
    "ABSTAIN: INSUFFICIENT_EVIDENCE\n"
    "REASON: <brief reason explaining the missing evidence>\n"
    "Never guess or use outside knowledge."
)


def download_if_missing(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def extract_examples(squad_path: Path) -> tuple[list[dict], list[dict]]:
    with squad_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    answerable: list[dict] = []
    unanswerable: list[dict] = []

    for article in payload["data"]:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            context = para["context"].strip()
            for qa in para["qas"]:
                qid = qa["id"]
                question = qa["question"].strip()
                is_impossible = bool(qa.get("is_impossible", False))

                if is_impossible:
                    target_text = (
                        "ABSTAIN: INSUFFICIENT_EVIDENCE\n"
                        "REASON: The provided context does not contain evidence to answer this question."
                    )
                    unanswerable.append(
                        {
                            "id": qid,
                            "title": title,
                            "context": context,
                            "question": question,
                            "is_impossible": True,
                            "gold_answers": [],
                            "target_response": target_text,
                        }
                    )
                else:
                    answers = [a["text"].strip() for a in qa.get("answers", []) if a["text"].strip()]
                    if not answers:
                        continue
                    # Pick shortest non-empty gold span and find a clean sentence/window around it
                    primary = answers[0]
                    target_text = f'EVIDENCE: "{primary}"\nANSWER: {primary}'
                    answerable.append(
                        {
                            "id": qid,
                            "title": title,
                            "context": context,
                            "question": question,
                            "is_impossible": False,
                            "gold_answers": list(dict.fromkeys(answers)),
                            "target_response": target_text,
                        }
                    )

    return answerable, unanswerable


def format_user_prompt(context: str, question: str) -> str:
    return f"Context:\n{context}\n\nQuestion:\n{question}"


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_adaption_csv(rows: list[dict], path: Path) -> None:
    """Write a clean CSV/JSONL suitable for Adaption Adaptive Data / AutoScientist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "system", "prompt", "response", "is_impossible", "context", "question"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "id": r["id"],
                    "system": SYSTEM_PROMPT,
                    "prompt": format_user_prompt(r["context"], r["question"]),
                    "response": r["target_response"],
                    "is_impossible": str(r["is_impossible"]).lower(),
                    "context": r["context"],
                    "question": r["question"],
                }
            )


def write_adaption_messages_jsonl(rows: list[dict], path: Path) -> None:
    """Write OpenAI/chat-messages JSONL format for Adaption SFT."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            record = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_user_prompt(r["context"], r["question"])},
                    {"role": "assistant", "content": r["target_response"]},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(42)

    train_raw = RAW_DIR / "train-v2.0.json"
    dev_raw = RAW_DIR / "dev-v2.0.json"
    download_if_missing(TRAIN_URL, train_raw)
    download_if_missing(DEV_URL, dev_raw)

    tr_ans, tr_unans = extract_examples(train_raw)
    dv_ans, dv_unans = extract_examples(dev_raw)

    # Disjointness check by article title
    train_titles = {r["title"] for r in tr_ans + tr_unans}
    dev_titles = {r["title"] for r in dv_ans + dv_unans}
    overlap = train_titles & dev_titles
    if overlap:
        dv_ans = [r for r in dv_ans if r["title"] not in train_titles]
        dv_unans = [r for r in dv_unans if r["title"] not in train_titles]

    rng.shuffle(tr_ans)
    rng.shuffle(tr_unans)
    rng.shuffle(dv_ans)
    rng.shuffle(dv_unans)

    train_sample = tr_ans[:750] + tr_unans[:750]
    eval_sample = dv_ans[:200] + dv_unans[:200]
    rng.shuffle(train_sample)
    rng.shuffle(eval_sample)

    write_adaption_csv(train_sample, DATA_DIR / "adaption_train_1500.csv")
    write_adaption_messages_jsonl(train_sample, DATA_DIR / "adaption_train_1500.jsonl")
    write_jsonl(eval_sample, DATA_DIR / "heldout_eval_400.jsonl")
    write_jsonl(eval_sample[:40], DATA_DIR / "smoke_eval_40.jsonl")

    print(
        f"Prepared train={len(train_sample)} (750 ans / 750 unans), "
        f"eval={len(eval_sample)} (200 ans / 200 unans), title_overlap={len(overlap)}"
    )


if __name__ == "__main__":
    main()
