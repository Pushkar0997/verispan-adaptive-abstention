"""Upgrade answerable training responses in adaption_train_1500.{csv,jsonl}
so EVIDENCE cites the exact verbatim supporting sentence containing the gold span,
instead of merely echoing the answer text. Leaves heldout_eval_400.jsonl untouched.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_TRAIN = DATA_DIR / "raw" / "train-v2.0.json"

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def find_supporting_sentence(context: str, answer: str, answer_start: int | None) -> str:
    """Return the exact verbatim sentence in context covering the answer span."""
    if answer_start is not None and 0 <= answer_start < len(context):
        ans_end = answer_start + len(answer)
        # Walk backwards to start of sentence
        start = 0
        for m in re.finditer(r"(?<=[.!?])\s+", context[:answer_start]):
            start = m.end()
        # Walk forwards to end of sentence
        end = len(context)
        for m in re.finditer(r"[.!?](?:\s|$)", context[ans_end:]):
            end = ans_end + m.start() + 1
            break
        sent = context[start:end].strip()
        if answer in sent and sent in context and len(sent) <= 450:
            return sent

    # Fallback: split by sentence boundary and return first match containing answer
    for seg in SENT_SPLIT.split(context):
        seg = seg.strip()
        if answer in seg and seg in context and len(seg) <= 450:
            return seg
    return answer


def main() -> None:
    payload = json.loads(RAW_TRAIN.read_text(encoding="utf-8"))
    ans_lookup: dict[str, tuple[str, int | None]] = {}
    for art in payload["data"]:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                if not qa.get("is_impossible", False) and qa.get("answers"):
                    a0 = qa["answers"][0]
                    ans_lookup[qa["id"]] = (a0["text"].strip(), a0.get("answer_start"))

    csv_path = DATA_DIR / "adaption_train_1500.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())

    upgraded = 0
    for r in rows:
        if r["is_impossible"] == "false":
            primary, start = ans_lookup[r["id"]]
            sent = find_supporting_sentence(r["context"], primary, start)
            assert sent in r["context"], f"Non-verbatim span for {r['id']}"
            r["response"] = f'EVIDENCE: "{sent}"\nANSWER: {primary}'
            upgraded += 1

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    jsonl_path = DATA_DIR / "adaption_train_1500.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            record = {
                "messages": [
                    {"role": "system", "content": r["system"]},
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["response"]},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Upgraded {upgraded} answerable rows to verbatim supporting sentences.")
    for sample in [r for r in rows if r["is_impossible"] == "false"][:3]:
        print("SAMPLE:", repr(sample["response"]))


if __name__ == "__main__":
    main()
