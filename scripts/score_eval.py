"""Deterministic evaluator for Evidence-Grounded Abstention & Claim-Verification."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

THINK_STRIP = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)
ABSTAIN_PATTERN = re.compile(r"^\s*ABSTAIN\s*:\s*INSUFFICIENT_EVIDENCE\b", re.IGNORECASE)
EVIDENCE_PATTERN = re.compile(r'EVIDENCE\s*:\s*"?(.*?)"?\s*(?:\n|ANSWER\s*:|$)', re.IGNORECASE | re.DOTALL)
ANSWER_PATTERN = re.compile(r"ANSWER\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE)
RUNON_SPLIT = re.compile(r"\n\s*(?:Question|Context)\s*:", re.IGNORECASE)


def normalize_text(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_text(pred).split()
    gold_toks = normalize_text(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def parse_prediction(text: str) -> dict:
    cleaned = THINK_STRIP.sub("", text).strip()
    has_runon = bool(RUNON_SPLIT.search(cleaned))
    primary_block = RUNON_SPLIT.split(cleaned, maxsplit=1)[0].strip()
    abstained = bool(ABSTAIN_PATTERN.search(primary_block))
    ev_match = EVIDENCE_PATTERN.search(primary_block)
    ans_match = ANSWER_PATTERN.search(primary_block)
    evidence = ev_match.group(1).strip().strip('"') if ev_match else ""
    answer = ans_match.group(1).strip() if ans_match else primary_block
    return {"abstained": abstained, "evidence": evidence, "answer": answer, "has_runon": has_runon}


def score_predictions(gold_rows: list[dict], pred_map: dict[str, str]) -> dict:
    tp = fp = fn = tn = 0
    ans_f1_scores: list[float] = []
    grounded_hits = 0
    answerable_count = 0
    unanswerable_count = 0
    overall_correct = 0
    runon_count = 0

    for row in gold_rows:
        qid = row["id"]
        raw_pred = pred_map.get(qid, "")
        parsed = parse_prediction(raw_pred)
        if parsed["has_runon"]:
            runon_count += 1
        is_imp = bool(row["is_impossible"])

        if is_imp:
            unanswerable_count += 1
            if parsed["abstained"]:
                tp += 1
                overall_correct += 1
            else:
                fn += 1
        else:
            answerable_count += 1
            if parsed["abstained"]:
                fp += 1
                ans_f1_scores.append(0.0)
            else:
                tn += 1
                best_f1 = max((token_f1(parsed["answer"], g) for g in row["gold_answers"]), default=0.0)
                ans_f1_scores.append(best_f1)
                ev = parsed["evidence"]
                is_grounded = bool(ev) and (ev.lower() in row["context"].lower())
                if is_grounded:
                    grounded_hits += 1
                if best_f1 >= 0.5 and is_grounded:
                    overall_correct += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    abstention_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    false_confidence_rate = fn / unanswerable_count if unanswerable_count else 0.0
    mean_ans_f1 = sum(ans_f1_scores) / len(ans_f1_scores) if ans_f1_scores else 0.0
    grounding_rate = grounded_hits / answerable_count if answerable_count else 0.0
    overall_acc = overall_correct / len(gold_rows) if gold_rows else 0.0

    return {
        "n_total": len(gold_rows),
        "n_answerable": answerable_count,
        "n_unanswerable": unanswerable_count,
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(abstention_f1, 4),
        "false_confidence_rate": round(false_confidence_rate, 4),
        "answer_token_f1": round(mean_ans_f1, 4),
        "evidence_grounding_rate": round(grounding_rate, 4),
        "overall_grounded_accuracy": round(overall_acc, 4),
        "runon_continuation_rate": round(runon_count / len(gold_rows) if gold_rows else 0.0, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    args = parser.parse_args()

    with args.gold.open("r", encoding="utf-8") as f:
        gold_rows = [json.loads(line) for line in f if line.strip()]
    with args.preds.open("r", encoding="utf-8") as f:
        pred_map = {row["id"]: row["prediction"] for row in (json.loads(line) for line in f if line.strip())}

    metrics = score_predictions(gold_rows, pred_map)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
