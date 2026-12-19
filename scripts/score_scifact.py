"""Deterministic SciFact OOD evaluator for VeriSpan predictions JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_eval import parse_prediction


def score_scifact(gold_rows: list[dict], pred_map: dict[str, str]) -> dict:
    tp = fp = fn = tn = 0
    grounded_sup = 0
    gold_sent_match = 0
    sup_count = 0
    nei_count = 0
    runon_count = 0

    for row in gold_rows:
        raw = pred_map.get(row["id"], "")
        p = parse_prediction(raw)
        if p["has_runon"]:
            runon_count += 1
        if row["is_impossible"]:
            nei_count += 1
            if p["abstained"]:
                tp += 1
            else:
                fn += 1
        else:
            sup_count += 1
            if p["abstained"]:
                fp += 1
            else:
                tn += 1
                ev = p["evidence"].strip().lower()
                if ev and ev in row["context"].lower():
                    grounded_sup += 1
                gold_sents = [s.strip().lower() for s in row.get("gold_evidence_sentences", [])]
                if ev and any(ev in gs or gs in ev for gs in gold_sents):
                    gold_sent_match += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "n_total": len(gold_rows),
        "n_support": sup_count,
        "n_nei": nei_count,
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(f1, 4),
        "false_confidence_rate": round(fn / nei_count if nei_count else 0.0, 4),
        "support_evidence_grounding_rate": round(grounded_sup / sup_count if sup_count else 0.0, 4),
        "gold_sentence_hit_rate": round(gold_sent_match / sup_count if sup_count else 0.0, 4),
        "runon_continuation_rate": round(runon_count / len(gold_rows) if gold_rows else 0.0, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    args = parser.parse_args()

    gold_rows = [json.loads(l) for l in args.gold.open("r", encoding="utf-8") if l.strip()]
    pred_map = {
        row["id"]: row["prediction"]
        for row in (json.loads(l) for l in args.preds.open("r", encoding="utf-8") if l.strip())
    }
    print(json.dumps(score_scifact(gold_rows, pred_map), indent=2))


if __name__ == "__main__":
    main()
