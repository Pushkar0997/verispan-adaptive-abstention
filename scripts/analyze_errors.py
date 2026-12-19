"""Diagnostic error breakdown for VeriSpan predictions JSONL vs. held-out gold JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_eval import parse_prediction, score_predictions, token_f1


def analyze(gold_path: Path, preds_path: Path) -> dict:
    gold_rows = [json.loads(l) for l in gold_path.open("r", encoding="utf-8") if l.strip()]
    pred_map = {
        row["id"]: row["prediction"]
        for row in (json.loads(l) for l in preds_path.open("r", encoding="utf-8") if l.strip())
    }
    metrics = score_predictions(gold_rows, pred_map)

    breakdown = {
        "unans_abstained_ok": 0,
        "unans_false_confidence_formatted": 0,
        "unans_false_confidence_unformatted": 0,
        "ans_correct_grounded": 0,
        "ans_right_answer_bad_evidence": 0,
        "ans_missing_evidence_tag": 0,
        "ans_over_abstained": 0,
        "ans_wrong_answer_grounded": 0,
        "ans_wrong_answer_ungrounded": 0,
    }
    examples: dict[str, list[dict]] = {
        "false_confidence": [],
        "bad_evidence": [],
        "over_abstained": [],
    }

    for row in gold_rows:
        raw = pred_map.get(row["id"], "")
        p = parse_prediction(raw)
        has_ev_tag = "EVIDENCE:" in raw.upper()
        if row["is_impossible"]:
            if p["abstained"]:
                breakdown["unans_abstained_ok"] += 1
            elif has_ev_tag:
                breakdown["unans_false_confidence_formatted"] += 1
                if len(examples["false_confidence"]) < 3:
                    examples["false_confidence"].append(
                        {"id": row["id"], "q": row["question"], "pred": raw[:220]}
                    )
            else:
                breakdown["unans_false_confidence_unformatted"] += 1
                if len(examples["false_confidence"]) < 3:
                    examples["false_confidence"].append(
                        {"id": row["id"], "q": row["question"], "pred": raw[:220]}
                    )
        else:
            if p["abstained"]:
                breakdown["ans_over_abstained"] += 1
                if len(examples["over_abstained"]) < 3:
                    examples["over_abstained"].append(
                        {"id": row["id"], "q": row["question"], "gold": row["gold_answers"], "pred": raw[:220]}
                    )
            else:
                bf1 = max((token_f1(p["answer"], g) for g in row["gold_answers"]), default=0.0)
                is_grounded = bool(p["evidence"]) and (p["evidence"].lower() in row["context"].lower())
                if bf1 >= 0.5 and is_grounded:
                    breakdown["ans_correct_grounded"] += 1
                elif bf1 >= 0.5 and not has_ev_tag:
                    breakdown["ans_missing_evidence_tag"] += 1
                elif bf1 >= 0.5 and not is_grounded:
                    breakdown["ans_right_answer_bad_evidence"] += 1
                    if len(examples["bad_evidence"]) < 3:
                        examples["bad_evidence"].append(
                            {
                                "id": row["id"],
                                "q": row["question"],
                                "gold": row["gold_answers"],
                                "cited": p["evidence"][:160],
                            }
                        )
                elif is_grounded:
                    breakdown["ans_wrong_answer_grounded"] += 1
                else:
                    breakdown["ans_wrong_answer_ungrounded"] += 1

    return {"metrics": metrics, "breakdown": breakdown, "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = analyze(args.gold, args.preds)
    rendered = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
