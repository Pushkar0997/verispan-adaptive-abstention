"""Generate a clean Markdown comparison table from scored VeriSpan prediction JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_eval import score_predictions

METRICS = [
    ("abstention_f1", "Abstention F1 (higher is better)", True),
    ("abstention_precision", "Abstention Precision", True),
    ("abstention_recall", "Abstention Recall", True),
    ("false_confidence_rate", "False-Confidence Rate (lower is better)", False),
    ("answer_token_f1", "Answer Token F1 (higher is better)", True),
    ("evidence_grounding_rate", "Evidence Grounding Rate (higher is better)", True),
    ("overall_grounded_accuracy", "Overall Grounded Accuracy (higher is better)", True),
    ("runon_continuation_rate", "Run-on Continuation Rate (lower is better)", False),
]


def load_scores(gold_path: Path, preds_path: Path) -> dict:
    gold_rows = [json.loads(l) for l in gold_path.open("r", encoding="utf-8") if l.strip()]
    pred_map = {
        row["id"]: row["prediction"]
        for row in (json.loads(l) for l in preds_path.open("r", encoding="utf-8") if l.strip())
    }
    return score_predictions(gold_rows, pred_map)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="Format: LABEL=PATH_TO_PREDS_JSONL")
    args = parser.parse_args()

    runs: list[tuple[str, dict]] = []
    for item in args.run:
        label, path_str = item.split("=", 1)
        runs.append((label, load_scores(args.gold, Path(path_str))))

    header = "| Metric | " + " | ".join(label for label, _ in runs)
    sep = "| :--- | " + " | ".join(":---" for _ in runs)
    if len(runs) >= 2:
        header += f" | Delta ({runs[-1][0]} vs {runs[0][0]}) |"
        sep += " | :--- |"
    else:
        header += " |"
        sep += " |"

    print(header)
    print(sep)
    for key, name, _ in METRICS:
        vals = [f"`{m[key]:.4f}`" for _, m in runs]
        row = f"| {name} | " + " | ".join(vals)
        if len(runs) >= 2:
            d = runs[-1][1][key] - runs[0][1][key]
            row += f" | `{d:+.4f}` |"
        else:
            row += " |"
        print(row)


if __name__ == "__main__":
    main()
