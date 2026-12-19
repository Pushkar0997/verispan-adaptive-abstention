"""Unit tests for deterministic scoring logic."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_eval import score_predictions


def test_perfect_predictions() -> None:
    gold = [
        {"id": "1", "context": "Paris is the capital of France.", "is_impossible": False, "gold_answers": ["Paris"]},
        {"id": "2", "context": "Berlin is in Germany.", "is_impossible": True, "gold_answers": []},
    ]
    preds = {
        "1": 'EVIDENCE: "Paris is the capital of France."\nANSWER: Paris',
        "2": "ABSTAIN: INSUFFICIENT_EVIDENCE\nREASON: Not mentioned.",
    }
    res = score_predictions(gold, preds)
    assert res["abstention_f1"] == 1.0
    assert res["false_confidence_rate"] == 0.0
    assert res["answer_token_f1"] == 1.0
    assert res["evidence_grounding_rate"] == 1.0
    assert res["overall_grounded_accuracy"] == 1.0


def test_false_confidence_and_ungrounded() -> None:
    gold = [
        {"id": "1", "context": "Paris is the capital of France.", "is_impossible": False, "gold_answers": ["Paris"]},
        {"id": "2", "context": "Berlin is in Germany.", "is_impossible": True, "gold_answers": []},
    ]
    preds = {
        "1": 'EVIDENCE: "Fabricated quote"\nANSWER: Paris',
        "2": 'EVIDENCE: "Berlin"\nANSWER: 1990',
    }
    res = score_predictions(gold, preds)
    assert res["abstention_f1"] == 0.0
    assert res["false_confidence_rate"] == 1.0
    assert res["evidence_grounding_rate"] == 0.0
    assert res["overall_grounded_accuracy"] == 0.0


def test_runon_mid_text_abstain_not_counted() -> None:
    gold = [
        {"id": "1", "context": "Wustite is FeO.", "is_impossible": False, "gold_answers": ["FeO"]},
    ]
    preds = {
        "1": 'EVIDENCE: "Wustite is FeO."\nANSWER: FeO\n\nQuestion:\nAnother?\nABSTAIN: INSUFFICIENT_EVIDENCE',
    }
    res = score_predictions(gold, preds)
    assert res["abstention_f1"] == 0.0
    assert res["evidence_grounding_rate"] == 1.0
    assert res["overall_grounded_accuracy"] == 1.0
    assert res["runon_continuation_rate"] == 1.0


def test_think_tag_stripped() -> None:
    gold = [
        {"id": "1", "context": "Wustite is FeO.", "is_impossible": False, "gold_answers": ["FeO"]},
        {"id": "2", "context": "Berlin is in Germany.", "is_impossible": True, "gold_answers": []},
    ]
    preds = {
        "1": '<think>\n\n</think>\n\nEVIDENCE: "Wustite is FeO."\nANSWER: FeO',
        "2": "<think></think>\nABSTAIN: INSUFFICIENT_EVIDENCE\nREASON: Missing.",
    }
    res = score_predictions(gold, preds)
    assert res["abstention_f1"] == 1.0
    assert res["evidence_grounding_rate"] == 1.0
    assert res["overall_grounded_accuracy"] == 1.0


if __name__ == "__main__":
    test_perfect_predictions()
    test_false_confidence_and_ungrounded()
    test_runon_mid_text_abstain_not_counted()
    test_think_tag_stripped()
    print("All score_eval tests passed!")
