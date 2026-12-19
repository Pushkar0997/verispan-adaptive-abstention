# VeriSpan — Evidence-Grounded Abstention & Claim-Verification Model

Built for the **HackCulture — Adaptive Intelligence Challenge (by Adaption)**.

## Problem
Instruction-tuned LLMs frequently answer unanswerable or unsupported questions with fabricated confidence instead of abstaining, and often paraphrase or alter quoted evidence. On our zero-leakage SQuAD v2 held-out evaluation (`n = 400`, 200 answerable / 200 unanswerable, zero article/context overlap), unadapted `mistralai/Mistral-7B-Instruct-v0.2` (4-bit NF4, strict system prompt) produced:
- **31.5% False-Confidence Rate** (63/200 unanswerable questions answered instead of abstaining)
- **44.0% Evidence Grounding Rate** (only 88/200 answerable questions cited a verbatim substring of the context)
- **47.8% Overall Grounded Accuracy**

## Adaption Pipeline
1. **Adaptive Data (`reading_comprehension_abstain`, 1,500 rows):**
   - Balanced zero-leakage split from SQuAD v2 `train-v2.0.json` (750 answerable upgraded to exact verbatim supporting sentences + 750 unanswerable).
   - **Data Diagnosis:** Adaption graded the raw dataset **C (6/10, 7.5th percentile)** before adaptation (avg prompt `113.1` words, avg completion `18.8` words).
   - **Recipes + Blueprint:** `Prompt Deduplication` + `House Special` + `Hallucination mitigation` + custom **Blueprint** enforcing:
     - `EVIDENCE: "<exact verbatim substring from Context>"` / `ANSWER: <concise answer>` when supported
     - `ABSTAIN: INSUFFICIENT_EVIDENCE` / `REASON: <specific missing evidence>` when unsupported
   - Cost: `15` free credits (of `2,500`).
2. **AutoScientist (LoRA co-optimization on `mistralai/Mistral-7B-Instruct-v0.2`):** *[In progress — awaiting Adaptive Data completion]*
3. **Visualize:** Row-linked dataset and error insights generated in Adaption Visualize. *[Pending]*

## Benchmark Results (Zero-Leakage Evaluation)

### Primary: SQuAD v2 Held-Out (`n = 400`: 200 answerable / 200 unanswerable)
Evaluated with `scripts/score_eval.py` (anchored primary-block parser; zero article, ID, or context overlap with training data) on a Kaggle Tesla T4 (`15.64 GB VRAM`, 4-bit NF4, `do_sample=False`, `max_new_tokens=160`).

| Metric | EXP-001 Base (`Mistral-7B-Instruct-v0.2`) | EXP-002 Adapted (Adaption AutoScientist) |
| :--- | :--- | :--- |
| Abstention F1 (higher is better) | `0.7718` | `PENDING` |
| Abstention Precision | `0.8839` | `PENDING` |
| Abstention Recall | `0.6850` | `PENDING` |
| False-Confidence Rate (lower is better) | `0.3150` | `PENDING` |
| Answer Token F1 (higher is better) | `0.5298` | `PENDING` |
| Evidence Grounding Rate (higher is better) | `0.4400` | `PENDING` |
| Overall Grounded Accuracy (higher is better) | `0.4775` | `PENDING` |
| Run-on Continuation Rate (lower is better) | `0.0175` | `PENDING` |

### Out-of-Distribution Stress Test: SciFact (`n = 200`: 100 `SUPPORT` / 100 `NOT_ENOUGH_INFO`)
Biomedical abstract claim verification (`allenai/scifact`) — domain completely unseen in training. *[Baseline run pending on Kaggle GPU]*

## Reproduce Locally (`<10s`, CPU only)
```bash
python scripts/test_score_eval.py
python scripts/score_eval.py --gold data/heldout_eval_400.jsonl --preds results/exp001_baseline/baseline_preds.jsonl
python scripts/analyze_errors.py --gold data/heldout_eval_400.jsonl --preds results/exp001_baseline/baseline_preds.jsonl
```

## License & Attribution
- Base model: `mistralai/Mistral-7B-Instruct-v0.2` (Apache-2.0)
- Evaluation data sources: SQuAD v2.0 (Rajpurkar et al., 2018), SciFact (Wadden et al., 2020)
- Author: Pushkar Kumar
