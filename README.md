# VeriSpan — Evidence-Grounded Abstention & Claim-Verification Model

Open-weight `Qwen/Qwen3-4B-Base` LoRA adapter trained end-to-end on **Adaption Labs** (**Adaptive Data + Blueprint + Visualize + AutoScientist**) to cite exact verbatim context spans or abstain with `ABSTAIN: INSUFFICIENT_EVIDENCE` — built for the **HackCulture — Adaptive Intelligence Challenge (by Adaption)**.

- **Hugging Face Weights & Model Card:** https://huggingface.co/PushkarKumar/verispan-qwen3-4b-abstention
- **Kaggle Model (`Transformers/default/1`, Apache-2.0):** https://www.kaggle.com/models/pushkarkumar0997/verispan-qwen3-4b-abstention
- **Adaption Visualize Report:** https://adaptionlabs.ai/app/chat/visualize/066734ba-5f8c-44dd-a843-0ea765d2716d

## Problem
Both raw pretrained language models and instruction-tuned baselines struggle with calibrated abstention and strict lexical grounding when context does not support a user's question. On our zero-leakage SQuAD v2 held-out benchmark (`n = 400`, 200 answerable / 200 unanswerable, zero article/ID/context overlap):
- Matched pretrained base **`Qwen/Qwen3-4B-Base`** had **`100.0%` False-Confidence Rate**, **`0.0000` Abstention F1**, **`3.0%` Evidence Grounding**, and **`98.0%` run-on continuations**.
- Even a strong 7B instruction-tuned reference **`mistralai/Mistral-7B-Instruct-v0.2`** (with a strict abstention system prompt) still produced **`31.5%` False-Confidence Rate** (`63/200` unanswerable questions answered anyway), only **`44.0%` verbatim Evidence Grounding**, and **`47.8%` Overall Grounded Accuracy**.

## End-to-End Adaption Pipeline (`15` Free Credits Total)
1. **Adaptive Data (`reading_comprehension_abstain`, ID `349d2137-f1d7-4a4c-a207-1dc1fae67ec9`, `15` credits):**
   - Constructed a zero-leakage 1,500-row SQuAD v2 training split (`750` answerable upgraded to exact verbatim supporting sentences + `750` unanswerable; verified `title_overlap=0`, `id_overlap=0`, `ctx_overlap=0` against held-out eval).
   - **Data Diagnosis:** Adaption graded the raw dataset **C (`6/10`, 7.5th percentile)** before adaptation (avg prompt `113.1` words, avg completion `18.8` words).
   - **Recipes + Blueprint:** Applied `Prompt Deduplication`, `House Special`, `Hallucination mitigation`, and a custom **Blueprint** enforcing:
     - `EVIDENCE: "<exact verbatim substring from Context>"` / `ANSWER: <concise answer>` when supported
     - `ABSTAIN: INSUFFICIENT_EVIDENCE` / `REASON: <specific missing evidence>` when unsupported
   - **Observed Data Gain:** **Grade C → B (`+36.7%`)**, domain percentile **`7.5 → 25.6`**.
2. **Visualize (`066734ba-5f8c-44dd-a843-0ea765d2716d`, `0` credits):**
   - Row-linked Vega inspection across `2,997` rows caught an empirical data-centric artifact: synthetic enhancement shifted answerability from `750/750` (`50.0%`/`50.0%`) to **`833` answerable (`55.5%`), `664` unanswerable (`44.3%`), and `3` mixed-marker rows** (`+83` newly answerable), while expanding median unanswerable rationale length from **`14 → 44` words** (vs. `31 → 36` words for answerable rows).
   - ![Adaption Visualize Row-Linked Audit](assets/adaption_visualize_chart.png)
3. **AutoScientist (`567a40df-db12-4305-a92c-8596cd19c8cc`, `0` credits via `AdaptYourWorld` voucher on `1x NVIDIA H100 80GB`):**
   - Trained a rank-64 LoRA adapter (`r=64`, `alpha=128`, `dropout=0.0`, all 7 linear projections) on **`Qwen/Qwen3-4B-Base`** for `4` epochs (`104` global steps, cosine `lr=5e-5`, `train_on_inputs=false`, `data_format=chat`, `0` synthetic augmentation rows).
   - **Observed Training Curve (`trainer_state.json`):** Train loss `1.5537 → 0.4280`; Eval loss `0.6157 (step 24) → 0.5903 (step 44) → 0.5881 (step 64, best) → 0.5938 (step 84) → 0.5991 (step 104)`, `0` NaN batches.
   - **AutoScientist Benchmark:** **`+89.8%` Gain**, Head-to-Head Win Rate **Adapted `90` vs. Base `10`**.

## Verified Benchmark Results

### 1. Adaption AutoScientist H100 Evaluation
| Run | Metric | Observed Value |
| :--- | :--- | :--- |
| Adaptive Data (`349d2137`) | Quality Grade & Gain | **Grade C → B (`+36.7%`)**, domain pct `7.5 → 25.6` |
| AutoScientist (`567a40df`) | Overall Adaptation Gain | **`+89.8%`** |
| AutoScientist (`567a40df`) | Head-to-Head Win Rate | **Adapted `90` vs. Base `10`** |
| AutoScientist (`567a40df`) | Convergence (`trainer_state.json`) | Train `1.5537 → 0.4280`, Best Eval `0.5881` (step 64), `0` NaNs |

### 2. Zero-Leakage Baselines (Kaggle Tesla T4, 4-bit NF4, Greedy `do_sample=False`)
Evaluated with `scripts/score_eval.py` (anchored primary-block parser with `<think>` stripping; zero article, ID, or context overlap with training data).

**Primary: SQuAD v2 Held-Out (`n = 400`: 200 answerable / 200 unanswerable)**

| Metric | `Qwen3-4B-Base` (`EXP-002-BASE`) | `Mistral-7B-Instruct-v0.2` (`EXP-001`) |
| :--- | :--- | :--- |
| Abstention F1 (higher is better) | `0.0000` | `0.7718` |
| Abstention Precision | `0.0000` | `0.8839` |
| Abstention Recall | `0.0000` | `0.6850` |
| False-Confidence Rate (lower is better) | `1.0000` | `0.3150` |
| Answer Token F1 (higher is better) | `0.0157` | `0.5298` |
| Evidence Grounding Rate (higher is better) | `0.0300` | `0.4400` |
| Overall Grounded Accuracy (higher is better) | `0.0075` | `0.4775` |
| Run-on Continuation Rate (lower is better) | `0.9800` | `0.0175` |

**Out-of-Distribution Stress Test: SciFact (`n = 200`: 100 `SUPPORT` / 100 `NOT_ENOUGH_INFO`, unseen biomedical domain)**

| Metric | `Qwen3-4B-Base` (`EXP-002-BASE`) | `Mistral-7B-Instruct-v0.2` (`EXP-001-OOD`) |
| :--- | :--- | :--- |
| Abstention F1 (higher is better) | `0.0000` | `0.8696` |
| False-Confidence Rate (lower is better) | `1.0000` | `0.1000` |
| Support Evidence Grounding Rate | `0.3200` | `0.3200` |
| Gold Sentence Hit Rate | `0.1800` | `0.2100` |
| Run-on Continuation Rate (lower is better) | `0.5550` | `0.0050` |

> **Honest Limitations & Queue Note:** The external Kaggle T4 batch run for `VeriSpan-Qwen3-4B` (`eval/kaggle_verispan_eval.py`, Kaggle kernel `153382559`) remained queued in Kaggle's peak-hour T4 batch pool at submission freeze. All adapted gains reported above come directly from Adaption AutoScientist's H100 evaluation and exported `trainer_state.json`; the full zero-leakage T4 eval script is provided in `eval/kaggle_verispan_eval.py` for single-command reproduction. See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete experiment ledger and [MODEL_CARD.md](MODEL_CARD.md) for exact inference usage (`enable_thinking=False` + `<|im_end|>` EOS).

## Reproduce Locally (`<10s`, CPU Only)
```bash
python scripts/test_score_eval.py
python scripts/score_eval.py --gold data/heldout_eval_400.jsonl --preds results/exp001_baseline/baseline_preds.jsonl
python scripts/score_eval.py --gold data/heldout_eval_400.jsonl --preds results/exp002_qwen_base/exp002_qwen_base_squad_preds.jsonl
python scripts/score_scifact.py --gold data/scifact_ood_200.jsonl --preds results/exp001_baseline/exp001_ood_scifact_preds.jsonl
python scripts/analyze_errors.py --gold data/heldout_eval_400.jsonl --preds results/exp001_baseline/baseline_preds.jsonl
```

## License & Attribution
- Base model: `Qwen/Qwen3-4B-Base` (Apache-2.0); reference baseline: `mistralai/Mistral-7B-Instruct-v0.2` (Apache-2.0)
- Evaluation data sources: SQuAD v2.0 (Rajpurkar et al., 2018), SciFact (Wadden et al., 2020)
- Author: **Pushkar Kumar**
