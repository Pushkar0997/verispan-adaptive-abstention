---
language:
- en
license: apache-2.0
base_model: mistralai/Mistral-7B-Instruct-v0.2
tags:
- lora
- abstention
- grounded-qa
- hallucination-mitigation
- adaption-labs
- claim-verification
datasets:
- rajpurkar/squad_v2
metrics:
- f1
---

# VeriSpan-Mistral-7B (Evidence-Grounded Abstention LoRA)

LoRA adapter for `mistralai/Mistral-7B-Instruct-v0.2` adapted using **Adaption Labs** (Adaptive Data + Blueprint + Hallucination Mitigation + AutoScientist) for strict evidence-grounded QA and calibrated abstention.

## Output Contract
Given a `Context` and `Question`, the model responds strictly in one of two machine-verifiable formats:

- **Supported:**
  ```text
  EVIDENCE: "<exact verbatim substring from Context>"
  ANSWER: <concise answer>
  ```
- **Unsupported:**
  ```text
  ABSTAIN: INSUFFICIENT_EVIDENCE
  REASON: <brief explanation of the missing evidence>
  ```

## Training Data & Adaption Recipe
- **Source Split:** 1,500 balanced examples (`750` answerable / `750` unanswerable) sampled deterministically (`seed=42`) from SQuAD v2 `train-v2.0.json`, strictly disjoint by article title and context from held-out evaluation (`title_overlap=0`, `id_overlap=0`, `ctx_overlap=0`).
- **Evidence Construction:** Answerable examples cite the exact verbatim supporting sentence containing the gold answer span.
- **Adaption Data Diagnosis (pre-adaptation):** Grade C (`6/10`, 7.5th percentile).
- **Adaption Recipes:** `Prompt Deduplication`, `House Special`, `Hallucination mitigation`, and custom `Blueprint` policy enforcing verbatim citation or abstention.
- **AutoScientist Run:** `[PENDING — update with run ID, hyperparameters, and final training metrics upon completion]`

## Evaluation Results
- **Hardware & Inference:** Kaggle Tesla T4 (`15.64 GB VRAM`), 4-bit NF4 (`bitsandbytes`), `do_sample=False`, `max_new_tokens=160`.
- **SQuAD v2 Held-Out (`n = 400`):**

| Metric | Base (`Mistral-7B-Instruct-v0.2`) | VeriSpan Adapted |
| :--- | :--- | :--- |
| Abstention F1 | `0.7718` | `PENDING` |
| False-Confidence Rate | `0.3150` | `PENDING` |
| Answer Token F1 | `0.5298` | `PENDING` |
| Evidence Grounding Rate | `0.4400` | `PENDING` |
| Overall Grounded Accuracy | `0.4775` | `PENDING` |

- **SciFact OOD (`n = 200`):** `PENDING`

## Limitations
- Evaluated on English short-context paragraphs (SQuAD v2 and SciFact abstracts); performance on long multi-document RAG contexts, tables, or non-English inputs has not been benchmarked.
- Verbatim span matching is a lexical grounding check and does not substitute for domain-expert factual verification in high-stakes settings (medical, legal, financial).

## Author
Pushkar Kumar (HackCulture — Adaptive Intelligence Challenge by Adaption, December 2026).
