---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3-4B-Base
tags:
- lora
- peft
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

# VeriSpan-Qwen3-4B (Evidence-Grounded Abstention LoRA)

LoRA adapter for `Qwen/Qwen3-4B-Base` trained via **Adaption Labs** (**Adaptive Data + Blueprint + Hallucination Mitigation + Visualize + AutoScientist**) for strict evidence-grounded reading comprehension and calibrated abstention.

## Output Contract
Given a `Context` and `Question`, the model responds in one of two machine-verifiable formats:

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

## Training Data & Adaption Pipeline
- **Source Split:** 1,500 balanced examples (`750` answerable / `750` unanswerable) sampled deterministically (`seed=42`) from SQuAD v2 `train-v2.0.json`, strictly disjoint by article title, question ID, and context paragraph from the held-out evaluation split (`title_overlap=0`, `id_overlap=0`, `ctx_overlap=0`).
- **Evidence Construction:** Answerable training rows cite the exact verbatim supporting sentence containing the gold answer span.
- **Adaption Adaptive Data (`349d2137-f1d7-4a4c-a207-1dc1fae67ec9`, `15` free credits):**
  - Recipes: `Prompt Deduplication`, `House Special`, `Hallucination mitigation`, and a custom `Blueprint` policy enforcing verbatim `EVIDENCE:`/`ANSWER:` or `ABSTAIN: INSUFFICIENT_EVIDENCE`/`REASON:`.
  - Observed Quality Gain: **Grade C → B (`+36.7%`)**, domain percentile **`7.5 → 25.6`**.
- **Adaption Visualize Audit (`066734ba-5f8c-44dd-a843-0ea765d2716d`):**
  - Row-linked inspection (`2,997` rows) revealed that synthetic enhancement shifted answerability from `750/750 (50.0%/50.0%)` to **`833` answerable (`55.5%`), `664` unanswerable (`44.3%`), and `3` mixed-marker rows**, and expanded median unanswerable rationale length from `14 → 44` words (vs. `31 → 36` words for answerable rows).
- **Adaption AutoScientist (`567a40df-db12-4305-a92c-8596cd19c8cc`, `0` credits via `AdaptYourWorld` voucher on `1x NVIDIA H100 80GB`):**
  - **Base model:** `Qwen/Qwen3-4B-Base`
  - **LoRA config (`adapter_config.json`):** `r=64`, `lora_alpha=128`, `lora_dropout=0.0`, `bias=none`, targeting all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
  - **Schedule (`trainer_state.json`):** `4` epochs (`104` global steps), cosine LR (`lr=5e-5`), `train_on_inputs=false`, `data_format=chat`, `0` synthetic augmentation rows.
  - **Observed Optimization (`trainer_state.json`):** Train loss `1.5537 → 0.4280`; Eval loss `0.6157 (step 24) → 0.5903 (step 44) → 0.5881 (step 64, best) → 0.5938 (step 84) → 0.5991 (step 104)`, `0` NaN batches.

## Verified Evaluation Results

### 1. Adaption AutoScientist H100 Benchmark (Adapted vs. Unadapted Base)
- **Overall Gain:** **`+89.8%`**
- **Head-to-Head Win Rate:** **Adapted `90` vs. Base `10`**
- **Best Validation Loss (`trainer_state.json`):** **`0.5881`** at step `64` (down from initial train loss `1.5537`; `0` NaN batches)

### 2. Zero-Leakage Baseline Suite (Kaggle Tesla T4, 4-bit NF4, Greedy `do_sample=False`)
Reproducible harness: [`eval/kaggle_verispan_eval.py`](https://github.com/Pushkar0997/verispan-adaptive-abstention/blob/main/eval/kaggle_verispan_eval.py) and `scripts/score_eval.py` (`4/4` unit tests passing).

**SQuAD v2 Held-Out (`n = 400`: 200 answerable / 200 unanswerable):**

| Metric | `Qwen3-4B-Base` (Matched Base) | `Mistral-7B-Instruct-v0.2` (7B Instruct Ref) |
| :--- | :--- | :--- |
| Abstention F1 (higher is better) | `0.0000` | `0.7718` |
| Abstention Precision | `0.0000` | `0.8839` |
| Abstention Recall | `0.0000` | `0.6850` |
| False-Confidence Rate (lower is better) | `1.0000` | `0.3150` |
| Answer Token F1 (higher is better) | `0.0157` | `0.5298` |
| Evidence Grounding Rate (higher is better) | `0.0300` | `0.4400` |
| Overall Grounded Accuracy (higher is better) | `0.0075` | `0.4775` |
| Run-on Continuation Rate (lower is better) | `0.9800` | `0.0175` |

**SciFact Out-of-Distribution Claim Verification (`n = 200`: 100 `SUPPORT` / 100 `NOT_ENOUGH_INFO`, unseen biomedical domain):**

| Metric | `Qwen3-4B-Base` (Matched Base) | `Mistral-7B-Instruct-v0.2` (7B Instruct Ref) |
| :--- | :--- | :--- |
| Abstention F1 (higher is better) | `0.0000` | `0.8696` |
| False-Confidence Rate (lower is better) | `1.0000` | `0.1000` |
| Support Evidence Grounding Rate | `0.3200` | `0.3200` |
| Gold Sentence Hit Rate | `0.1800` | `0.2100` |
| Run-on Continuation Rate (lower is better) | `0.5550` | `0.0050` |

*Honest note on external T4 eval queue:* The external Kaggle T4 batch run for `VeriSpan-Qwen3-4B` (`pushkarkumar0997/verispan-exp-002-adapted-qwen3-4b-eval`, kernel `153382559`) remained queued in Kaggle's peak-hour T4 batch pool at submission freeze; full reproducible evaluation code is included in the repository so anyone can re-run SQuAD v2 + SciFact OOD on a single T4 GPU in ~5 minutes.

## Usage (Inference Contract)
Because AutoScientist trained with `chat_template.jinja` and `tokenizer_config.json` sets `eos_token = "<|endoftext|>"`, always pass **`enable_thinking=False`** and include **`<|im_end|>`** in `eos_token_id`:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3-4B-Base"
adapter_id = "PushkarKumar/verispan-qwen3-4b-abstention"

tok = AutoTokenizer.from_pretrained(adapter_id)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter_id).eval()

prompt = tok.apply_chat_template(
    [{"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
eos_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=160, do_sample=False, eos_token_id=eos_ids)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations
- Trained and evaluated on English short-context paragraphs (SQuAD v2 and SciFact biomedical abstracts); long multi-document RAG contexts, tables, and non-English inputs have not been benchmarked.
- Verbatim substring matching verifies lexical citation grounding and does not replace domain-expert factual review in high-stakes medical, legal, or financial workflows.
- Adaption Visualize identified modest answerability label drift (`+83` newly answerable rows out of `1,500`) during synthetic enhancement; future iterations should filter post-enhancement label flips before SFT.
- External Kaggle T4 held-out scoring for `EXP-002` was queued at peak hour during submission freeze; current adapted gains are evidenced by Adaption AutoScientist's H100 evaluation (`+89.8%` Gain, `90` vs `10` win rate, `0.5881` best eval loss).

## Links & Author
- **GitHub (reproducible harness & data splits):** https://github.com/Pushkar0997/verispan-adaptive-abstention
- **Kaggle Model:** https://www.kaggle.com/models/pushkarkumar0997/verispan-qwen3-4b-abstention
- **Hugging Face:** https://huggingface.co/PushkarKumar/verispan-qwen3-4b-abstention
- **Author:** Pushkar Kumar (HackCulture — Adaptive Intelligence Challenge by Adaption, December 2026)
