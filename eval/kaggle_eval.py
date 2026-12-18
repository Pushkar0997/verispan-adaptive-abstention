"""Reproducible Kaggle GPU evaluation script for VeriSpan (base vs. Adaption-tuned LoRA).

Runs on a single Kaggle T4 (16 GB VRAM) using 4-bit quantization (bitsandbytes) +
optional PEFT LoRA adapter. Outputs JSONL predictions and deterministic metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from pathlib import Path as _Path
import sys as _sys

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "scripts"))
from prepare_data import SYSTEM_PROMPT, format_user_prompt
from score_eval import score_predictions


def load_model(base_model: str, adapter_path: str | None):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_batch(model, tokenizer, rows: list[dict], max_new_tokens: int = 128) -> list[str]:
    prompts = []
    for r in rows:
        user_msg = format_user_prompt(r["context"], r["question"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = f"<s>[INST] {SYSTEM_PROMPT}\n\n{user_msg} [/INST]"
        prompts.append(text)

    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_tokens = outputs[:, inputs["input_ids"].shape[1] :]
    return tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--out-preds", type=Path, required=True)
    parser.add_argument("--out-metrics", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    with args.eval_file.open("r", encoding="utf-8") as f:
        gold_rows = [json.loads(line) for line in f if line.strip()]

    t0 = time.time()
    model, tokenizer = load_model(args.base_model, args.adapter_path)

    pred_map: dict[str, str] = {}
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    with args.out_preds.open("w", encoding="utf-8") as out_f:
        for i in range(0, len(gold_rows), args.batch_size):
            batch = gold_rows[i : i + args.batch_size]
            preds = generate_batch(model, tokenizer, batch)
            for row, pred in zip(batch, preds):
                pred_map[row["id"]] = pred.strip()
                out_f.write(json.dumps({"id": row["id"], "prediction": pred.strip()}, ensure_ascii=False) + "\n")
            if (i // args.batch_size) % 5 == 0:
                print(f"Processed {min(i + args.batch_size, len(gold_rows))}/{len(gold_rows)} in {time.time() - t0:.1f}s")

    metrics = score_predictions(gold_rows, pred_map)
    metrics["base_model"] = args.base_model
    metrics["adapter_path"] = args.adapter_path or "none"
    metrics["elapsed_sec"] = round(time.time() - t0, 1)

    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
