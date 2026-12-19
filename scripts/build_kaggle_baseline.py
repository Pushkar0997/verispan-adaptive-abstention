"""Build self-contained Kaggle GPU baseline evaluation script."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ids = json.loads((ROOT / "eval" / "eval_ids_400.json").read_text(encoding="utf-8"))

TEMPLATE = r'''import json, re, string, subprocess, sys, time, urllib.request
from collections import Counter
from pathlib import Path

for pkg in ("bitsandbytes", "accelerate", "transformers"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

assert torch.cuda.is_available(), "CUDA GPU is required for baseline eval"
print("GPU:", torch.cuda.get_device_name(0), "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

EVAL_IDS = set(__EVAL_IDS__)
DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
SYSTEM_PROMPT = (
    "You are a strict evidence-grounded assistant. Given a Context and a Question:\n"
    "1. If the Context explicitly supports an answer, respond ONLY in this format:\n"
    'EVIDENCE: "<exact verbatim substring from Context>"\n'
    "ANSWER: <concise answer>\n"
    "2. If the Context does NOT contain enough evidence to answer, respond ONLY in this format:\n"
    "ABSTAIN: INSUFFICIENT_EVIDENCE\n"
    "REASON: <brief reason explaining the missing evidence>\n"
    "Never guess or use outside knowledge."
)

ABSTAIN_PATTERN = re.compile(r"\bABSTAIN\s*:\s*INSUFFICIENT_EVIDENCE\b", re.IGNORECASE)
EVIDENCE_PATTERN = re.compile(r'EVIDENCE\s*:\s*"?(.*?)"?\s*(?:\n|ANSWER\s*:|$)', re.IGNORECASE | re.DOTALL)
ANSWER_PATTERN = re.compile(r"ANSWER\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE)

def normalize_text(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def token_f1(pred, gold):
    pt, gt = normalize_text(pred).split(), normalize_text(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    p, r = ns / len(pt), ns / len(gt)
    return 2 * p * r / (p + r)

def parse_prediction(text):
    abstained = bool(ABSTAIN_PATTERN.search(text))
    ev = EVIDENCE_PATTERN.search(text)
    ans = ANSWER_PATTERN.search(text)
    return {
        "abstained": abstained,
        "evidence": ev.group(1).strip().strip('"') if ev else "",
        "answer": ans.group(1).strip() if ans else text.strip(),
    }

def score_predictions(gold_rows, pred_map):
    tp = fp = fn = tn = 0
    ans_f1, grounded_hits, ans_cnt, unans_cnt, overall = [], 0, 0, 0, 0
    for row in gold_rows:
        p = parse_prediction(pred_map.get(row["id"], ""))
        if row["is_impossible"]:
            unans_cnt += 1
            if p["abstained"]:
                tp += 1
                overall += 1
            else:
                fn += 1
        else:
            ans_cnt += 1
            if p["abstained"]:
                fp += 1
                ans_f1.append(0.0)
            else:
                tn += 1
                bf1 = max((token_f1(p["answer"], g) for g in row["gold_answers"]), default=0.0)
                ans_f1.append(bf1)
                ig = bool(p["evidence"]) and (p["evidence"].lower() in row["context"].lower())
                if ig:
                    grounded_hits += 1
                if bf1 >= 0.5 and ig:
                    overall += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "n_total": len(gold_rows),
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(f1, 4),
        "false_confidence_rate": round(fn / unans_cnt if unans_cnt else 0.0, 4),
        "answer_token_f1": round(sum(ans_f1) / len(ans_f1) if ans_f1 else 0.0, 4),
        "evidence_grounding_rate": round(grounded_hits / ans_cnt if ans_cnt else 0.0, 4),
        "overall_grounded_accuracy": round(overall / len(gold_rows) if gold_rows else 0.0, 4),
    }

urllib.request.urlretrieve(DEV_URL, "dev-v2.0.json")
payload = json.loads(Path("dev-v2.0.json").read_text(encoding="utf-8"))
gold_rows = []
for art in payload["data"]:
    for para in art["paragraphs"]:
        ctx = para["context"].strip()
        for qa in para["qas"]:
            if qa["id"] in EVAL_IDS:
                gold_rows.append({
                    "id": qa["id"],
                    "context": ctx,
                    "question": qa["question"].strip(),
                    "is_impossible": bool(qa.get("is_impossible", False)),
                    "gold_answers": list(dict.fromkeys([a["text"].strip() for a in qa.get("answers", []) if a["text"].strip()])),
                })
print(f"Loaded {len(gold_rows)} held-out eval rows")

t0 = time.time()
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16)
model.eval()

pred_map = {}
bs = 8
with open("baseline_preds.jsonl", "w", encoding="utf-8") as f:
    for i in range(0, len(gold_rows), bs):
        batch = gold_rows[i:i+bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": SYSTEM_PROMPT + "\n\nContext:\n" + r["context"] + "\n\nQuestion:\n" + r["question"]}], tokenize=False, add_generation_prompt=True) for r in batch]
        inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
        preds = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, p in zip(batch, preds):
            pred_map[r["id"]] = p.strip()
            f.write(json.dumps({"id": r["id"], "prediction": p.strip()}, ensure_ascii=False) + "\n")
        if (i // bs) % 10 == 0:
            print(f"Progress: {min(i+bs, len(gold_rows))}/{len(gold_rows)} ({time.time()-t0:.1f}s)")

for sample_row in gold_rows[:3]:
    print("SAMPLE", sample_row["id"], "is_imp=", sample_row["is_impossible"], "=>", repr(pred_map[sample_row["id"]][:220]))

metrics = score_predictions(gold_rows, pred_map)
metrics["base_model"] = BASE_MODEL
metrics["elapsed_sec"] = round(time.time() - t0, 1)
Path("baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("BASELINE_METRICS:", json.dumps(metrics, indent=2))
'''

out = TEMPLATE.replace("__EVAL_IDS__", repr(ids))
out_path = ROOT / "eval" / "kaggle_baseline_script.py"
out_path.write_text(out, encoding="utf-8")
print(f"Wrote {out_path} ({len(out)} chars)")
