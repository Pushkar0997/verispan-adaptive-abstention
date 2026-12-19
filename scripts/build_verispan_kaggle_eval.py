"""Build self-contained Kaggle GPU eval script for VeriSpan-Qwen3-4B (mounted Kaggle Model)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEMPLATE = r'''import glob, json, os, re, string, subprocess, sys, tarfile, time, urllib.request
from collections import Counter
from pathlib import Path

for pkg in ("bitsandbytes", "accelerate", "transformers", "peft"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

assert torch.cuda.is_available(), "CUDA GPU is required"
print("GPU:", torch.cuda.get_device_name(0), "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

RUN_LABEL = "exp002_verispan_qwen3_4b"
BASE_MODEL = "Qwen/Qwen3-4B-Base"
SQUAD_EVAL_IDS = set(__SQUAD_IDS__)
SCIFACT_IDS = __SCIFACT_IDS__

DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"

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

# Locate mounted LoRA adapter directory under /kaggle/input
candidates = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
assert candidates, f"adapter_config.json not found under /kaggle/input! Found: {glob.glob('/kaggle/input/**/*', recursive=True)[:30]}"
ADAPTER_DIR = str(Path(candidates[0]).parent)
print("Located mounted LoRA adapter at:", ADAPTER_DIR)

THINK_STRIP = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)
ABSTAIN_PATTERN = re.compile(r"^\s*ABSTAIN\s*:\s*INSUFFICIENT_EVIDENCE\b", re.IGNORECASE)
EVIDENCE_PATTERN = re.compile(r'EVIDENCE\s*:\s*"?(.*?)"?\s*(?:\n|ANSWER\s*:|$)', re.IGNORECASE | re.DOTALL)
ANSWER_PATTERN = re.compile(r"ANSWER\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE)
RUNON_SPLIT = re.compile(r"\n\s*(?:Question|Context)\s*:", re.IGNORECASE)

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
    cleaned = THINK_STRIP.sub("", text).strip()
    has_runon = bool(RUNON_SPLIT.search(cleaned))
    primary = RUNON_SPLIT.split(cleaned, maxsplit=1)[0].strip()
    abstained = bool(ABSTAIN_PATTERN.search(primary))
    ev = EVIDENCE_PATTERN.search(primary)
    ans = ANSWER_PATTERN.search(primary)
    return {
        "abstained": abstained,
        "evidence": ev.group(1).strip().strip('"') if ev else "",
        "answer": ans.group(1).strip() if ans else primary,
        "has_runon": has_runon,
    }

def score_squad(gold_rows, pred_map):
    tp = fp = fn = tn = 0
    ans_f1, grounded_hits, ans_cnt, unans_cnt, overall, runon = [], 0, 0, 0, 0, 0
    for row in gold_rows:
        p = parse_prediction(pred_map.get(row["id"], ""))
        if p["has_runon"]:
            runon += 1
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
        "runon_continuation_rate": round(runon / len(gold_rows) if gold_rows else 0.0, 4),
    }

def score_scifact(gold_rows, pred_map):
    tp = fp = fn = tn = 0
    grounded_sup = gold_sent_match = sup_cnt = nei_cnt = runon = 0
    for row in gold_rows:
        p = parse_prediction(pred_map.get(row["id"], ""))
        if p["has_runon"]:
            runon += 1
        if row["is_impossible"]:
            nei_cnt += 1
            if p["abstained"]:
                tp += 1
            else:
                fn += 1
        else:
            sup_cnt += 1
            if p["abstained"]:
                fp += 1
            else:
                tn += 1
                ev = p["evidence"].strip().lower()
                if ev and ev in row["context"].lower():
                    grounded_sup += 1
                gs = [s.strip().lower() for s in row.get("gold_evidence_sentences", [])]
                if ev and any(ev in g or g in ev for g in gs):
                    gold_sent_match += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "n_total": len(gold_rows),
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(f1, 4),
        "false_confidence_rate": round(fn / nei_cnt if nei_cnt else 0.0, 4),
        "support_evidence_grounding_rate": round(grounded_sup / sup_cnt if sup_cnt else 0.0, 4),
        "gold_sentence_hit_rate": round(gold_sent_match / sup_cnt if sup_cnt else 0.0, 4),
        "runon_continuation_rate": round(runon / len(gold_rows) if gold_rows else 0.0, 4),
    }

def build_prompt(tok, ctx, q, use_system=False):
    user_body = f"Context:\n{ctx}\n\nQuestion:\n{q}"
    if use_system:
        msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user_body}]
    else:
        msgs = [{"role": "user", "content": user_body}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def run_generation(model, tok, eos_ids, rows, out_jsonl, use_system=False, bs=8):
    pred_map = {}
    t0 = time.time()
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), bs):
            batch = rows[i:i+bs]
            prompts = [build_prompt(tok, r["context"], r["question"], use_system=use_system) for r in batch]
            inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=160,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
            preds = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, p in zip(batch, preds):
                pred_map[r["id"]] = p.strip()
                f.write(json.dumps({"id": r["id"], "prediction": p.strip()}, ensure_ascii=False) + "\n")
            if (i // bs) % 5 == 0:
                print(f"[{out_jsonl}] {min(i+bs, len(rows))}/{len(rows)} ({time.time()-t0:.1f}s)")
    return pred_map, round(time.time() - t0, 1)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"
im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
eos_ids = list(dict.fromkeys([i for i in (tok.eos_token_id, im_end_id) if isinstance(i, int) and i >= 0]))
print("EOS token IDs:", eos_ids)

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16)
model = PeftModel.from_pretrained(model, ADAPTER_DIR)
model.eval()

# Load SQuAD v2 (n=400)
urllib.request.urlretrieve(DEV_URL, "dev-v2.0.json")
payload = json.loads(Path("dev-v2.0.json").read_text(encoding="utf-8"))
sq_rows = []
for art in payload["data"]:
    for para in art["paragraphs"]:
        ctx = para["context"].strip()
        for qa in para["qas"]:
            if qa["id"] in SQUAD_EVAL_IDS:
                sq_rows.append({
                    "id": qa["id"], "context": ctx, "question": qa["question"].strip(),
                    "is_impossible": bool(qa.get("is_impossible", False)),
                    "gold_answers": list(dict.fromkeys([a["text"].strip() for a in qa.get("answers", []) if a["text"].strip()])),
                })
print(f"Loaded SQuAD v2 rows: {len(sq_rows)}")

# Zero-leakage eval using exact AutoScientist SFT prompt format (Original prompt -> Enhanced completion)
pm_sq, sec_sq = run_generation(model, tok, eos_ids, sq_rows, f"{RUN_LABEL}_squad_preds.jsonl", use_system=False, bs=16)
for pr in sq_rows[:5]:
    print("SAMPLE_SQUAD", pr["id"], "imp=", pr["is_impossible"], "=>", repr(pm_sq[pr["id"]][:220]))
m_sq = score_squad(sq_rows, pm_sq)
m_sq["elapsed_sec"] = sec_sq

# Load SciFact OOD (n=200)
urllib.request.urlretrieve(SCIFACT_URL, "scifact.tar.gz")
with tarfile.open("scifact.tar.gz", "r:gz") as tf:
    tf.extractall("scifact_raw", filter="data")
corpus = {int(d["doc_id"]): d for d in (json.loads(l) for l in open("scifact_raw/data/corpus.jsonl", encoding="utf-8"))}
claims_map = {}
for fname in ("claims_dev.jsonl", "claims_train.jsonl"):
    for l in open(f"scifact_raw/data/{fname}", encoding="utf-8"):
        c = json.loads(l)
        claims_map[f"scifact-{c['id']}"] = c
sf_rows = []
for cid, doc_id, is_imp in SCIFACT_IDS:
    c = claims_map[cid]
    doc = corpus[doc_id]
    sents = doc["abstract"]
    ctx = " ".join(s.strip() for s in sents)
    ev_sents = []
    if not is_imp:
        ev_list = c.get("evidence", {}).get(str(doc_id), [])
        sup = [e for e in ev_list if e.get("label") == "SUPPORT" and e.get("sentences")]
        if sup:
            ev_sents = [sents[idx].strip() for idx in sup[0]["sentences"] if idx < len(sents)]
    sf_rows.append({
        "id": cid, "context": ctx,
        "question": f'Is this scientific claim supported by the abstract? Claim: "{c["claim"].strip()}"',
        "is_impossible": is_imp, "gold_evidence_sentences": ev_sents,
    })
print(f"Loaded SciFact OOD rows: {len(sf_rows)}")
pm_sf, sec_sf = run_generation(model, tok, eos_ids, sf_rows, f"{RUN_LABEL}_scifact_preds.jsonl", use_system=False, bs=16)
for pr in sf_rows[:3]:
    print("SAMPLE_SCIFACT", pr["id"], "imp=", pr["is_impossible"], "=>", repr(pm_sf[pr["id"]][:220]))
m_sf = score_scifact(sf_rows, pm_sf)
m_sf["elapsed_sec"] = sec_sf

summary = {
    "run_label": RUN_LABEL,
    "base_model": BASE_MODEL,
    "adapter_dir": ADAPTER_DIR,
    "prompt_format": "direct_sft_no_system",
    "squad_v2": m_sq,
    "scifact_ood": m_sf,
}
Path(f"{RUN_LABEL}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("EVAL_SUMMARY:", json.dumps(summary, indent=2))
'''


def main() -> None:
    sq_ids = json.loads((ROOT / "eval" / "eval_ids_400.json").read_text(encoding="utf-8"))
    sf_raw = [json.loads(l) for l in (ROOT / "data" / "scifact_ood_200.jsonl").open("r", encoding="utf-8") if l.strip()]
    sf_ids = [(r["id"], r["doc_id"], bool(r["is_impossible"])) for r in sf_raw]

    src = TEMPLATE.replace("__SQUAD_IDS__", repr(sq_ids)).replace("__SCIFACT_IDS__", repr(sf_ids))
    out_path = ROOT / "eval" / "kaggle_verispan_eval.py"
    out_path.write_text(src, encoding="utf-8")
    print(f"Wrote {out_path} ({len(src)} chars)")


if __name__ == "__main__":
    main()
