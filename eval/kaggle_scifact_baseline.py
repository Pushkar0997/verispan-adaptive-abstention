import json, re, string, subprocess, sys, tarfile, time, urllib.request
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

RUN_LABEL = 'exp001_ood'
BASE_MODEL = 'mistralai/Mistral-7B-Instruct-v0.2'
ADAPTER_REPO = None
RUN_SQUAD = False
RUN_SCIFACT = True

SQUAD_EVAL_IDS = set([])
SCIFACT_IDS = [('scifact-473', 4373433, True), ('scifact-997', 16472469, False), ('scifact-244', 21498497, True), ('scifact-159', 9394119, False), ('scifact-700', 4350400, True), ('scifact-673', 2095573, False), ('scifact-1104', 3898784, False), ('scifact-587', 16999023, True), ('scifact-698', 22544171, True), ('scifact-891', 2097256, True), ('scifact-721', 1834762, False), ('scifact-766', 7552215, False), ('scifact-1019', 11603066, False), ('scifact-343', 5884524, False), ('scifact-337', 2097256, True), ('scifact-111', 13513790, False), ('scifact-255', 5850219, True), ('scifact-39', 13497630, False), ('scifact-1330', 14075252, True), ('scifact-1157', 12584053, False), ('scifact-381', 18340282, False), ('scifact-899', 13106686, True), ('scifact-258', 22080671, False), ('scifact-1230', 13905670, False), ('scifact-826', 4678846, True), ('scifact-830', 1897324, True), ('scifact-1036', 4547102, False), ('scifact-904', 7370282, False), ('scifact-376', 22401061, True), ('scifact-155', 37549932, False), ('scifact-461', 40096222, False), ('scifact-397', 1456068, False), ('scifact-72', 6076903, True), ('scifact-197', 2177022, False), ('scifact-339', 23349986, False), ('scifact-364', 1550937, True), ('scifact-713', 18421962, True), ('scifact-643', 15535511, False), ('scifact-976', 5304891, True), ('scifact-1001', 5702790, True), ('scifact-121', 31460499, False), ('scifact-1199', 16760369, True), ('scifact-1119', 5323845, False), ('scifact-679', 13639330, True), ('scifact-552', 1471041, True), ('scifact-378', 45154987, False), ('scifact-213', 13625993, True), ('scifact-1008', 2547636, True), ('scifact-315', 3701541, True), ('scifact-300', 3553087, True), ('scifact-863', 20568364, False), ('scifact-946', 8428935, True), ('scifact-951', 21414718, False), ('scifact-478', 14767844, True), ('scifact-821', 8646760, True), ('scifact-866', 37822406, True), ('scifact-436', 14637235, False), ('scifact-973', 27446873, False), ('scifact-732', 34469966, True), ('scifact-45', 56893404, True), ('scifact-762', 4695046, True), ('scifact-1324', 19912367, False), ('scifact-1190', 30655442, True), ('scifact-47', 26996935, False), ('scifact-521', 34873974, False), ('scifact-1091', 2603304, True), ('scifact-130', 27768226, False), ('scifact-100', 4381486, False), ('scifact-1115', 44048701, False), ('scifact-1162', 15305881, False), ('scifact-1269', 13900610, False), ('scifact-220', 19205437, False), ('scifact-86', 7521113, False), ('scifact-1257', 581832, True), ('scifact-1169', 4319174, False), ('scifact-962', 13931771, False), ('scifact-507', 30774694, True), ('scifact-894', 14724693, True), ('scifact-182', 11369420, True), ('scifact-984', 6828370, False), ('scifact-439', 4423559, True), ('scifact-325', 40349336, True), ('scifact-574', 10300888, True), ('scifact-235', 4388470, False), ('scifact-1159', 12584053, False), ('scifact-933', 14711483, False), ('scifact-1394', 2251426, True), ('scifact-1089', 17628888, False), ('scifact-568', 23418635, False), ('scifact-37', 5152028, True), ('scifact-91', 1084345, True), ('scifact-336', 2097256, True), ('scifact-161', 6903077, True), ('scifact-926', 16390264, False), ('scifact-784', 2356950, False), ('scifact-1100', 7662206, True), ('scifact-272', 11614737, False), ('scifact-755', 17844478, True), ('scifact-989', 9988425, True), ('scifact-748', 11291348, False), ('scifact-243', 8148122, False), ('scifact-253', 37424881, True), ('scifact-1148', 4828631, False), ('scifact-14', 641786, True), ('scifact-251', 1568684, False), ('scifact-1401', 5185871, True), ('scifact-362', 38587347, True), ('scifact-1378', 2488880, False), ('scifact-1030', 6441369, False), ('scifact-783', 40632104, True), ('scifact-304', 14797520, True), ('scifact-53', 45638119, False), ('scifact-449', 12209494, True), ('scifact-172', 12670680, False), ('scifact-626', 16355392, False), ('scifact-1043', 17671145, False), ('scifact-1020', 9433958, False), ('scifact-554', 1049501, True), ('scifact-550', 33499189, True), ('scifact-611', 32408470, True), ('scifact-1361', 15488881, False), ('scifact-152', 15488881, False), ('scifact-1018', 11603066, False), ('scifact-1067', 4429668, True), ('scifact-1053', 18816720, True), ('scifact-935', 5483793, False), ('scifact-404', 1921218, True), ('scifact-1310', 8042158, True), ('scifact-898', 13106686, True), ('scifact-132', 7975937, True), ('scifact-617', 18670, True), ('scifact-857', 43334921, False), ('scifact-646', 12810152, False), ('scifact-657', 8533245, False), ('scifact-1074', 14658685, True), ('scifact-204', 7898952, True), ('scifact-411', 14924526, True), ('scifact-1033', 6836086, True), ('scifact-85', 7521113, False), ('scifact-224', 6944800, True), ('scifact-386', 16495649, False), ('scifact-383', 13770184, True), ('scifact-1000', 16472469, False), ('scifact-217', 21366394, False), ('scifact-977', 39264456, False), ('scifact-70', 5956380, False), ('scifact-241', 2212067, False), ('scifact-1356', 13764090, False), ('scifact-1136', 33370, False), ('scifact-564', 2867345, False), ('scifact-228', 4928057, False), ('scifact-677', 857189, True), ('scifact-999', 16472469, False), ('scifact-1025', 32408470, True), ('scifact-21', 41493639, True), ('scifact-1163', 15305881, False), ('scifact-1207', 18909530, True), ('scifact-527', 3863543, True), ('scifact-1121', 4456756, False), ('scifact-585', 42291761, True), ('scifact-167', 18872233, False), ('scifact-1179', 31272411, True), ('scifact-1304', 12631697, True), ('scifact-814', 33387953, True), ('scifact-35', 5152028, True), ('scifact-831', 1897324, True), ('scifact-448', 2052720, False), ('scifact-356', 6144337, False), ('scifact-548', 18199839, False), ('scifact-805', 22180793, False), ('scifact-610', 40096222, True), ('scifact-703', 4350400, True), ('scifact-280', 25001628, False), ('scifact-577', 5289038, True), ('scifact-914', 3203590, True), ('scifact-490', 56893404, True), ('scifact-1181', 301838, False), ('scifact-1400', 14706752, True), ('scifact-1363', 8290953, True), ('scifact-1086', 39281140, False), ('scifact-1097', 26851674, False), ('scifact-1291', 56893404, True), ('scifact-116', 33872649, False), ('scifact-1225', 9650982, False), ('scifact-49', 5953485, False), ('scifact-631', 5468807, False), ('scifact-214', 13625993, True), ('scifact-259', 8883846, True), ('scifact-1195', 26283293, True), ('scifact-375', 1522647, False), ('scifact-838', 15928989, True), ('scifact-144', 10582939, False), ('scifact-641', 5912283, False), ('scifact-403', 1921218, True), ('scifact-1325', 40476126, True), ('scifact-1165', 4455466, True), ('scifact-815', 8148304, False), ('scifact-871', 195689316, True), ('scifact-576', 4468861, False), ('scifact-391', 1148122, True)]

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
    has_runon = bool(RUNON_SPLIT.search(text))
    primary = RUNON_SPLIT.split(text, maxsplit=1)[0].strip()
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

def run_generation(model, tok, rows, out_jsonl, bs=8):
    pred_map = {}
    t0 = time.time()
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), bs):
            batch = rows[i:i+bs]
            prompts = [tok.apply_chat_template([{"role": "user", "content": SYSTEM_PROMPT + "\n\nContext:\n" + r["context"] + "\n\nQuestion:\n" + r["question"]}], tokenize=False, add_generation_prompt=True) for r in batch]
            inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
            preds = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, p in zip(batch, preds):
                pred_map[r["id"]] = p.strip()
                f.write(json.dumps({"id": r["id"], "prediction": p.strip()}, ensure_ascii=False) + "\n")
            if (i // bs) % 5 == 0:
                print(f"[{out_jsonl}] {min(i+bs, len(rows))}/{len(rows)} ({time.time()-t0:.1f}s)")
    return pred_map, round(time.time() - t0, 1)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16)
if ADAPTER_REPO:
    print("Loading PEFT LoRA adapter:", ADAPTER_REPO)
    model = PeftModel.from_pretrained(model, ADAPTER_REPO)
model.eval()

summary = {"run_label": RUN_LABEL, "base_model": BASE_MODEL, "adapter_repo": ADAPTER_REPO or "none"}

if RUN_SQUAD:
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
    pm, sec = run_generation(model, tok, sq_rows, f"{RUN_LABEL}_squad_preds.jsonl")
    m = score_squad(sq_rows, pm)
    m["elapsed_sec"] = sec
    summary["squad_v2"] = m

if RUN_SCIFACT:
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
    pm, sec = run_generation(model, tok, sf_rows, f"{RUN_LABEL}_scifact_preds.jsonl")
    m = score_scifact(sf_rows, pm)
    m["elapsed_sec"] = sec
    summary["scifact_ood"] = m

Path(f"{RUN_LABEL}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("EVAL_SUMMARY:", json.dumps(summary, indent=2))
