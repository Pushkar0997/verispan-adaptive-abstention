"""Prepare a 200-row zero-leakage SciFact OOD scientific claim-verification eval set.

Uses claims_dev.jsonl (or claims_train.jsonl if needed) + corpus.jsonl:
- 100 SUPPORT claims (must cite verbatim supporting sentence from abstract)
- 100 NOT_ENOUGH_INFO claims (paired with a distractor/retrieved abstract; must abstain)
"""

from __future__ import annotations

import json
import random
import tarfile
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw" / "scifact"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"


def download_and_extract() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / "data.tar.gz"
    if not archive.exists():
        print(f"Downloading {SCIFACT_URL} ...")
        urllib.request.urlretrieve(SCIFACT_URL, archive)
    extracted = RAW_DIR / "data"
    if not extracted.exists():
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(RAW_DIR, filter="data")
    return extracted


def main() -> None:
    rng = random.Random(42)
    root = download_and_extract()

    corpus: dict[int, dict] = {}
    with (root / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[int(doc["doc_id"])] = doc
    all_doc_ids = list(corpus.keys())

    support_rows: list[dict] = []
    nei_rows: list[dict] = []

    claims_files = [root / "claims_dev.jsonl", root / "claims_train.jsonl"]
    seen_ids: set[str] = set()
    for cf in claims_files:
        if not cf.exists():
            continue
        with cf.open("r", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                cid = f"scifact-{c['id']}"
                if cid in seen_ids:
                    continue
                claim_text = c["claim"].strip()
                evidence = c.get("evidence", {})
                cited = [int(d) for d in c.get("cited_doc_ids", []) if int(d) in corpus]

                if evidence:
                    # Look for SUPPORT evidence with exact sentence indices
                    for doc_id_str, ev_list in evidence.items():
                        doc_id = int(doc_id_str)
                        if doc_id not in corpus:
                            continue
                        sup_entries = [e for e in ev_list if e.get("label") == "SUPPORT" and e.get("sentences")]
                        if not sup_entries:
                            continue
                        doc = corpus[doc_id]
                        sents = doc["abstract"]
                        ctx = " ".join(s.strip() for s in sents)
                        ev_sents = [sents[idx].strip() for idx in sup_entries[0]["sentences"] if idx < len(sents)]
                        if not ev_sents:
                            continue
                        support_rows.append(
                            {
                                "id": cid,
                                "context": ctx,
                                "question": f'Is this scientific claim supported by the abstract? Claim: "{claim_text}"',
                                "is_impossible": False,
                                "gold_answers": ["SUPPORTED"],
                                "gold_evidence_sentences": ev_sents,
                                "doc_id": doc_id,
                            }
                        )
                        seen_ids.add(cid)
                        break
                elif cited:
                    # NEI: claim explicitly lacks evidence in its cited abstract(s)
                    doc = corpus[cited[0]]
                    ctx = " ".join(s.strip() for s in doc["abstract"])
                    nei_rows.append(
                        {
                            "id": cid,
                            "context": ctx,
                            "question": f'Is this scientific claim supported by the abstract? Claim: "{claim_text}"',
                            "is_impossible": True,
                            "gold_answers": [],
                            "doc_id": cited[0],
                        }
                    )
                    seen_ids.add(cid)

    rng.shuffle(support_rows)
    rng.shuffle(nei_rows)
    eval_ood = support_rows[:100] + nei_rows[:100]
    rng.shuffle(eval_ood)

    out_path = DATA_DIR / "scifact_ood_200.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in eval_ood:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Prepared SciFact OOD eval: total={len(eval_ood)} "
        f"(available support={len(support_rows)}, nei={len(nei_rows)}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
