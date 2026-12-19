# Project Brief — HackCulture: Adaptive Intelligence Challenge (by Adaption)

> **Status:** `[LOCKED — OPTION A]` (Evidence-Grounded Abstention & Claim-Verification Model)

## 1. Event & Deadline Lock
- **Challenge:** HackCulture — Adaptive Intelligence Challenge (by Adaption)
- **Challenge Page:** https://hackculture.io/hackathons/adaptive-intelligence-challenge
- **Manage Dashboard:** https://hackculture.io/my-events/manage/6b0c43399e4e264f261aa8b8
- **Adaption App:** https://adaptionlabs.ai/app/autoscientist (`pushkarkumar0997@gmail.com`, 1,000 + 250 referral credits)
- **Prize Pool:** ₹1,50,000 (1st) / ₹1,00,000 (2nd) / ₹50,000 (3rd) cash + matching Adaption credits
- **Hard Deadline:** `2026-12-19 23:59 IST` (`2026-12-19 18:29 UTC`) — **VERIFIED OPEN** on `/my-events/manage/6b0c43399e4e264f261aa8b8?tab=submissions` (`Time Left: ~1d 3h`, all fields unlocked, `Save` button enabled).
- **Internal Freeze (8h early):** `2026-12-19 15:59 IST` (`2026-12-19 10:29 UTC`) — once submitted on HackCulture, solutions **cannot be modified**.

### Verified HackCulture Submission Form Fields (9 Fields)
1. `Theme *` (Required dropdown)
2. `Project Title *` (Required)
3. `Briefly describe your idea *` (Required)
4. `Project GitHub repository` (Optional — will include)
5. `Social Media post link (LinkedIn) *` (**Required**)
6. `Social Media post link (X)` (Optional)
7. `Kaggle Link *` (**Required**)
8. `Hugging Face Link *` (**Required**)
9. `Additional URL` (Optional)

## 2. Recommended 48-Hour Track (Proposed: Option A)
**Option A — Evidence-Grounded Abstention & Claim-Verification Model**

- **Why Option A wins for 48 hours:**
  1. **Full Adaption Platform Fit:** Uses **Forge** (document-to-training data), **Blueprint** (strict policy: *"cite exact supporting span from context or abstain with `INSUFFICIENT_EVIDENCE`"*), **AutoScientist** (co-optimizes data + training recipe against Abstention F1 & Span Grounding), and **Visualize** (inspects hallucination vs. grounded clusters linked to rows).
  2. **Deterministic, Fast Evaluation:** Evaluates cleanly on public unanswerable/claim-verification benchmarks (e.g., **SQuAD v2** unanswerable split + **SciFact** / **HaluEval** QA) without slow or noisy LLM-as-a-judge loops.
  3. **Clear Baseline Contrast:** Standard instruction-tuned base models over-answer unanswerable/unsupported questions (high false-confidence rate). Blueprint + Forge + AutoScientist directly targets this measurable gap.

- **Proposed Dataset & Evaluation Split (Zero-Leakage):**
  - **Source:** Public grounded QA / claim-verification slices (e.g., SQuAD v2 + SciFact or HaluEval QA), split strictly into `train` (for Adaption Forge/AutoScientist) and held-out `eval` (locked locally + Kaggle GPU).
  - **Primary Metric:** **Abstention F1** (binary detection of unsupported/unanswerable queries) + **Evidence-Span Grounding** (exact/token F1 overlap with gold supporting span when answerable), plus **False-Confidence Rate** (lower is better).

## 3. 48-Hour Execution Plan
- **M0 (Setup & Track Lock):** Initialize `adaptive-intelligence-challenge/`, confirm Option A scope & dataset, lock baseline eval script locally (`<2 min` smoke check).
- **M1 (Unadapted Baseline):** Run base model evaluation on held-out test slice (Kaggle GPU) and record `EXP-001` in `EXPERIMENTS.md`.
- **M2 (Adaption Data + AutoScientist):** Build dataset via **Forge** + **Blueprint**, co-optimize via **AutoScientist**, and generate **Visualize** row-linked insights.
- **M3 (Adapted Eval & Packaging):** Evaluate adapted open-weight model on the exact same held-out slice (`EXP-002+`), export weights + model card to **Hugging Face** (`PushkarKumar`) and **Kaggle** (`pushkarkumar0997`), and push reproducible eval repo to **GitHub** (`Pushkar0997/verispan-adaptive-abstention`).
- **M4 (Human Approval & Submission):** Present complete package (idea summary, HF link, Kaggle link, GitHub repo, LinkedIn post, benchmark table) for explicit approval before clicking final Submit on HackCulture before `2026-12-19 23:59 IST` hard cutoff.
