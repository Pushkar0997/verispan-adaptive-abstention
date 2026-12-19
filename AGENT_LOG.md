# Agent Log — Adaptive Intelligence Challenge

## 2026-12-15 23:36 IST (18:06 UTC) — Session Start & Workspace Scaffold
- Created `d:\Coding_Work\Hackathons\adaptive-intelligence-challenge\` with:
  - `BRIEF.md` (event details, `2026-12-17 23:59 IST` / `18:29 UTC` hard cutoff, `11:59 IST` internal freeze, proposed Option A 48-hour scope)
  - `CONTRACT.md` ($0 spend lock, local `7.77 GB` RAM guardrails, Pushkar-only git authorship, evidence-first & submission safety gates)
  - `EXPERIMENTS.md` (locked deadlines, compute routing, `EXP-000` setup entry)
  - `AGENT_LOG.md` (this log)
- **Next Step:** Confirm Option A (Evidence-Grounded Abstention & Claim-Verification Model) vs. Option B/C with Pushkar before spending Adaption credits or pulling datasets.

## 2026-12-18 20:49 IST (15:19 UTC) — Live HackCulture Deadline Check
- Checked `https://hackculture.io/hackathons/adaptive-intelligence-challenge` via browser subagent:
  - Sidebar shows `DEADLINE: 2 days left`, `Register Now` active, header dates `Nov 19, 2026 – Dec 21, 2026`.
  - Live Schedule shows `Registration` and `Build & Final Submission` both **Live** through **`19 Dec 2026, 11:59 PM`** (`Evaluations & Judging` `18 Dec – 20 Dec`, `Winner Announcement` `21 Dec`).
  - Overview prose still mentions `17th December`, creating a discrepancy.
  - Manage Dashboard (`https://hackculture.io/my-events/manage/6b0c43399e4e264f261aa8b8`) redirected to `/auth` (login required to verify whether the Submit form is unlocked).
- Updated `BRIEF.md` and `EXPERIMENTS.md` to reflect the `2026-12-19 23:59 IST` schedule cutoff and `15:59 IST` internal freeze.
- **Next Step:** Have Pushkar sign in to HackCulture in the browser pane to confirm the submission button is live, and confirm Option A so we start building immediately.

## 2026-12-18 20:57 IST (15:27 UTC) — Manage Dashboard Verified Unlocked
- Verified `https://hackculture.io/my-events/manage/6b0c43399e4e264f261aa8b8?tab=submissions` while signed in:
  - Phase `Build & Final Submission` is **LIVE** with `Time Left: 1d 3h 2m 31s` (`Dec 10 – Dec 19, 2026, 11:59 PM`).
  - Submission form is unlocked and editable (`Save` button enabled).
  - Recorded all 9 exact form fields in `BRIEF.md` (notably **LinkedIn post link** is required alongside **Kaggle Link** and **Hugging Face Link**).
- **Next Step:** Confirm Option A (or B/C) and inspect `https://adaptionlabs.ai/app` to lock the base model, dataset split, and credit budget before spending Adaption credits.

## 2026-12-18 20:59 IST (15:29 UTC) — Track Locked: Option A
- Pushkar confirmed proceeding with the highest-value track: **Option A — Evidence-Grounded Abstention & Claim-Verification Model**.
- Locked `BRIEF.md` and `EXPERIMENTS.md` to Option A (`Abstention F1`, `Evidence-Span Token F1`, `False-Confidence Rate`).
- Launching read-only browser inspection of `https://adaptionlabs.ai/app` to map available base models, Forge/Blueprint/AutoScientist input formats, credit costs, and weight export flow.

## 2026-12-19 07:25 IST (01:55 UTC) — Kaggle Baseline Running + Adaption Data Diagnosis Verified
- Exact Kaggle handle confirmed: **`pushkarkumar0997`** (refreshed quota: 30h GPU / 20h TPU).
- Launched Kaggle GPU baseline eval (`EXP-001`): `pushkarkumar0997/verispan-baseline-eval-mistral-7b-instruct-v0-2` (kernel `153198118`, status `RUNNING`).
- Verified Adaption Adaptive Data upload (`adaption_train_1500.csv`, dataset `93ae021b-63ac-4160-8a88-dca0e1539406`):
  - Data Diagnosis: `reading_comprehension_abstain`, 1,500 rows, avg prompt `113.1 words`, avg completion `18.8 words`, quality **Grade C (6/10, 7.5th percentile)**.
  - Recipes enabled: `Prompt Deduplication`, `House Special`, `Hallucination mitigation` + custom **Blueprint** enforcing strict verbatim `EVIDENCE:`/`ANSWER:` or `ABSTAIN: INSUFFICIENT_EVIDENCE`/`REASON:`.
  - Cost verified from screenshot: **`15 Credits`** (`2,500` current balance -> `2,485` remaining).
- Launching the 15-credit Adaptive Data job now.

## 2026-12-19 08:06 IST (02:36 UTC) — Adaptive Data Complete, Visualize Catch, AutoScientist Running
- **Adaptive Data (`349d2137-f1d7-4a4c-a207-1dc1fae67ec9`):** **Success**, Quality Grade **C → B (`+36.7%`, domain percentile `7.5 → 25.6`)**, cost `15` credits (`2,485` remaining).
- **Adaption Visualize (`066734ba-5f8c-44dd-a843-0ea765d2716d`):** Free, interactive Vega box plot with `2,997`-row `Show data table` exposing exact `source row` indices.
  - **Key scientific catch:** Answerable rows shifted from `750/1500 (50.0%)` → **`833 (55.5%)`**, unanswerable `664 (44.3%)`, and `3` mixed-marker rows! Median unanswerable completion length shifted `14 → 44 words` (vs `31 → 36 words` answerable).
- **AutoScientist (`567a40df-db12-4305-a92c-8596cd19c8cc`):** **Running** on **`1x NVIDIA H100 80GB` for `0 Credits`** (`AdaptYourWorld` voucher). Base model: **`Qwen/Qwen3-4B-Base`** (`LoRA r=64, alpha=128`, 7 linear projections, `4 ep`, `lr=5e-5`, cosine, `n_evals=5`, `0` augmentation rows).
- **SciFact OOD Baseline (`EXP-001-OOD`):** Verified locally (`Mistral-7B-Instruct-v0.2`, `AbsF1=0.8696, FCR=0.1000, Grnd=0.3200, GoldSent=0.2100, RunOn=0.0050`).
- **Matched Base Baseline (`Qwen/Qwen3-4B-Base`):** Launched on Kaggle GPU (`pushkarkumar0997/verispan-qwen3-4b-base-eval`, SQuAD v2 `n=400` + SciFact OOD `n=200`).
