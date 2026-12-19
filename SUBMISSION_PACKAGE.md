# HackCulture Submission Package — Draft (DO NOT SUBMIT WITHOUT APPROVAL)

> **Event:** HackCulture — Adaptive Intelligence Challenge (by Adaption)
> **Hard Cutoff:** `2026-12-19 23:59 IST` (`18:29 UTC`)
> **Internal Freeze:** `2026-12-19 15:59 IST` (`10:29 UTC`)
> **Status:** `[DRAFT — AWAITING EXP-002 ADAPTED MODEL, VISUALIZE, HF & KAGGLE LINKS]`

## Exact HackCulture Form Fields (9 Fields)

1. **Theme \*:** `[Confirm dropdown option on HackCulture form — e.g., AI Safety / Reliability / Grounded AI / Open Track]`
2. **Project Title \*:** `VeriSpan: Evidence-Grounded Abstention & Claim Verification with Adaption`
3. **Briefly describe your idea \*:**
   > Standard instruction-tuned LLMs frequently answer unanswerable questions with fabricated confidence instead of abstaining, and often paraphrase or distort quoted evidence. On a zero-leakage SQuAD v2 held-out benchmark (`n = 400`, zero article/context overlap), unadapted `mistralai/Mistral-7B-Instruct-v0.2` (4-bit NF4) showed a **31.5% False-Confidence Rate**, only **44.0% Evidence Grounding Rate**, and **47.8% Overall Grounded Accuracy**.
   >
   > Using the full **Adaption Labs** stack, **VeriSpan** enforces a strict machine-verifiable output contract: cite an exact verbatim supporting sentence (`EVIDENCE: "..."` / `ANSWER: ...`) when supported, or abstain explicitly (`ABSTAIN: INSUFFICIENT_EVIDENCE` / `REASON: ...`) when unsupported.
   > - **Adaptive Data + Blueprint:** Uploaded a balanced 1,500-row SQuAD v2 training split (`750` answerable upgraded to verbatim supporting sentences + `750` unanswerable). Adaption Data Diagnosis graded the raw split **C (6/10, 7.5th percentile)**. Applied `Prompt Deduplication`, `House Special`, `Hallucination mitigation`, and a custom `Blueprint` policy (`15` credits).
   > - **AutoScientist:** `[PENDING — insert LoRA run ID, hyperparameters, and credit cost]`
   > - **Visualize:** `[PENDING — insert row-linked insights]`
   > - **Evaluation (Kaggle Tesla T4, zero-leakage):** `[PENDING — insert final SQuAD v2 n=400 & SciFact OOD n=200 table]`
4. **Project GitHub repository (Optional):** `https://github.com/Pushkar0997/verispan-adaptive-abstention` *(currently private; flip public after approval)*
5. **Social Media post link (LinkedIn) \*:** `[PENDING — draft below; publish only after approval]`
6. **Social Media post link (X) (Optional):** `[OPTIONAL]`
7. **Kaggle Link \*:** `[PENDING — publish model/weights + notebook under pushkarkumar0997]`
8. **Hugging Face Link \*:** `[PENDING — publish LoRA weights + model card under Pushkar0997]`
9. **Additional URL (Optional):** `[e.g., Adaption Visualize link or Kaggle eval notebook URL]`

---

## Draft LinkedIn Post (For Pushkar's Approval — Update `[PENDING]` Numbers First)

> Most LLM RAG demos fail silently on the hardest case: questions the context cannot actually answer.
>
> I tested unadapted `Mistral-7B-Instruct-v0.2` (4-bit NF4) on a zero-leakage SQuAD v2 held-out split (`n = 400`, zero article/context overlap) with a strict system prompt requiring either a verbatim context quote or `ABSTAIN: INSUFFICIENT_EVIDENCE`.
>
> Baseline results (Kaggle Tesla T4):
> - False-Confidence Rate: `31.5%` (63/200 unanswerable questions answered anyway)
> - Evidence Grounding Rate: `44.0%`
> - Overall Grounded Accuracy: `47.8%`
>
> For the HackCulture Adaptive Intelligence Challenge by Adaption Labs, I built **VeriSpan** — using Adaption's Data Diagnosis (raw split graded C, 6/10), Blueprint + Hallucination Mitigation, AutoScientist, and Visualize to adapt `Mistral-7B-Instruct-v0.2` into a calibrated, quote-verifiable model.
>
> `[PENDING — insert EXP-002 SQuAD v2 + SciFact OOD deltas]`
>
> Open weights + reproducible evaluation harness:
> - GitHub: `[LINK]`
> - Hugging Face: `[LINK]`
> - Kaggle: `[LINK]`
>
> `#AdaptionLabs #HackCulture #OpenWeightAI #HallucinationMitigation #LLMEvaluation`
