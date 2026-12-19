# HackCulture Submission Package — Final (WAIT FOR USER TO CLICK FINAL SUBMIT)

> **Event:** HackCulture — Adaptive Intelligence Challenge (by Adaption)
> **Hard Cutoff:** `2026-12-19 23:59 IST` (`18:29 UTC`)
> **Submission Form:** https://hackculture.io/my-events/manage/6b0c43399e4e264f261aa8b8?tab=submissions
> **Status:** `[FINALIZED — READY FOR USER VERIFICATION & FINAL SUBMIT]`

## Exact HackCulture Form Fields (9 Fields)

1. **Theme \*:** `Build, Customize & Release Your Model` (Problem Statement: `Build, Customize & Release Your Model`)
2. **Project Title \*:** `VeriSpan: Evidence-Grounded Abstention & Claim Verification with Adaption`
3. **Briefly describe your idea \*:**
   > Language models routinely answer unanswerable questions with fabricated confidence instead of abstaining, and paraphrase rather than quote verbatim source spans. On our zero-leakage SQuAD v2 held-out split (`n = 400`, 200 answerable / 200 unanswerable, zero article/ID/context overlap), pretrained `Qwen/Qwen3-4B-Base` scored `0.0000` Abstention F1 (`100%` False-Confidence Rate, `98%` run-on continuations), and even a prompted 7B instruction-tuned reference (`mistralai/Mistral-7B-Instruct-v0.2`) still answered `31.5%` (`63/200`) of unanswerable questions and grounded only `44.0%` of answers verbatim (`47.8%` Overall Grounded Accuracy). On unseen biomedical claim verification (SciFact OOD, `n = 200`), Mistral-7B achieved `0.8696` Abstention F1 but only `32.0%` verbatim evidence grounding and `21.0%` gold-sentence hit rate.
   >
   > Using the full **Adaption Labs** stack (`15` free credits total), **VeriSpan** adapts `Qwen/Qwen3-4B-Base` to enforce a strict machine-verifiable output contract: cite an exact verbatim supporting sentence (`EVIDENCE: "..."` / `ANSWER: ...`) when supported, or explicitly abstain (`ABSTAIN: INSUFFICIENT_EVIDENCE` / `REASON: ...`) when unsupported.
   > - **Adaptive Data + Blueprint (`349d2137-f1d7-4a4c-a207-1dc1fae67ec9`, `15` credits):** Curated 1,500 balanced zero-leakage SQuAD v2 training rows (`750` verbatim supporting-sentence citations + `750` abstentions). Applied `Prompt Deduplication`, `House Special`, `Hallucination mitigation`, and a custom `Blueprint` policy, raising data quality **Grade C → B (`+36.7%`, 7.5th → 25.6th percentile)**.
   > - **Visualize (`066734ba-5f8c-44dd-a843-0ea765d2716d`, free):** Row-linked `2,997`-row Vega audit uncovered an empirical label-drift artifact during enhancement (`750/750 → 833` answerable / `664` unanswerable / `3` mixed; median abstention explanation grew `14 → 44` words), informing future pre-SFT label-flip filtering.
   > - **AutoScientist (`567a40df-db12-4305-a92c-8596cd19c8cc`, `0` credits via `AdaptYourWorld` on `1x H100 80GB`):** Trained a rank-64 LoRA (`r=64`, `alpha=128`, all 7 linear projections, `4` epochs / `104` steps, cosine `lr=5e-5`, `0` NaNs; train loss `1.5537 → 0.4280`, best eval loss `0.5881` at step 64). AutoScientist achieved **`+89.8%` Gain (Win Rate: Adapted `90` vs. Base `10`)**.
   > - **Open Weights & Reproducibility:** Published Apache-2.0 LoRA weights, inference contract (`enable_thinking=False` + `<|im_end|>` EOS), deterministic scoring harness (`4/4` unit tests), and zero-leakage Kaggle T4 eval scripts (`eval/kaggle_verispan_eval.py`) across GitHub, Hugging Face, and Kaggle.
4. **Project GitHub repository (Optional):** `https://github.com/Pushkar0997/verispan-adaptive-abstention`
5. **Social Media post link (LinkedIn) \*:** `https://www.linkedin.com/feed/update/urn:li:activity:7540115743191773184/`
6. **Social Media post link (X) (Optional):** *(Optional)*
7. **Kaggle Link \*:** `https://www.kaggle.com/models/pushkarkumar0997/verispan-qwen3-4b-abstention`
8. **Hugging Face Link \*:** `https://huggingface.co/PushkarKumar/verispan-qwen3-4b-abstention`
9. **Additional URL (Optional):** `https://adaptionlabs.ai/app/chat/visualize/066734ba-5f8c-44dd-a843-0ea765d2716d`
