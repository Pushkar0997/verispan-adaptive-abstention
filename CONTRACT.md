# Engineering & Safety Contract — Adaptive Intelligence Challenge

1. **Zero Out-of-Pocket Spend ($0 / ₹0):** Use only allocated Adaption credits (1,250 credits) and free compute tiers (Kaggle GPU/TPU, GitHub free tier, Hugging Face free tier). Never enable paid billing or upgrades.
2. **Compute & RAM Guardrail:**
   - Local laptop (`7.77 GB` RAM / 2-core i3 Windows) is strictly for `<2 min` smoke tests, data formatting, and deterministic scoring scripts (`python`, never `python3`).
   - Never run local model training or unbounded parallel workers (`n_jobs=2`, `OMP_NUM_THREADS=2`).
   - Run all model training on **Adaption** and full model evaluations on **Kaggle GPU**.
3. **Git Authorship:** All commits solely under **Pushkar Kumar** (`pushkarkumar0997@gmail.com`). Never add `Co-Authored-By:` trailers or any AI/agent attribution.
4. **Evidence-First Integrity:**
   - Every baseline and adapted evaluation run must be logged honestly in `EXPERIMENTS.md` with exact dataset slice, sample count, seed/parameters, and observed output.
   - Never claim an improvement, metric, or passing check without executing it. Report negative or flat results honestly.
5. **Zero-Leakage Evaluation:** Held-out evaluation rows must never be uploaded to Adaption Forge/AutoScientist training splits.
6. **Submission Safety Gate:** Never click final Submit on HackCulture, publish final public releases on Hugging Face/Kaggle, or burn limited submission slots without pausing to present the full package to Pushkar for explicit approval.
