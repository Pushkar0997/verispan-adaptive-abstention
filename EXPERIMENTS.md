# Experiments Ledger

- **Project / Competition:** `HackCulture — Adaptive Intelligence Challenge (by Adaption)`
- **Hard Cutoff (UTC):** `2026-12-19 18:29 UTC` (per live HackCulture Schedule; verify unlocked form after login)
- **Hard Cutoff (IST):** `2026-12-19 23:59 IST`
- **Internal Freeze (8h buffer):** `2026-12-19 15:59 IST` (`2026-12-19 10:29 UTC`)
- **Primary Metric:** `Abstention F1` (higher is better) + `Evidence-Span Token F1` (higher is better) + `False-Confidence Rate` (lower is better)
- **Champion Baseline:** `3945525` (anchored parser) — `Abstention F1 = 0.7718`, `FCR = 0.3150`, `Evidence Grounding = 0.4400`, `Overall Grounded Acc = 0.4775`, `Run-on = 0.0175`
- **Compute Pool:** Local (`7.77 GB` RAM smoke/scoring scripts only) | Remote (`Adaption AutoScientist` for training, `Kaggle GPU` for full model evals)

| ID | Date (UTC) | Commit | Hypothesis | Metric | Delta | Compute | Decision | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EXP-000 | 2026-12-15 18:06 | `1711e6e` | Workspace initialized; zero-leakage SQuAD v2 splits (`1500` train / `400` eval, `title_overlap=0`, `id_overlap=0`, `ctx_overlap=0`) | `N/A` | baseline | local-setup | **SETUP** | `BRIEF.md`, `CONTRACT.md`, `EXPERIMENTS.md`, `AGENT_LOG.md` created |
| EXP-001 | 2026-12-19 02:05 | `3945525` | Unadapted `mistralai/Mistral-7B-Instruct-v0.2` (4-bit NF4, strict system prompt, `max_new_tokens=160`, `do_sample=False`) establishes zero-shot floor | `AbsF1=0.7718 / FCR=0.3150 / Grnd=0.4400 / AnsF1=0.5298 / Acc=0.4775 / RunOn=0.0175` | baseline | kaggle-t4-729.5s | **BASELINE** | Kernel `153198118`; anchored parser fixed 3 mid-text run-on abstentions (raw unanchored: `AbsF1=0.7709, FCR=0.3100, Acc=0.4800`); `P=0.8839, R=0.6850` |
