# Results folder

This folder stores lightweight, human-readable experiment outputs for the
reproducible research study of the submitted tokenizer
(`submissions/maick-dane-nkou/`).  All numbers come from actual local runs on
the pinned public dataset (`Similoluwa/african-multilingual-tokenizer-challenge`
@ `v1.0.0`) with `tokenizers==0.22.1`; no result is hand-entered.

Large trained tokenizers (`results/artifacts/<experiment>/tokenizer.json`),
training receipts and run logs (`results/*.log`) are ignored by `.gitignore`
and can be regenerated from the official training split.

| File | Produced by | Content |
|---|---|---|
| `dataset_summary.json` | `scripts/build_research_results.py` | Row, character, word and alphabet statistics per split/language; canonical train JSONL fingerprint |
| `environment.json` | `scripts/build_research_results.py` | Python, platform and package versions of the measurement environment |
| `baseline_metrics.json` | `scripts/evaluate_baselines.py` | Official-metric scores of the shipped character-level and word-level baselines on all 24,000 validation rows |
| `submission_reproduction.json` | `scripts/run_reproduction.py` | Retraining receipt, byte-exact SHA-256 check, score check and full validation metrics of the submitted tokenizer |
| `ablation_metrics.json` | `scripts/run_ablations.py` | Five controlled ablations (word boundary, uniform weights, French weight 1.0, vocab 2,000, vocab 5,000) |
| `bootstrap_summary.json` | `scripts/run_bootstrap.py` | Paired bootstrap confidence intervals (1,000 replicates, seed 2026) for all conditions and differences vs. the submission |

Reproduce from the repository root:

```bash
python scripts/download_official_data.py
python scripts/build_research_results.py
python scripts/evaluate_baselines.py
python scripts/run_reproduction.py
python scripts/run_ablations.py
python scripts/run_bootstrap.py
```

The equivalent notebooks are in `notebooks/`.  Results are validation-split
measurements; the hidden test split and the public leaderboard are not
re-created here.  The leaderboard entry (`leaderboard.json`, generated
2026-09-16) is upstream competition data and is left untouched.
