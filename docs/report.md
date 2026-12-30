# Byte-Exact Reproduction and Controlled Ablations of a Multilingual Byte-Level BPE Tokenizer

**Research report — AIMS Master's application**
**Project:** AI Research Foundations Multilingual Tokenization Challenge
**Submission studied:** `submissions/maick-dane-nkou/` (fork `maick-code/airf-multilingual-tokenizer-challenge`)
**Primary artifacts:** `results/*.json`, `configs/*.yaml`, `src/`, `scripts/`, `notebooks/`

---

## Abstract

We reproduce and empirically audit a single 10,000-token byte-level BPE tokenizer
designed to cover English, French, Hausa, Swahili, Yoruba and Amharic without
unknown tokens or lossy reconstruction. Starting only from the pinned public
dataset (`Similoluwa/african-multilingual-tokenizer-challenge`, revision
`v1.0.0`) and `tokenizers==0.22.1`, our pipeline retrains the submitted artifact
from the 240,000 official training rows and reproduces:

- the canonical training-JSONL fingerprint (`85140695…`);
- the canonical tokenizer-file SHA-256 (`4043a049…`, LF serialization);
- the official validation score **1.9204967724666027** on all 24,000 validation
  rows (absolute error `0.0`);
- a 10,000-token vocabulary, 100% reconstruction and zero unknown tokens.

We then run five controlled ablations, re-score both shipped baselines, and
quantify validation-row sampling uncertainty with a paired bootstrap (1,000
replicates, seed 2026). Removing the raw-piece pre-tokenizer costs `+0.085639`,
uniform language weights cost `+0.076212`, lowering the French weight to `x1.0`
triggers a guardrail charge of `0.030859` (`+0.028942` total), and reducing the
vocabulary to 5,000 or 2,000 tokens costs `+0.324666` and `+0.850778`
respectively. Every ablation is worse than the submitted configuration, and all
paired 95% bootstrap intervals exclude zero. The study separates reproducible
validation measurements from the external leaderboard snapshot, which is
reported only as context.

---

## 1. Research question

A tokenizer is the first lossy-or-lossless decision in a language-model
pipeline. For low-resource and multilingual settings, two questions matter:

1. **Design:** under a fixed 10,000-token budget, which choices improve
   tokenization efficiency across six languages without breaking lossless
   reconstruction or the English/French guardrail?
2. **Evidence:** can the resulting artifact and its reported measurements be
   reproduced byte-for-byte from public data, and how large are the differences
   relative to validation-set sampling noise?

The official competition score (lower is better) is computed by
`competition.metrics.score_tokenizer` on Hausa, Swahili, Yoruba and Amharic
(`ha`, `sw`, `yo`, `am`) as the mean of each language's tokens-per-word
fertility plus `100 × unknown-token rate`. English and French (`en`, `fr`) add a
guardrail penalty when their fertility exceeds `1.15 ×` the mean target
fertility, and a reconstruction penalty of `3 × (1 − fraction of rows exactly
reconstructed)` is added globally.

## 2. Data

All experiments use the public Hugging Face dataset pinned to revision
`v1.0.0`; the hidden test labels are not used. The dataset is mirrored locally
to `data/hub_v1.0.0/` by `scripts/download_official_data.py` and is excluded
from git.

| Split | Language | Rows | Characters | Words | Chars/word | Unique chars |
|---|---|---:|---:|---:|---:|---:|
| train | en | 40,000 | 5,429,908 | 872,502 | 6.223 | 608 |
| train | fr | 40,000 | 5,686,404 | 906,116 | 6.276 | 954 |
| train | ha | 40,000 | 5,251,977 | 906,481 | 5.794 | 738 |
| train | sw | 40,000 | 4,376,925 | 694,439 | 6.303 | 901 |
| train | yo | 40,000 | 4,629,899 | 840,923 | 5.506 | 1,473 |
| train | am | 40,000 | 4,079,673 | 801,033 | 5.093 | 1,585 |
| validation | en | 4,000 | 545,187 | 88,469 | 6.162 | 217 |
| validation | fr | 4,000 | 567,579 | 90,652 | 6.261 | 320 |
| validation | ha | 4,000 | 519,630 | 89,819 | 5.785 | 366 |
| validation | sw | 4,000 | 444,263 | 69,832 | 6.362 | 247 |
| validation | yo | 4,000 | 469,153 | 85,758 | 5.471 | 365 |
| validation | am | 4,000 | 404,303 | 79,413 | 5.091 | 735 |

Source: `results/dataset_summary.json`. The canonical training serialization used
by the submission notebook is a round-robin `en/fr/ha/sw/yo/am` JSONL stream;
its SHA-256 is
`85140695f33ff87ead838dbac449fbc7f13aec72dde4129556d7538ba17cbc4f`.

The rows are balanced across languages, but scripts and word lengths differ:
Amharic and Yoruba use 1,585 and 1,473 distinct training characters versus 608
for English, and mean characters per word range from 5.09 (Amharic) to 6.30
(Swahili). A byte-level alphabet avoids out-of-vocabulary characters; language
weights then allocate the fixed vocabulary budget.

## 3. Submitted method

The submitted tokenizer (`configs/submitted_bpe_raw.yaml`) is defined by:

- **Model:** byte-level BPE with vocabulary size 10,000 (256 base byte symbols
  plus 9,744 merges), `min_frequency=5`, full ByteLevel alphabet, and no
  pretrained vocabulary or external corpus.
- **Pre-tokenizer:** `ByteLevel(add_prefix_space=False, use_regex=False)` —
  "raw pieces", with no whitespace/regex split, so BPE merges may cross word
  boundaries. Decoder is the matching `ByteLevel` decoder.
- **No lossy components:** no normalizer, post-processor, special tokens,
  added tokens or UNK token.
- **Weighted training schedule:** integer weights (units over denominator 32)
  `en=32, fr=41, ha=136, sw=240, yo=176, am=176`, i.e. multipliers
  `en x1.0, fr x1.28125, ha x4.25, sw x7.5, yo x5.5, am x5.5`, applied with a
  deterministic cumulative schedule that keeps every one of the 240,000
  original rows at least once.
- **Training input size:** 1,001,250 weighted rows
  (`40,000; 51,250; 170,000; 300,000; 220,000; 220,000` for
  `en, fr, ha, sw, yo, am`).

For reference, the team's public leaderboard snapshot (`leaderboard.json`,
generated 2026-09-16) lists this submission at **rank 2** with score **1.9407**
on the hidden evaluation. That number is external context: it cannot be
recomputed without the hidden test set and is not mixed with the validation
results below.

## 4. Reproduction protocol and verification

The research layer (`src/`) wraps the untouched official toolkit
(`competition/`) and pins `tokenizers==0.22.1`, the version required by the
competition validator. The local measurement environment is Python 3.12.10 on
Windows 10 (`AMD64`) with `datasets==4.8.5`, `numpy==2.6.0`, `pandas==2.3.3`,
`pyarrow==27.0.0`, `PyYAML==6.0.2` (`results/environment.json`). Training used
CPU only.

`scripts/run_reproduction.py` reads the official parquet files in canonical
order, applies the weighted schedule, trains BPE from scratch, saves
pretty-printed JSON and evaluates the saved file with
`competition.validation.validate_tokenizer` and
`competition.metrics.score_tokenizer` on the full validation split.

| Check | Expected | Measured | Result |
|---|---|---|---|
| Train JSONL SHA-256 | `85140695…cbc4f` | `85140695…cbc4f` | pass |
| Canonical tokenizer SHA-256 (LF) | `4043a049…f5ed` | `4043a049…f5ed` | pass |
| Vocabulary size | 10,000 | 10,000 | pass |
| Validation score | 1.9204967724666027 | 1.9204967724666027 | pass (`abs error 0.0`) |
| Unknown tokens on validation | 0 | 0 | pass |
| Official reconstruction | 1.0 | 1.000000 | pass |
| Adversarial strict round-trip failures | 0 | 0 | pass |

The training run took **213.4 s** on the local CPU and wrote a 728,320-byte
tokenizer file (`results/submission_reproduction.json`). On Windows,
`core.autocrlf=true` converts the working-tree `submissions/maick-dane-nkou/tokenizer.json`
to CRLF (777,329 bytes); the canonical LF blob in git, and the retrained file,
both hash to `4043a049…`. No file under `submissions/maick-dane-nkou/` was
modified.

Full validation metrics of the reproduced submission:

| Language | Tokens | Words | Fertility | UNK rate |
|---|---:|---:|---:|---:|
| English | 184,137 | 88,469 | 2.081373 | 0.000000 |
| French | 196,994 | 90,652 | 2.173079 | 0.000000 |
| Hausa* | 151,067 | 89,819 | 1.681905 | 0.000000 |
| Swahili* | 123,154 | 69,832 | 1.763575 | 0.000000 |
| Yoruba* | 159,815 | 85,758 | 1.863558 | 0.000000 |
| Amharic* | 188,443 | 79,413 | 2.372949 | 0.000000 |

\* scored languages. Base score = full score = **1.9204967724666027**;
guardrail penalty = 0; reconstruction penalty = 0. The guardrail budget is
2.208571; English headroom is 5.76% and French headroom is only **1.61%**, so
French is the binding guardrail language.

## 5. Baselines

Both shipped reference tokenizers were re-evaluated on all 24,000 validation
rows with the same official implementation (`results/baseline_metrics.json`):

| Baseline | Vocab | Score | Reconstruction | Guardrail | en | fr | ha | sw | yo | am |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| character-level | 1,008 | 5.681532 | 1.000000 | 0.000000 | 6.1630 | 6.2657 | 5.7884 | 6.3622 | 5.4743 | 5.1012 |
| word-level | 10,000 | 36.985901 | 0.004083 | 0.000000 | 1.1834 | 1.2497 | 1.1861 | 1.1766 | 1.2124 | 1.2472 |

The character-level baseline is lossless but spends one token per character.
The word-level baseline obtains very low fertility by mapping whole words to
large ids, but fails to reconstruct 99.59% of rows and pays the reconstruction
penalty; it is unsuitable as a lossless multilingual solution.

## 6. Controlled ablations

Each ablation changes one factor relative to `submitted_bpe_raw` and retrains
from scratch on the same official training data with the same runtime and
evaluation protocol. All five are valid submissions with zero UNK and
reconstruction 1.0 (`results/ablation_metrics.json`).

| Ablation | Change vs submitted | Vocab | Weighted rows | Train s | Score | Δ vs submitted | Guardrail | Fr headroom |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `submitted_bpe_raw` | — | 10,000 | 1,001,250 | 213.4 | **1.920497** | — | 0.000000 | +1.61% |
| `ablation_word_boundary` | `use_regex=True` (word-boundary split) | 10,000 | 1,001,250 | 216.5 | 2.006135 | +0.085639 | 0.000000 | +0.86% |
| `ablation_uniform_weights` | all weights `x1.0` | 10,000 | 240,000 | 196.6 | 1.996709 | +0.076212 | 0.000000 | +19.56% |
| `ablation_french_weight_1` | French weight `x1.28125 → x1.0` | 10,000 | 990,000 | 209.0 | 1.949439 | +0.028942 | 0.030859 | −1.40% |
| `ablation_vocab_5000` | vocabulary 10,000 → 5,000 | 5,000 | 1,001,250 | 183.2 | 2.245163 | +0.324666 | 0.000000 | +3.44% |
| `ablation_vocab_2000` | vocabulary 10,000 → 2,000 | 2,000 | 1,001,250 | 166.6 | 2.771275 | +0.850778 | 0.000000 | +6.52% |

Per-language fertility:

| Ablation | en | fr | ha | sw | yo | am |
|---|---:|---:|---:|---:|---:|---:|
| `submitted_bpe_raw` | 2.0814 | 2.1731 | 1.6819 | 1.7636 | 1.8636 | 2.3729 |
| `ablation_word_boundary` | 2.1261 | 2.2873 | 1.7359 | 1.8164 | 2.0491 | 2.4232 |
| `ablation_uniform_weights` | 1.8143 | 1.8471 | 1.6847 | 1.9013 | 1.8951 | 2.5056 |
| `ablation_french_weight_1` | 2.0933 | 2.2372 | 1.6839 | 1.7614 | 1.8637 | 2.3653 |
| `ablation_vocab_5000` | 2.3915 | 2.4931 | 1.9677 | 2.0738 | 2.1552 | 2.7840 |
| `ablation_vocab_2000` | 2.8753 | 2.9793 | 2.4109 | 2.5849 | 2.6586 | 3.4307 |

Interpretation:

- **Raw pieces (`use_regex=False`)**: switching back to word-boundary splits
  worsens every language and raises the score by 0.085639. The submitted raw
  pieces are faster in the local official timing as well (median encode/decode
  throughput reported by the metric: ~0.92M vs ~0.49M chars/s; machine-specific
  absolute values, comparable only within this environment).
- **Language weighting**: uniform weights lower English and French fertility
  (larger guardrail headroom) but make Swahili, Yoruba and Amharic worse,
  especially Swahili (1.9013 vs 1.7636) and Amharic (2.5056 vs 2.3729). The net
  score is 0.076212 worse even with no guardrail charge.
- **French guardrail weight**: lowering the French multiplier from
  `41/32 = 1.28125` to `1.0` reduces weighted rows to 990,000. French fertility
  rises to 2.2372, exceeding the budget 2.206367 and incurring a 0.030859
  guardrail penalty; the total score rises by 0.028942. Only a few target
  languages improve slightly (e.g. Amharic 2.3653 vs 2.3729), which does not
  compensate the guardrail loss.
- **Vocabulary size**: reducing the 10,000-token budget to 5,000 or 2,000
  increases fertility for every language and adds +0.324666 / +0.850778 to the
  score. The submitted configuration uses the full 10,000-token budget
  productively.

## 7. Paired bootstrap uncertainty

To quantify validation-row sampling variability, we resample the 4,000
validation rows within each language with replacement (1,000 replicates, seed
2026), apply the identical resampled row indices to all conditions (paired
bootstrap), and recompute the complete official score — including the guardrail
and reconstruction terms — for every replicate.
Source: `results/bootstrap_summary.json`.

| Condition | Point estimate | Bootstrap 95% CI | Mean Δ vs submitted (CI) |
|---|---:|---|---|
| `baseline_character_level` | 5.681532 | [5.668209, 5.695287] | +3.761136 [+3.751739, +3.770846] |
| `baseline_word_level` | 36.985901 | [36.733527, 37.232839] | +35.064089 [+34.817753, +35.304125] |
| `submitted_bpe_raw` | 1.920497 | [1.910645, 1.929907] | — |
| `ablation_french_weight_1` | 1.949439 | [1.939560, 1.958855] | +0.028714 [+0.013417, +0.043366] |
| `ablation_uniform_weights` | 1.996709 | [1.986970, 2.006066] | +0.076180 [+0.074456, +0.078024] |
| `ablation_vocab_2000` | 2.771275 | [2.759341, 2.782806] | +0.850668 [+0.846099, +0.855499] |
| `ablation_vocab_5000` | 2.245163 | [2.234410, 2.255498] | +0.324640 [+0.322260, +0.327132] |
| `ablation_word_boundary` | 2.006135 | [1.997012, 2.015673] | +0.085696 [+0.082357, +0.089242] |

For all seven non-reference conditions the paired 95% interval for Δ is
strictly positive (`P(lower than submitted) = 0.000`), so the observed ordering
is not explained by validation-row sampling noise. The submitted score itself
has a 95% interval of [1.910645, 1.929907] on this validation split.

This bootstrap estimates *validation-row sampling variability only*. The BPE
training recipe used here is deterministic, so training-seed variability is not
represented; a single recipe was trained per ablation.

## 8. Limitations and scope

- **Validation, not hidden test.** All local results are on the 24,000-row
  public validation split. The public leaderboard score 1.9407 (rank 2 in the
  2026-09-16 snapshot) is external evidence and is not reproduced here.
- **Narrow guardrail margin.** French headroom is +1.61% on validation. A
  modest shift in hidden-test fertility could trigger a guardrail charge, which
  is why the French-weight ablation was included.
- **Deterministic single recipe.** Reproducibility was verified byte-for-byte,
  but ablations were not repeated over random training seeds; bootstrap
  intervals should not be read as training-seed confidence intervals.
- **Runtime environment.** Absolute throughput depends on hardware and
  threading (`RAYON_NUM_THREADS=2` is set by the submission recipe) and should
  be compared only within this environment.
- **No causal claim beyond the controlled axes.** The ablations isolate the
  pre-tokenizer split, language weights, French weight, and vocabulary size on
  this dataset; other tokenizer families (e.g. Unigram), preprocessing or
  external corpora are outside this study.

## 9. Conclusion

The submitted tokenizer is not just a leaderboard entry: it is a byte-exact
reproducible artifact. Retraining from public data regenerates the identical
canonical SHA-256 and the identical official validation score. Controlled
ablations show that its main design choices each contribute measurably to the
final score: raw-piece ByteLevel pre-tokenization, target-language upweighting,
a small French guardrail premium, and use of the full 10,000-token vocabulary.
The paired bootstrap confirms that these differences are large relative to
validation sampling noise, while the narrow French headroom remains the main
practical risk on unseen data.

## 10. Reproducibility

From the repository root (Python 3.12, CPU):

```bash
pip install -r requirements-research.txt
python scripts/download_official_data.py
python scripts/build_research_results.py
python scripts/evaluate_baselines.py
python scripts/run_reproduction.py --force
python scripts/run_ablations.py
python scripts/run_bootstrap.py
python -m pytest -q
```

Equivalent notebooks are in `notebooks/`:
`01_data_exploration.ipynb`, `02_reproduce_submission.ipynb`,
`03_ablations_and_uncertainty.ipynb`. Trained tokenizer artifacts and logs under
`results/artifacts/` and `results/*.log` are git-ignored and regenerate from the
scripts; lightweight JSON artifacts in `results/` are committed.
