# Poster — Byte-Exact Multilingual Tokenization

**Title:** Byte-Exact Reproduction and Controlled Ablations of a 10k Multilingual
Byte-Level BPE Tokenizer
**Author:** [Full name] · **Context:** AIMS Master's application · AI Research
Foundations Multilingual Tokenization Challenge
**Contact:** [Email / GitHub]

---

## 1. The problem in one box

One tokenizer, six languages (**en · fr · ha · sw · yo · am**), a hard
**10,000-token vocabulary**, and **zero tolerance for information loss**.

Score (lower is better):

> mean target fertility (`ha, sw, yo, am`) + 100 × UNK rate
> + English/French guardrail overage (`> 1.15 ×` target mean)
> + 3 × (1 − exact reconstruction)

**Central question:** can the winning tokenizer be reproduced byte-for-byte from
public data, and which design choices actually drive its validation score?

---

## 2. Data at a glance

Public dataset `Similoluwa/african-multilingual-tokenizer-challenge` @ `v1.0.0`:

- **240,000** training rows (**40,000 / language**) → **1,001,250** weighted rows
- **24,000** validation rows (**4,000 / language**)
- Training characters per language: English 5.43M, French 5.69M, Hausa 5.25M,
  Swahili 4.38M, Yoruba 4.63M, Amharic 4.08M
- Unique training characters: English 608, French 954, Hausa 738, Swahili 901,
  Yoruba 1,473, Amharic 1,585
- Mean characters/word: 5.09 (Amharic) to 6.30 (Swahili)

*Takeaway:* a shared byte alphabet covers every script losslessly; the language
weights decide where the fixed token budget is spent.

---

## 3. Method under test

| Component | Submitted choice |
|---|---|
| Model | Byte-level BPE, vocab 10,000 (256 bytes + 9,744 merges), `min_frequency=5` |
| Pre-tokenizer | `ByteLevel(add_prefix_space=False, use_regex=False)` — **raw pieces**, merges may cross word boundaries |
| Losslessness | Full byte alphabet, ByteLevel decoder, no normalizer / specials / UNK |
| Language weights | `en x1`, `fr x1.28125`, `ha x4.25`, `sw x7.5`, `yo x5.5`, `am x5.5` (units `32,41,136,240,176,176 / 32`) |
| Runtime | `tokenizers==0.22.1`, official `competition/` metric untouched |

---

## 4. Reproduction: exact bytes and exact score

Retrained from scratch on CPU in **213.4 s**:

| Check | Result |
|---|---|
| Canonical train JSONL SHA-256 `85140695…cbc4f` | **match** |
| Canonical tokenizer SHA-256 `4043a049…f5ed` (LF) | **match** |
| Vocabulary size | **10,000** |
| Official validation score | **1.9204967724666027** (abs error **0.0**) |
| Reconstruction / unknown tokens | **100% / 0** |
| Adversarial strict round-trips | **0 failures** |
| Official submission validator | **valid** |

Full-validation per-language fertility / UNK:

| en | fr | ha* | sw* | yo* | am* |
|---:|---:|---:|---:|---:|---:|
| 2.0814 / 0 | 2.1731 / 0 | 1.6819 / 0 | 1.7636 / 0 | 1.8636 / 0 | 2.3729 / 0 |

---

## 5. Baselines (same 24,000 validation rows)

| Baseline | Vocab | Score | Reconstruction | Takeaway |
|---|---:|---:|---:|---|
| character-level | 1,008 | 5.681532 | 1.000000 | lossless but expensive |
| word-level | 10,000 | 36.985901 | 0.004083 | low fertility, 99.6% rows fail reconstruction |
| **submitted** | **10,000** | **1.920497** | **1.000000** | lossless and ~3× lower score than char baseline |

---

## 6. Controlled ablations (one factor changed at a time)

| Ablation | Change | Score | Δ vs submitted | Paired 95% CI of Δ |
|---|---|---:|---:|---|
| **submitted** | — | **1.920497** | — | — |
| word boundary | `use_regex=True` | 2.006135 | **+0.085639** | [+0.0824, +0.0892] |
| uniform weights | all languages `x1` | 1.996709 | **+0.076212** | [+0.0745, +0.0780] |
| French weight 1 | `fr x1.28125 → x1.0` | 1.949439 | **+0.028942** | [+0.0134, +0.0434] |
| vocab 5,000 | 10k → 5k | 2.245163 | **+0.324666** | [+0.3223, +0.3271] |
| vocab 2,000 | 10k → 2k | 2.771275 | **+0.850778** | [+0.8461, +0.8555] |

*Paired bootstrap:* 1,000 resamples of validation rows within each language,
seed 2026, official score recomputed per replicate. All Δ intervals exclude 0.

**Why the French weight matters:** lowering French weight to `x1.0` pushes
French fertility to 2.2372 above the budget 2.2064, adding a **0.030859**
guardrail penalty. The submitted recipe keeps French at 2.1731 with only
**+1.61% headroom** — the binding constraint.

**Why raw pieces matter:** `use_regex=True` worsens every language and doubles
local encode/decode time; raw pieces gain `+0.0856` in score.

**Why the 10k budget matters:** every language gets worse at 5k and 2k; the full
vocabulary is used productively.

---

## 7. Uncertainty and honesty

- Validation 95% CI for the submitted score: **[1.910645, 1.929907]**
- Validation 95% CI for character-level: [5.668209, 5.695287]
- Validation 95% CI for word-level: [36.733527, 37.232839]
- Bootstrap covers **validation-row sampling** variability, not training-seed
  variability (the BPE recipe is deterministic).
- Hidden-test score cannot be reproduced locally; the upstream leaderboard
  snapshot of 2026-09-16 lists this entry at **rank 2, score 1.9407** — reported
  separately from the validation measurements.

---

## 8. Reproducible workflow

```bash
python scripts/download_official_data.py
python scripts/build_research_results.py
python scripts/evaluate_baselines.py
python scripts/run_reproduction.py --force
python scripts/run_ablations.py
python scripts/run_bootstrap.py
python -m pytest -q
```

- Code: `src/` (config, data, training, evaluation, analysis, experiments)
- Recipes: `configs/submitted_bpe_raw.yaml` + 5 ablation YAMLs
- Results: `results/*.json` (lightweight, committed); large artifacts ignored
- Notebooks: `notebooks/01…`, `02…`, `03…`
- Full report: `docs/report.md` · Statement: `docs/statement_of_purpose.md`

---

## 9. One-sentence conclusion

A small, open, deterministic byte-level BPE tokenizer can be reproduced
byte-for-byte from public data, and controlled ablations show that its score is
driven by raw-piece pre-tokenization, target-language weighting, a targeted
French guardrail premium, and use of the full 10k vocabulary.
