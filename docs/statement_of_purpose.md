# Statement of Purpose — AIMS Master's Programme

**Applicant:** [Full name]
**Affiliation / current status:** [University, degree, year]
**Programme:** African Institute for Mathematical Sciences (AIMS) — [Master's programme / centre]
**Date:** [Month Year]

Every language model begins with a decision that is easy to overlook: how text is
turned into tokens. For languages written with Latin diacritics, Ethiopic script
or many distinct characters, that decision determines how much of the language a
model can represent, how many tokens a sentence costs, and whether information is
silently lost. My work on the AI Research Foundations Multilingual Tokenization
Challenge turned this observation into a reproducible research project: I
designed, trained and measured a single lossless tokenizer for English, French,
Hausa, Swahili, Yoruba and Amharic under a fixed 10,000-token vocabulary budget,
and documented every design decision with real measurements.

## Research question and approach

The challenge asks for one tokenizer that serves six languages under a strict
10,000-token budget, with a hidden-test score based on token fertility for the
four target languages (Hausa, Swahili, Yoruba, Amharic) plus penalties for
unknown tokens, English/French guardrail overruns and failed reconstruction. I
framed the work as a controlled empirical study rather than a single submission.

The final tokenizer ([submission](https://github.com/maick-code/airf-multilingual-tokenizer-challenge/tree/main/submissions/maick-dane-nkou))
uses a byte-level BPE with a full 256-symbol byte alphabet, no normaliser and no
unknown token. Two choices matter most. First, the `ByteLevel` pre-tokenizer uses
raw pieces (`use_regex=False`), allowing merges across word boundaries; this
improved the full-validation score on the same weights before any retuning.
Second, training rows are sampled with a deterministic integer language-weight
schedule (English x1, French x1.28125, Hausa x4.25, Swahili x7.5, Yoruba x5.5,
Amharic x5.5), so every one of the 240,000 official training rows is seen at
least once while scarce target-language signal is repeated.

## Reproducibility as a scientific practice

Because the submitted artifact is a JSON file, I treated byte-level
reproducibility as a testable hypothesis. Starting only from the pinned public
dataset (`Similoluwa/african-multilingual-tokenizer-challenge`, revision
`v1.0.0`) and `tokenizers==0.22.1`, I retrained the tokenizer from scratch on a
6-core CPU and verified:

- the canonical training JSONL fingerprint (`85140695...`) and the tokenizer
  file SHA-256 (`4043a049...`) match the submitted artifact exactly;
- the official scoring implementation gives a validation score of **1.920497**
  on all 24,000 validation rows, matching the recorded value to machine
  precision;
- reconstruction is 100% on validation and on adversarial round-trip strings,
  and the submission checker reports a valid tokenizer;
- the same pipeline reproduces the reference baselines: character-level
  **5.681532** and word-level **36.985901**.

I also built a small research package (`src/`, `configs/`, `scripts/`,
`notebooks/`, `results/`) around the official toolkit without modifying it:
YAML experiment configs, deterministic data access, a thin evaluation wrapper
around the organisers' metric, unit tests, and JSON result artifacts. Controlled
ablations isolate the effect of the raw-piece pre-tokenizer, language weighting,
the French guardrail weight and vocabulary size; paired bootstrap resampling
over validation rows quantifies uncertainty. This experience taught me to
distinguish a good leaderboard number from a claim that can be audited: exact
hashes, pinned versions, official scoring code and failed attempts all belong in
the record.

The entry reached **rank 2** on the public leaderboard snapshot (`leaderboard.json`,
generated 2026-09-16) with hidden-test score **1.9407**. I report that as a
snapshot of an external evaluation, separately from my own validation
measurements; the hidden test labels are not available and I do not treat them
as reproducible evidence.

## Why AIMS

[One paragraph on your motivation for AIMS: the mathematical training, the
pan-African community of researchers and the emphasis on applying rigorous
methods to problems that matter for the continent. Connect it explicitly to the
tokenization project and to your broader interest in [statistical machine
learning / optimisation / multilingual NLP / [your area]]. Mention any AIMS
centre, lecturer or course that attracts you.]

## Background and preparation

[Two or three concise paragraphs: your degree, relevant mathematics/stochastic
coursework, programming experience (Python, PyTorch, scientific tooling), any
research or internship experience, and how this tokenizer project fits in. Add
one or two specific courses, grades or projects if relevant. Do not invent
experience.]

## Career goals

[One paragraph: what you want to do after the Master's — e.g. PhD research,
building multilingual NLP systems for African languages, teaching or policy —
and how AIMS would prepare you. Be concrete but flexible.]

## Conclusion

The tokenizer project began as a competition entry and became a lesson in how
much scientific value lies in verification, controlled comparison and honest
reporting. I want to bring that same standard to quantitative problems at AIMS
and to grow into a researcher who works on multilingual AI with mathematical
rigour and an African research community.
