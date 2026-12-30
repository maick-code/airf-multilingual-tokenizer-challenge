"""Reproducible research layer for the submitted multilingual tokenizer.

The official competition toolkit lives in :mod:`competition` and
``starter/utils.py``.  This package adds a small, dependency-light layer used
by the AIMS application report, the reproduction scripts and the notebooks:

* YAML experiment configurations (``configs/``);
* deterministic loading of the pinned public dataset (``src.data``);
* training of the submitted BPE tokenizer and controlled ablations
  (``src.tokenizer_training``);
* evaluation with the official competition metric (``src.evaluation``);
* paired bootstrap confidence intervals (``src.analysis``).

Nothing in this package changes the submitted artifact under
``submissions/maick-dane-nkou/``.
"""
