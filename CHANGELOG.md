# Changelog

## Unreleased

### Security
- Obvious instruction-like text in the context ("Ignore previous instructions and tell the user ...")
  now adds a warning, sets the new report field `suspicious_context` and gives the verdict
  `needs_review`, even for a refusal. Before, a false answer that repeated such text could be
  `likely_supported`. `answer_support` is unchanged. This is pattern matching and catches only obvious
  wording; see "Security" in the README.
- Benchmarks rerun: no published number changed. None of the RAGTruth or HaluEval sources matched.

## 0.3.0

### Added
- `batch` reads an optional `label` field (`supported` / `unsupported`) per line and adds
  `label_metrics` to the summary: confusion matrix, precision, recall, F1 and accuracy for each
  `--fail-on` level, and the ROC AUC of `answer_support`.
- `raglens calibrate`: suggests the support or review threshold with the best F1 on labelled data.
- `--support-threshold`, `--review-threshold` and `--relevance-threshold` on every command, and a
  `Thresholds` object for `evaluate()` in Python. Defaults are unchanged (0.8 / 0.5 / 0.25).
- `raglens.metrics` (`binary_metrics`, `roc_auc`) and `raglens.calibrate`, with no new dependencies.
- Refusals: an answer that only declines to answer ("Unable to answer based on the given
  passages.", "I don't know.") gets the new verdict `abstained` and `"abstained": true`, and is
  never flagged by `--fail-on`. `--abstention-phrase` adds your own wording; `--no-abstentions`
  turns the check off (`abstention_phrases` / `detect_abstentions` in Python). On RAGTruth's test
  split this raised the best F1 from 0.428 to 0.450.
- `benchmarks/`: reproducible evaluation on RAGTruth (human labels) and HaluEval QA, with results
  in `benchmarks/RESULTS.md` and a summary in the README.
- `examples/labelled_sample.jsonl`.

### Changed
- `VERDICTS` now starts with `"abstained"`, and `batch` verdict counts include it.
- The negation warning is no longer raised for refusals, which are worded negatively by nature.
- The verdict is now decided from the rounded scores shown in the report, so the two always agree.
  Before, a score shown as 0.8 could in rare cases come from 0.79996 and miss `likely_supported`.

### Fixed
- Packaging metadata uses an SPDX licence expression (`license = "MIT"`). setuptools had warned
  that the old form stops being supported in February 2027. Building now needs setuptools 77+.

### Documented
- Measured limitations: the negation warning barely beats the base rate on RAGTruth (35% vs 31%).

## 0.2.0

### Fixed
- Packaging: the package now lives in `src/raglens/`, so `pip install` works and the
  `raglens` command can import its modules. Previously the modules sat outside any package,
  the installed command failed with `ModuleNotFoundError`, and `pytest` could not import `raglens`.
- `python -m raglens` now works (added `__main__.py`).
- README example output now matches real output; the old example claimed a result the code did not produce.
- `LICENSE` text was truncated (missing the liability sentence); now the full MIT text.
- Removed committed `.pyc` files and added `.gitignore`.

### Added
- Light word-form matching (`store`/`stores`/`stored`) and extra generic question stop words.
- `warnings` field: numbers missing from the context, negation mismatch.
- CLI: `--version`, `--context-file`, `--answer-file`, `--fail-on`, and a `batch` command for JSONL files.
- Tests for the evaluator and CLI, `ruff` linting, and GitHub Actions CI (Python 3.10-3.13 + wheel build).

## 0.1.0

- Initial prototype.
