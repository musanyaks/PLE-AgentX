# Engineering Classifier Evaluation

## Purpose

This directory contains a reproducible evaluation framework for the
PLE-AgentX engineering task classifier. Classification identifies likely
engineering disciplines. It is prompt guidance, not a tool-access restriction
or a guarantee that a requested calculation is implemented.

The classifier is keyword-based and requires no model inference.

## Evaluation files

- `evaluate.py`: standard-library evaluation runner.
- `cases.json`: 72-case development benchmark.
- `baseline.json`: original 72-case development baseline.
- `current-development-report.json`: latest development evaluation.
- `holdout-cases.json`: 36-case exposed validation set.
- `current-exposed-validation-report.json`: latest exposed validation evaluation.
- `frozen-challenge-cases.json`: 36-case one-time challenge set created after the candidate was frozen.
- `frozen-challenge-report.json`: one-time evaluation report for the frozen candidate.
- `mechanical-transmission-development-report.json`: 4 December 2026 development evaluation after adding mechanical transmission vocabulary.
- `mechanical-transmission-exposed-validation-report.json`: matching exposed-validation evaluation for that cycle.
- `vocabulary-matrix.md`: vocabulary specification and capability boundaries.
- `final-*`, `post-vocabulary-*`, `updated-baseline.json` and
  `holdout-report.json`: historical evaluation snapshots described below.

The development and exposed validation sets have both been used during
classifier development. Neither is an independent final test set.

## Running the evaluator

Run from the repository root:

Development benchmark:

    uv run python evaluation/classifier/evaluate.py --cases evaluation/classifier/cases.json --json-output evaluation/classifier/current-development-report.json

Exposed validation:

    uv run python evaluation/classifier/evaluate.py --cases evaluation/classifier/holdout-cases.json --json-output evaluation/classifier/current-exposed-validation-report.json

The evaluator uses the current implementation in `agent/classifier.py`.
Use a new output filename when preserving historical reports.

## Metrics

- Primary-domain accuracy.
- Exact multi-label domain-set accuracy.
- Per-domain precision, recall and F1.
- Micro- and macro-averaged metrics.
- Category-level accuracy for single, multi-disciplinary and unknown tasks.
- Primary-domain confusion matrix.
- Confidence diagnostics and individual prediction errors.

## Recorded results

Latest development candidate (72 hand-authored cases):
- Primary-domain accuracy: 100%.
- Exact domain-set accuracy: 100%.
- Micro F1: 1.0000.
- Macro F1: 1.0000.

Latest exposed validation (36 hand-authored cases):
- Primary-domain accuracy: 100%.
- Exact domain-set accuracy: 97.22%.
- Micro F1: 0.9863.
- Macro F1: 0.9849.

Frozen challenge evaluation (36 hand-authored cases; evaluated once after the candidate was frozen):
- Primary-domain accuracy: 97.22% (35/36).
- Exact domain-set accuracy: 97.22% (35/36).
- Multi-disciplinary cases: 6/6 correct.
- Single-domain cases: 23/24 correct.
- Unknown cases: 6/6 correct.
- Mechanical recall: 0.8571; precision: 1.0000.
- The sole error was `CH_MEC01`: a task referring to a `rotating drive shaft` was classified as unknown by the frozen candidate. This limitation was addressed in a later mechanical-transmission vocabulary cycle; the frozen challenge result and its files remain unchanged.
- The classifier SHA-256 was checked before and after evaluation and remained `a2b6ff46fd57281f1067fdd4625f4b9ac9fcaee8ca11a3e3eb6910a3134ecf1a`.

### Mechanical transmission vocabulary cycle (4 December 2026)

- Development: 72/72 primary and exact domain-set matches (100%).
- Exposed validation: 36/36 primary matches (100%); 35/36 exact domain-set matches (97.22%).
- The remaining exposed-validation multi-label omission is `H_MUL06`, which lacks the thermodynamics label; its primary classification remains correct.
- These datasets were already used during development and are regression evidence, not independent validation. The frozen challenge was not rerun.

The development and exposed validation sets were inspected during classifier development. The frozen challenge set was evaluated once after the candidate was frozen; its result was not used to tune that candidate. All three sets are hand-authored, and this process does not establish independent external validation or generalization to unseen competition tasks.

## Confidence interpretation

Confidence is a heuristic based on matched phrase counts. It is not a
calibrated probability or a statistical confidence interval. A score of
0.75 must not be interpreted as a 75% probability of correctness.

## Classifier and solver boundaries

Recognizing an engineering discipline does not guarantee that its requested
calculation is implemented. The agent must independently inspect the task,
available tools and verification coverage. Classification is prompt guidance
only, not a tool-access gate.

## Evaluation limitations and next steps

1. The development and exposed validation cases are hand-authored.
2. Both sets have been used during vocabulary development.
3. The frozen challenge set is a one-time, hand-authored challenge, not an externally sourced or independently annotated test set.
4. No external benchmark or independent annotation study has been completed.
5. Confidence calibration has not been performed.

The frozen challenge result is a measurement of this exact candidate, not a tuning target. Preserve its cases and report unchanged. Any future vocabulary or classifier changes must begin a new development cycle and must not be presented as improving this frozen result.

## Historical report snapshots

Historical JSON reports are retained to preserve the development record:

| Report | Primary accuracy | Exact domain-set accuracy | Interpretation |
|---|---:|---:|---|
| `baseline.json` | 93.06% | 93.06% | Original development baseline |
| `holdout-report.json` | 30.56% | 27.78% | Initial exposed-validation result |
| `post-vocabulary-development.json` | 100% | 100% | Intermediate development snapshot |
| `updated-baseline.json` | 100% | 100% | Later development snapshot |
| `post-vocabulary-exposed-validation.json` | 88.89% | 86.11% | Intermediate exposed-validation snapshot |
| `final-development-candidate.json` | 100% | 100% | Earlier development snapshot |
| `final-exposed-validation.json` | 100% | 97.22% | Earlier exposed-validation snapshot |

The `current-*.json` reports are the authoritative latest reruns for the
current classifier candidate. Historical reports are not interchangeable:
they were produced at different development stages, and their confidence
diagnostics can differ. The word `holdout` in `holdout-cases.json` means
exposed validation here; it does not mean an untouched final test set.
