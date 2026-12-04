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
- `robustness-cycle-development-cases.json` and `robustness-cycle-development-freeze.json`: frozen 72-case development set.
- `robustness-cycle-validation-cases.json` and `robustness-cycle-validation-freeze.json`: frozen 36-case validation set.
- `robustness-cycle-initial-development-report.json`: initial 72-case development baseline (27.78% primary accuracy).
- `robustness-cycle-revised-development-report.json`: intermediate development result (87.50% primary accuracy).
- `robustness-cycle-baseline-development.json`: later 100% development snapshot, not the initial baseline.
- `robustness-cycle-baseline-validation.json`: earlier candidate validation snapshot (100% primary, 97.22% exact); not the current candidate's validation.
- `robustness-cycle-second-development-report.json`: tuned candidate development result.
- `robustness-cycle-candidate-validation-report.json`: one-time validation result for that candidate.
- `unseen-robustness-cases.json`, `unseen-robustness-freeze.json`, and `unseen-robustness-report.json`: earlier 60-case robustness challenge and its one-time result.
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

### Earlier unseen robustness challenge (4 December 2026)

The earlier hand-authored 60-case challenge was evaluated once:

- Primary accuracy: 26/60 (43.33%).
- Exact domain-set accuracy: 25/60 (41.67%).
- Unknown/non-engineering controls: 12/12 correctly classified.
- Single-domain cases: 5/24 correct.
- Multi-disciplinary cases: 2/12 correct.
- Contextual cases: 7/12 correct.

The result exposed weak recall on paraphrased engineering tasks, especially
structural, civil, mechanical and fluid formulations. It motivated the
subsequent robustness-cycle development work. This challenge was not an
independent external benchmark, and its result must not be presented as
competition performance.

Dataset SHA-256:
`be585f2c19b27883e95a09d2cc80ded65b3ac590a91182cc816ee1df63c13137`

Report SHA-256:
`b7806cb732a5fbed12aa4d6b2c1a82b26b25c3ff05bf8d4c69c4adb603cbe3b7`

### Robustness cycle (4 December 2026)

This cycle used a new hand-authored 72-case development set and a separate
36-case validation set. The validation set was frozen before the candidate's
first evaluation and was not used for vocabulary tuning.

Initial development baseline (72 cases; `robustness-cycle-initial-development-report.json`):
- Primary accuracy: 20/72 (27.78%).
- Exact domain-set accuracy: 19/72 (26.39%).

Intermediate development candidate (`robustness-cycle-revised-development-report.json`):
- Primary accuracy: 63/72 (87.50%).
- Exact domain-set accuracy: 63/72 (87.50%).

Final tuned candidate development result (72 cases; `robustness-cycle-second-development-report.json`):
- Primary accuracy: 72/72 (100%).
- Exact domain-set accuracy: 72/72 (100%).
- Micro F1: 1.0000.
- Macro F1: 1.0000.

One-time candidate validation result (36 cases):
- Primary accuracy: 28/36 (77.78%).
- Exact domain-set accuracy: 27/36 (75.00%).
- Micro F1: 0.8615.
- Macro F1: 0.8561.
- Category accuracy: contextual 5/6, multi-disciplinary 4/6,
  single-domain 13/18, unknown 6/6.
- Civil and thermodynamics achieved 1.0000 precision and recall.
- Electrical recall was 0.5000; fluid recall was 0.5714.
- Mechanical precision was 0.8333.
- The candidate missed several unfamiliar structural, electrical,
  mechanical and fluid-engineering formulations and made one extra
  mechanical prediction in a heat-pump task.

Candidate classifier SHA-256:
`4cc70238c703455a7ec883150e66c7112af1fd28da6a7634189c238dc2855cd0`

Validation dataset SHA-256:
`07287984d5697013b57c1770791914c4b7bc7821fe59262e357f0a1c4a28f1d6`

Validation report SHA-256:
`8ca4057906747180b63e0d131f3f34a5bf4d9b9fb4d2955a8c87349669673f51`

Interpretation:
- The development result demonstrates fit to the development vocabulary,
  not generalization to unseen wording.
- The validation result is the more relevant estimate of performance on
  this cycle's unseen hand-authored cases.
- The validation set has now been evaluated and must not be used as a
  tuning target. Any further classifier changes require a new, separately
  authored and frozen validation set.
- Both sets are hand-authored; neither constitutes independent external
  benchmarking or independently annotated competition evaluation.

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
