# NOVA — Network Observation and Validation with AI

NOVA is an IT 691 capstone project that combines network intrusion
classification with AI-assisted security alert explanations.

The project uses the CICIDS2017 dataset, Decision Tree and Random
Forest classifiers, a structured JSON alert adapter, and a Qwen
consumer powered by Ollama.

## Project Purpose

NOVA is a cybersecurity research prototype designed to identify
suspicious network activity and improve security alert interpretation.
Traditional detection methods can produce false positives, miss
threats, or provide limited context for security investigations.

The project combines machine-learning classifiers with a locally
hosted generative AI model to provide additional context for
classifier-generated security alerts.

## Intended Users

Security analysts, incident response teams, and cybersecurity
researchers.

## Research Objective

NOVA investigates how effectively machine-learning models identify
unusual network traffic and whether AI-assisted explanations provide
useful context beyond classifier results alone.

The prototype supports human decision-making without modifying
original predictions or automatically responding to threats.

The classifier experiments compare two machine-learning approaches.
A traditional non-AI intrusion detection baseline was not independently
evaluated.

## Evaluated Release

The integrated NOVA implementation and supporting documentation
were merged into the main branch through a series of pull requests,
including the final baseline documentation reconciliation in PR #97.

- Evaluated release: `v1.0.0-week12`
- Evaluated commit: `e18cac00f71efe60112cd2a108086df6ef46c865`
- [Evaluated GitHub Release](https://github.com/niranardeo/NOVA/releases/tag/v1.0.0-week12)

Subsequent updates to the main branch include final project
documentation, academic deliverables, and repository maintenance.

The evaluated release remains unchanged to preserve experimental
traceability.

## System Architecture

```text
CICIDS2017 V3 Dataset
        |
        v
Decision Tree / Random Forest
        |
        v
JSON Alert Adapter (Schema 1.1)
        |
        v
Qwen Consumer (Ollama)
        |
        v
Response Validation
        |
        v
Human Analyst Review
```

The classifiers independently predict traffic categories. The alert
adapter transforms non-normal predictions into structured JSON records.

Qwen consumes these alerts to generate advisory explanations based on
the available evidence. Responses undergo automated validation before
being made available for analyst review.

Qwen does not modify classifier predictions or initiate automated
remediation.

## Dataset Files

The full CICIDS2017 dataset and generated train, validation, and test
splits are not included in this repository because of their size.

Original cleaned dataset:

[CICIDS2017 Cleaned and Preprocessed](https://www.kaggle.com/datasets/ericanacletoribeiro/cicids2017-cleaned-and-preprocessed)

Project-specific V2 and V3 datasets:

[NOVA Dataset Files](https://paceuniversity-my.sharepoint.com/:f:/r/personal/kv56727n_pace_edu/Documents/Nova_IT691_Dataset_Version_2_and_3?d=w6b005fdd5ccd4940845187154d6eef45&csf=1&web=1&e=xgkgab)

The V3 dataset uses a 70/15/15 stratified training, validation,
and test split.

The reserved test dataset was not used in the reported classifier
experiments or Qwen integration tests.

Access to project-specific datasets may require authorization.

## Baseline Classification

The V3 classifier experiments use:

- Decision Tree
- Random Forest
- 52 input features
- 7 traffic classes
- Per-class 10% sampling of the official V3 training split
  (176,343 records)
- Random state 42

The Decision Tree uses a maximum depth of 15 and a minimum
leaf size of 10.

The Random Forest uses 50 estimators, maximum depth 15,
minimum leaf size 10, and `n_jobs=1`.

Both classifiers were evaluated on the complete V3 validation
split of 377,880 records.

The saved V3 model artifacts confirm the training configuration.
The committed notebook contains outputs from an earlier dataset
and does not represent the original V3 training execution.

Full training reproducibility has not been independently reverified.

### Preliminary Validation Results

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Accuracy | 99.77% | 99.73% |
| Macro F1-score | 0.92 | 0.91 |
| Bots recall | 0.48 | 0.39 |
| Web Attacks recall | 0.82 | 0.73 |

These are preliminary validation results, not final held-out
test results.

Although both classifiers achieved high overall accuracy,
minority-class performance remains an important limitation.

See [Baseline Experiment Results](docs/baseline_experiment_results.md).

## Standalone CICIDS2017 Baseline Runner

A separate Python baseline runner supports reproducible Decision
Tree and Random Forest experiments and exports classification
metrics, false positives, false negatives, and structured error
cases for later analysis.

This runner documents an earlier cleaned-dataset workflow and
should not be confused with the sampled V3 notebook experiment.

See [Baseline Runner Documentation](docs/cic_baseline_runner.md).

## JSON Alert Adapter

The alert adapter converts classifier predictions into structured
JSON alerts using schema version 1.1.

Each alert includes identifiers, a predicted traffic class,
and approved evidence fields.

The approved evidence fields are:

- Flow Duration
- Total Fwd Packets
- Flow Bytes/s

Ground-truth labels are excluded from the AI interpretation
process.

The adapter preserves classifier predictions and does not
generate explanations itself.

Relevant files:

- `src/alert_adapter.py`
- `tests/test_alert_adapter.py`
- `docs/alert_schema.md`

### Alert Adapter Execution and Validation

The alert adapter is implemented in `src/alert_adapter.py` and
is used by the classifier alert-export workflow.

To inspect the supported export options:

```bash
python scripts/qwen_export_v3_alerts.py --help
```

This command displays supported options and required arguments
without executing the export.

The export workflow accepts trusted saved classifier models
or prediction arrays aligned with the complete V3 validation
dataset.

Expected outputs following successful export:

- `decision_tree_alerts.json`
- `random_forest_alerts.json`
- `export_manifest.json`

Run the adapter unit tests from the repository root:

```bash
python -m unittest discover -s tests -p "test_alert_adapter.py" -v
```

Expected result: 12 tests passed.

The adapter validates identifiers, restricts evidence to approved
network-flow fields, rejects invalid evidence values, and
preserves original classifier predictions.

Atomic file replacement protects existing valid exports from
incomplete writes.

Only trusted model artifacts and authorized datasets should be
used. The reserved test dataset must remain excluded from this
workflow.

Supporting evidence:

- [Baseline Experiment Results](docs/baseline_experiment_results.md)
- [Alert Schema and Sample Structure](docs/alert_schema.md)
- [Alert Adapter Source](src/alert_adapter.py)
- [Alert Adapter Tests](tests/test_alert_adapter.py)
- [Security Testing Evidence](tests/security%20test%20logs)
- [V3 Export and Execution Guide](docs/qwen_testing_guide.md)

## Qwen AI Integration

The Qwen consumer processes JSON alerts and generates
evidence-based explanations using a separately installed
Ollama server.

The recorded integration used `qwen3.5:4b-q4_K_M`.

The consumer uses Python's standard library for its runtime
dependencies. Dataset export and end-to-end workflows require
additional Python packages.

The integration supports alert validation, traceability,
response checking, and abstention.

See:

- [Qwen Integration Guide](docs/qwen_integration.md)
- [Qwen Testing Guide](docs/qwen_testing_guide.md)
- [Qwen V3 Integration Results](docs/qwen_v3_integration_results.md)

### Recorded Integration Results

The team's V3 integration report documents:

- 126,498 classifier-generated validation alerts aligned
  with the source validation dataset
- 20 real V3 alerts processed through the Qwen consumer
- 8 explained responses
- 12 abstained responses
- 0 final rejected responses
- 0 failed responses
- Preserved alert identifiers, predicted classes, and evidence

These results demonstrate the tested integration workflow
and preservation of classifier-generated alert evidence.

Automated response acceptance does not independently establish
explanation accuracy or usefulness.

### Human Explanation Evaluation

A preliminary human evaluation was completed by Kevin Villon
using 20 selected V3 validation alerts, with ten alerts from
each classifier.

Responses were evaluated using the project's human review
rubric and a 0–2 scoring scale.

| Evaluation Criterion | Average Score | Evaluated Responses |
|---|---:|---:|
| Explanation Accuracy | 1.30/2 | 20 |
| Evidence Grounding | 0.80/2 | 20 |
| Uncertainty Handling | 2.00/2 | 20 |
| Consistency | 2.00/2 | 16 |
| Analyst Usefulness | 1.15/2 | 20 |

Consistency was not applicable to four responses.
Alert prioritization was not scored.

The evaluation identified strengths in uncertainty handling
and consistency, alongside limitations in evidence grounding,
explanation accuracy, and analyst usefulness.

Some explanations introduced interpretations that were not
fully supported by the available network-flow measurements.
Additional network evidence would be required to confirm
the underlying activity.

The evaluation was limited to 20 selected alerts and one
human reviewer. These findings do not establish general
explanation reliability or improved classifier detection
performance.

Qwen remains an advisory interpretation component rather
than an independent authority for confirming attacks or
initiating remediation.

Supporting documentation:

- [Completed Human Evaluation](NOVA_Qwen_Review_Kevin.csv)
- [Human Evaluation Rubric](docs/qwen_review_rubric.md)
- [Qwen Evaluation Criteria](docs/qwen_evaluation_criteria.md)

## Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the baseline dependencies:

```bash
python -m pip install -r requirements.txt
```

Install the Qwen development and testing dependencies
when needed:

```bash
python -m pip install -r requirements-qwen-dev.txt
```

For model-loading and end-to-end export requirements, see:

- [Qwen E2E Requirements](requirements-qwen-e2e.txt)
- [Qwen Runtime Requirements](requirements-qwen.txt)

Ollama and the Qwen model must be installed separately for
live inference. Offline tests do not require Ollama.

## Testing

Run the alert adapter tests:

```bash
python -m unittest discover -s tests -p "test_alert_adapter.py" -v
```

Run the Qwen offline test suite:

```bash
python -m pytest -p no:cacheprovider tests/qwen -q
```

The documented integration review on Ubuntu recorded:

- 12 passing alert adapter tests
- 965 passing Qwen offline tests

These results describe the recorded evaluation and do not
substitute for live Ollama inference or human explanation
review.

See [Qwen Testing Guide](docs/qwen_testing_guide.md) for
additional testing and verification procedures.

## Security and Responsible Use

NOVA incorporates security controls intended to preserve
classifier predictions, restrict evidence exposure, and
validate AI-generated responses.

Implemented controls include:

- Structured alert schema validation
- Approved evidence-field allowlisting
- Ground-truth label exclusion
- Invalid and non-finite evidence rejection
- Alert identifiers and traceability validation
- Atomic alert export file replacement
- Prompt-injection defenses and associated security testing
- AI response validation
- Support for model-generated abstention
- Separation of classification and AI interpretation

The evaluated prototype retains residual risks, including
dataset manipulation, upstream data leakage, post-export
modification, prompt injection, and unsupported AI-generated
interpretations.

Dataset profile matching does not provide the same assurance
as enforced cryptographic hash verification.

Serialized model artifacts should only be loaded from trusted
and authorized sources.

NOVA is intended for authorized research and educational use.
It should not be relied upon as an independent authority for
production security decisions or automated incident response.

Supporting security documentation:

- [Security Policy](SECURITY.md)

- [Alert Schema](docs/alert_schema.md)
- [Alert Adapter Tests](tests/test_alert_adapter.py)
- [Security Testing Evidence](tests/security%20test%20logs)
- [Qwen Integration Guide](docs/qwen_integration.md)
- [Qwen Testing Guide](docs/qwen_testing_guide.md)

## V3 Alert Export

The official exporter supports saved prediction arrays or
trusted saved classifier models.

View its options:

```bash
python scripts/qwen_export_v3_alerts.py --help
```

For prediction-array exports, see the usage examples in
the script's help text.

The exporter requires the complete validation dataset
to preserve record alignment and refuses reserved test
dataset filenames.

It produces structured JSON exports and a manifest
containing dataset and prediction information.

## Reproducibility and Limitations

- Large datasets and trained model artifacts are excluded
  from Git.
- The V3 experiments used per-class 10% sampling of the
  official training dataset.
- The complete V3 validation dataset was used for classifier
  evaluation.
- The reserved test split has not been evaluated.
- The complete original V3 training execution was not
  independently reproduced.
- Potential preprocessing leakage requires further review.
- Bots and Web Attacks demonstrated weaker recall.
- Dataset profile matching is not equivalent to enforced
  cryptographic hash verification.
- Human evaluation identified limitations in Qwen's evidence
  grounding and explanation usefulness.
- Human evaluation was limited to 20 selected alerts and
  one reviewer.
- Qwen receives only three of the 52 classifier input
  features and cannot reconstruct the complete classifier
  decision process.
- The recorded live Qwen run used a separate Ollama
  environment, not the Ubuntu review VM.
- NOVA has not been validated for production deployment.

Detailed experimental configurations, testing procedures,
and supporting evidence are maintained in the project
documentation.

## Repository Organization

The repository contains the following primary technical
directories:

| Directory | Purpose |
|---|---|
| `src/` | Application source code and integration components |
| `scripts/` | Execution, export, and verification scripts |
| `tests/` | Automated tests and security testing evidence |
| `docs/` | Technical documentation and experimental results |
| `notebooks/` | Project notebooks |
| `docker/` | Container configuration |
| `docs/evidence/dataset-audit/` | Dataset quality audit screenshots |
| `reports/research/` | Supporting academic research |
| `reports/ai-disclosure/` | AI usage disclosure documents |
| `reports/progress/` | Academic progress reports and historical revisions |
| `project-management/` | Project plans, timelines, and team contributions |

Academic reports, project plans, dataset preparation notebooks,
and human evaluation evidence are also retained as part of the
project's development history.

The evaluated release provides a version-controlled reference
for the implementation and supporting experimental evidence.

## Project Documentation

- [Technical Summary](https://github.com/niranardeo/NOVA/blob/402decdcd66d98578c0787c0ebe83c48f5310665/docs/Team%201%20NOVA%20Technical%20Summary.pdf)
- [Baseline Experiment Results](docs/baseline_experiment_results.md)
- [Baseline Runner Documentation](docs/cic_baseline_runner.md)
- [Alert Schema](docs/alert_schema.md)
- [Qwen Integration](docs/qwen_integration.md)
- [Qwen Testing Guide](docs/qwen_testing_guide.md)
- [Qwen V3 Results](docs/qwen_v3_integration_results.md)
- [Qwen Review Rubric](docs/qwen_review_rubric.md)
- [Qwen Evaluation Criteria](docs/qwen_evaluation_criteria.md)
- [Completed Human Evaluation](NOVA_Qwen_Review_Kevin.csv)
- [Security Testing Evidence](tests/security%20test%20logs)
- [Project Plan and Contributions](https://github.com/niranardeo/NOVA/blob/main/docs/IT%20691%20Fa2026%20Capstone%20TEAM%201%20NOVA_Project_Plan_1214.xlsx)
- [Evaluated Project Release](https://github.com/niranardeo/NOVA/releases/tag/v1.0.0-week12)

## Licensing and Third-Party Materials

NOVA was developed as an academic capstone project at
Pace University.

NOVA's original software and project-owned documentation
are licensed under the [MIT License](LICENSE).

Copyright (c) 2026 NOVA Project Contributors
(Nira Nardeo, Jennifer Silva, Paul Mash, and Kevin Villon).

Third-party datasets, models, libraries, and other external
resources remain subject to their respective licensing
terms and usage restrictions.

Relevant third-party resources include:

- [CICIDS2017 Cleaned and Preprocessed Dataset](https://www.kaggle.com/datasets/ericanacletoribeiro/cicids2017-cleaned-and-preprocessed)
- [Qwen3.5-4B Model](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Ollama](https://ollama.com/)
- [scikit-learn](https://scikit-learn.org/)

Users should review applicable licensing and data-access
requirements before redistributing project materials or
third-party artifacts.

## Project Status

NOVA was developed as an academic cybersecurity research
prototype for the Pace University IT 691 Capstone.

The project completed its documented baseline classifier
experiments, structured JSON alert integration, Qwen
interpretation workflow, automated security testing, and
preliminary human explanation evaluation.

The evaluated implementation is preserved under release
`v1.0.0-week12`.

Future development opportunities include:

- Improved minority-class detection
- Independent reproduction of the complete training workflow
- Evaluation against the reserved test dataset
- Stronger dataset and evidence-integrity controls
- Improved AI explanation grounding
- Expanded human evaluation with additional reviewers
- Evaluation against additional network datasets

NOVA is intended for research, education, and further
development. It is not a production-ready intrusion
detection or automated incident response system.

## Project Team

Pace University — IT 691 Capstone, Fall 2026

- Nira Nardeo
- Jennifer Silva
- Paul Mash
- Kevin Villon

## NOVA Capstone Video Presentation
Link: https://paceuniversity-my.sharepoint.com/:v:/g/personal/kv56727n_pace_edu/IQCifhnJe444Qq0zkvaY7of2AfQyWr5pE3499fePHLu572c?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=keTKta



