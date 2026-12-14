# NOVA Security Policy

## 1. Purpose and Scope

NOVA (Network Observation and Validation with AI) is an academic
cybersecurity research prototype developed for the Pace University
IT 691 Capstone, Fall 2026.

The project combines machine-learning classification, structured
JSON alert generation, and AI-assisted alert interpretation.

NOVA is intended for authorized research, education, and
experimental evaluation. It has not been validated for
production security operations.

## 2. Evaluated Version

The documented project evaluation is associated with:

- Release: `v1.0.0-week12`
- Commit: `e18cac00f71efe60112cd2a108086df6ef46c865`

[Evaluated Release](https://github.com/niranardeo/NOVA/releases/tag/v1.0.0-week12)

This release is retained for academic reproducibility and
experimental traceability.

The project does not currently provide a guaranteed security
maintenance schedule or long-term support commitment.

## 3. Security Design Principles

NOVA incorporates the following security design principles:

- Separation of classifier predictions and AI interpretation.
- Restriction of exported evidence to approved network-flow fields.
- Preservation of original classifier predictions.
- Structured validation of alert inputs and AI responses.
- Exclusion of ground-truth labels from AI interpretation.
- Traceability between alerts and validation dataset records.
- Human oversight of AI-generated interpretations.
- No automated incident response or remediation.

AI-generated explanations are advisory and must not be treated
as independently verified security findings.

## 4. Implemented Security Controls

### 4.1 JSON Alert Adapter

The alert adapter implements:

- Schema version 1.1 structured alert generation.
- Supported detector validation.
- Prediction and feature-row count validation.
- Evidence-field allowlisting.
- Rejection of invalid, missing, and non-finite evidence.
- Rejection of ground-truth label columns.
- Required traceability metadata.
- Atomic JSON file replacement following successful serialization.

The approved evidence fields are:

- Flow Duration
- Total Fwd Packets
- Flow Bytes/s

The adapter preserves classifier predictions and does not
generate or modify AI explanations.

### 4.2 AI Interpretation

The Qwen integration incorporates:

- Structured alert input validation.
- Preservation of classifier predictions and alert identifiers.
- Evidence-restricted prompt construction.
- AI response validation.
- Prompt-injection defenses.
- Support for model-generated abstention.
- Empty-alert handling.
- Local model inference through Ollama.

These controls reduce certain risks but do not guarantee that
AI-generated explanations are accurate or fully grounded.

### 4.3 Dataset and Artifact Integrity

The V3 integration workflow includes dataset profile checks,
alert-to-record alignment verification, and recorded file hashes.

Dataset profile matching is not equivalent to enforced
cryptographic hash verification.

Alert identifiers provide traceability but do not independently
establish cryptographic authenticity.

Only trusted and authorized datasets, prediction arrays, and
serialized model artifacts should be used.

Serialized model files may execute code during deserialization.
Do not load model artifacts obtained from untrusted sources.

The V3 exporter supports optional enforcement of an expected
validation dataset SHA-256 hash. Without an expected hash,
dataset identification relies on profile matching.

Individual alert file replacements are atomic, but the complete
three-file export is not a single atomic transaction.
Interrupted exports may leave an inconsistent output set.
Users should verify successful export completion before
consuming generated artifacts.

## 5. Security Testing and Validation

The documented evaluation includes:

- Alert adapter functional and security tests.
- Invalid evidence and metadata rejection tests.
- Ground-truth label exclusion tests.
- Alert tampering and integrity tests.
- Dataset tampering tests.
- Prompt-injection tests.
- AI response validation tests.
- Synthetic input security tests.
- Empty-alert handling tests.
- End-to-end V3 integration verification.

Recorded automated test results include:

- 12 passing alert adapter tests.
- 965 passing Qwen offline tests.
- 11 passing live Qwen integration tests.

The V3 integration evaluation confirmed alignment of 126,498
classifier-generated alerts with their corresponding validation
records.

A bounded evaluation processed 20 selected alerts through the
Qwen consumer, producing 8 explained and 12 abstained responses,
with no final rejected or failed responses.

These results demonstrate the documented testing scope and do
not establish comprehensive security assurance.

Supporting evidence:

- [Alert Adapter Tests](tests/test_alert_adapter.py)
- [Security Testing Logs](tests/security%20test%20logs)
- [Qwen Testing Guide](docs/qwen_testing_guide.md)
- [V3 Integration Results](docs/qwen_v3_integration_results.md)

## 6. Known Limitations and Residual Risks

The evaluated prototype retains the following limitations:

| Risk | Limitation |
|---|---|
| Dataset manipulation | Structurally valid but manipulated input data may pass validation. |
| Dataset provenance | Profile matching does not establish cryptographic dataset identity. |
| Evidence integrity | Exported alerts may be modified after generation. |
| Record traceability | Alert identifiers do not provide cryptographic authentication. |
| Model artifacts | Untrusted serialized models may introduce code-execution risks. |
| Prompt injection | Existing defenses cannot guarantee protection against all adversarial inputs. |
| AI hallucination | Explanations may contain unsupported interpretations despite automated validation. |
| Evidence limitations | Qwen receives only three of the 52 classifier input features. |
| Classification errors | False positives and false negatives remain possible. |
| Minority-class detection | Bots and Web Attacks demonstrated weaker recall. |
| Data leakage | Potential preprocessing and dataset leakage require further investigation. |
| Generalization | The reserved test split and additional datasets have not been evaluated in the reported experiments. |

NOVA should not be relied upon as the sole mechanism for
identifying threats, confirming attacks, or making operational
security decisions.

## 7. Human Oversight

Human review remains necessary when interpreting classifier
predictions and AI-generated explanations.

A preliminary human evaluation of 20 selected alerts identified
strengths in uncertainty handling and consistency, alongside
limitations in evidence grounding and analyst usefulness.

The evaluation involved one reviewer and does not establish
general explanation reliability.

See:

- [Human Evaluation Results](NOVA_Qwen_Review_Kevin.csv)
- [Human Evaluation Rubric](docs/qwen_review_rubric.md)

## 8. Secure and Responsible Use

Users should:

- Operate NOVA only in authorized environments.
- Use trusted datasets and model artifacts.
- Run the application with least-privilege permissions.
- Keep Python, Ollama, and third-party dependencies updated.
- Restrict access to generated alerts and experimental outputs.
- Protect sensitive network information.
- Independently validate AI-generated findings.
- Preserve experimental evidence and relevant execution metadata.
- Avoid exposing local inference services to untrusted networks.

These are recommended operational practices and should not
be interpreted as controls automatically enforced by NOVA.

## 9. Reporting Security Vulnerabilities

Potential security vulnerabilities should be communicated
privately to the repository maintainers.

A vulnerability report should include:

- A description of the suspected vulnerability.
- The affected component and repository version.
- Relevant operating system and software versions.
- Reproduction steps using authorized or synthetic data.
- Expected and observed behavior.
- Potential security impact.
- Suggested mitigation, if available.

Do not include credentials, confidential network information,
personal information, or unauthorized datasets in public reports.

If GitHub private vulnerability reporting is enabled, use that
feature. Otherwise, request a private reporting channel from
the repository maintainers.

Avoid publicly disclosing exploitable vulnerability details
before the maintainers have had an opportunity to investigate.

## 10. Third-Party Dependencies

NOVA relies on external datasets, machine-learning libraries,
and local AI inference components.

Third-party security advisories, licensing requirements,
and usage restrictions remain applicable.

NOVA's original software and project-owned documentation
are licensed under the [MIT License](LICENSE).
Third-party materials remain subject to their respective
licenses and usage restrictions.

## 11. Supporting Documentation

- [Project README](README.md)
- [Alert Schema](docs/alert_schema.md)
- [Baseline Experiment Results](docs/baseline_experiment_results.md)
- [Qwen Integration Guide](docs/qwen_integration.md)
- [Qwen Testing Guide](docs/qwen_testing_guide.md)
- [V3 Integration Results](docs/qwen_v3_integration_results.md)
- [Security Testing Evidence](tests/security%20test%20logs)
- [Evaluated Release](https://github.com/niranardeo/NOVA/releases/tag/v1.0.0-week12)

## 12. Policy Status

This security policy documents the evaluated academic prototype
and recommended responsible-use practices.

It does not constitute a production security certification,
formal compliance assessment, or guarantee of vulnerability-free
operation.

