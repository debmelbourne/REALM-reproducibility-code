# REALM reproducibility code

This repository contains the public code release for the REALM manuscript. It provides reproducibility utilities for the releaseable parts of the workflow and is intended for use with CTU-UHB records or other approved input tables supplied by the user.

The archive is code-only. It does not include clinical data, CTU-UHB records, Australian cohort files, prediction streams, precomputed outputs, trained model weights, calibrators, thresholds, production deployment components, or generated example data.

## Repository contents

```text
REALM_public_release_code_v1.0.0/
  README.md
  LICENSE
  NOTICE.md
  CITATION.cff
  .zenodo.json
  CODE_AVAILABILITY_SCOPE.txt
  DATA_AND_PREDICTIONS_NOT_INCLUDED.txt
  THIRD_PARTY_NOTICES.md
  UPLOAD_FILE_LIST.txt
  requirements.txt
  schemas/
    ctu_column_map_template.json
    feature_table_schema.json
    prediction_table_schema.json
    streaming_risk_schema.json
    patient_alert_schema.json
  scripts/
    01_ctu_extract_clinical_metadata.py
    02_ctu_extract_fhr_timeseries.py
    03_ctu_outcome_mapping.py
    04_ctu_recording_lengths.py
    05_ctu_dropout_signal_quality.py
    06_alert_and_lead_time_rules.py
    07_intervention_impact_model.py
    08_metrics_operating_points.py
    09_overfitting_leakage_checks.py
    10_shapley_feature_importance_reporting.py
    11_base_learner_reference.py
    12_manifest_environment_logger.py
```

## Scope

Included scripts cover:

- extraction of CTU-UHB WFDB header metadata and fetal heart-rate vectors;
- outcome mapping from Apgar, pH, base-excess, and base-deficit fields;
- recording-duration and dropout/signal-quality summaries;
- alert aggregation and lead-time rules from user-supplied risk scores;
- intervention-impact summaries, metrics, leakage checks, and feature-importance reporting;
- a reference complementary base-learner script for approved feature tables;
- reproducibility manifest logging.

Not included:

- patient-level clinical data, CTG traces, derived feature tables, prediction files, or output folders;
- CTU-UHB records or external dataset documentation;
- vendor-specific or hospital-system extraction code;
- production feature extraction, preprocessing, model integration, calibration, threshold optimisation, or deployment components;
- trained model weights, calibrators, thresholds, or production manifests;
- private paths, usernames, emails, credentials, tokens, or restricted clinical information.

The BSD-3-Clause license applies to the code and documentation in this repository. It does not grant rights to third-party datasets, hospital systems, non-public institutional software, or material that is not included in this archive.

## Installation

Recommended Python version: **Python 3.10.4**.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## CTU-UHB workflow

After obtaining the CTU-UHB WFDB `.hea` and `.dat` records from the official source, place them in an approved local folder and run:

```bash
python scripts/01_ctu_extract_clinical_metadata.py \
  --input-dir /path/to/ctu_wfdb_records \
  --output outputs/ctu_clinical_metadata.csv

python scripts/02_ctu_extract_fhr_timeseries.py \
  --input-dir /path/to/ctu_wfdb_records \
  --output outputs/ctu_fhr_timeseries.csv

python scripts/03_ctu_outcome_mapping.py \
  --input outputs/ctu_clinical_metadata.csv \
  --output outputs/ctu_outcome_mapped.csv

python scripts/04_ctu_recording_lengths.py \
  --input outputs/ctu_fhr_timeseries.csv \
  --output-dir outputs

python scripts/05_ctu_dropout_signal_quality.py \
  --input outputs/ctu_fhr_timeseries.csv \
  --output outputs/ctu_dropout_summary.csv
```

Column names can vary across exports and derived spreadsheets. Use each script's `--help` command and the templates in `schemas/` to map local column names.

## Evaluation utilities

The following scripts require approved user-supplied tables. No prediction, feature, or patient-level tables are bundled with the repository.

Metrics and operating points:

```bash
python scripts/08_metrics_operating_points.py \
  --input /path/to/approved_prediction_table.csv \
  --output outputs/metrics_summary.json \
  --y-col y_true \
  --score-col y_score \
  --threshold 0.50
```

Leakage and overfitting checks:

```bash
python scripts/09_overfitting_leakage_checks.py \
  --input /path/to/approved_prediction_table.csv \
  --output outputs/leakage_checks.json \
  --y-col y_true \
  --score-col y_score \
  --group-col patient_id \
  --split-col split
```

Alert aggregation and lead time:

```bash
python scripts/06_alert_and_lead_time_rules.py \
  --input /path/to/approved_streaming_risk_table.csv \
  --threshold 0.50 \
  --output outputs/patient_alerts.csv
```

Intervention-impact summaries:

```bash
python scripts/07_intervention_impact_model.py \
  --input outputs/patient_alerts.csv \
  --output outputs/intervention_impact_summary.csv
```

Feature-importance reporting:

```bash
python scripts/10_shapley_feature_importance_reporting.py \
  --input /path/to/approved_feature_table.csv \
  --output outputs/feature_importance.csv \
  --plot-output outputs/feature_importance.png
```

Reference base-learner script:

```bash
python scripts/11_base_learner_reference.py \
  --input /path/to/approved_feature_table.csv \
  --output outputs/base_learner_reference_predictions.csv \
  --metrics-output outputs/base_learner_reference_metrics.json
```

Reproducibility manifest:

```bash
python scripts/12_manifest_environment_logger.py \
  --out outputs/run_manifest.json \
  --inputs outputs/metrics_summary.json
```

## Spartan HPC example

```bash
module purge
module load foss/2022a
module load Python/3.10.4
python -m venv ~/venvs/realm_public
source ~/venvs/realm_public/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Citation and archiving

This repository includes `CITATION.cff` for GitHub citation display and `.zenodo.json` for Zenodo release metadata. After Zenodo mints a DOI for the GitHub release, use that DOI in the manuscript code-availability statement and, if desired, add it to a later repository release.

## Clinical and data-use note

This software is supplied for research and reproducibility. It is not a clinical device and must not be used for patient-care decisions. Users are responsible for obtaining any external data from official sources and for following the applicable dataset terms, ethics approvals, and institutional governance requirements.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20362078.svg)](https://doi.org/10.5281/zenodo.20362078)
