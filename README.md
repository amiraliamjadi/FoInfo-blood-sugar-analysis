# Blood Sugar Data Analysis in Python

An educational university project for the DIT SS26 Foundation of Informatics
course that simulates and analyzes blood glucose responses after a standardized
meal. It demonstrates reproducible synthetic data generation, validation,
numerical analysis, visualization, reporting, and automated testing. It is
**not a medical device or diagnostic system**.

## Research question

> Can we identify patients with abnormal blood glucose regulation from blood
> glucose measurements taken after a standardized meal?

The default simulated clinic cohort contains 45 adults:

- 27 Healthy
- 12 Prediabetes-like
- 6 Diabetes-like

Each patient fasts for 8–12 hours, consumes the same meal containing 75 g of
carbohydrate, and has glucose measured at 0, 30, 60, and 120 minutes. The
groups overlap intentionally so the classifier is evaluated on a meaningful
rather than perfectly separable dataset.

## Installation

The project requires Python 3.10 or newer. Its runtime dependencies are:

- **pandas** for reading, validating, grouping, and exporting tabular data.
- **NumPy** for reproducible random generation and numerical calculations.
- **Matplotlib** for creating and saving figures.
- **Seaborn** for statistical plot styling and plotting helpers.
- **pytest** is an optional development dependency for automated tests.

SciPy is not required because the current metrics, including trapezoidal AUC,
can be calculated directly with NumPy.

### Option 1: Dev container (recommended)

No project dependencies need to be installed on the host. In VS Code, install
the Dev Containers extension, open this repository, and choose **Dev
Containers: Reopen in Container**. The image installs the package and its test
dependencies during the container build.

Inside the container:

```bash
pytest
blood-sugar run-all
```

### Option 2: Docker without VS Code

Build the same development image and run commands directly through Docker:

```bash
docker build -f .devcontainer/Dockerfile -t blood-sugar-analysis .
docker run --rm -v "$PWD:/workspace" -w /workspace blood-sugar-analysis pytest
docker run --rm -v "$PWD:/workspace" -w /workspace blood-sugar-analysis blood-sugar run-all
```

The bind mount makes generated files available in the local `data` and
`outputs` directories after the container exits.

### Option 3: Local Python installation

If Docker or Dev Containers are unavailable, create an isolated virtual
environment instead of installing into the operating system's global Python.

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

The editable installation provides the `blood-sugar` command and uses the
source files directly. To also install pytest and run the tests:

```bash
python -m pip install -e ".[dev]"
pytest
```

Deactivate the virtual environment afterward with `deactivate`.

## CLI usage

```text
blood-sugar generate [--output PATH] [--seed N]
blood-sugar analyze [--input PATH] [--output-dir PATH]
blood-sugar run-all [--raw-output PATH] [--output-dir PATH] [--seed N]
```

Generation commands also accept `--healthy`, `--prediabetes`, and
`--diabetes` count overrides. Defaults are 27, 12, and 6.

Display general or command-specific help:

```bash
blood-sugar --help
blood-sugar generate --help
```

### Generate a dataset

Generate the default cohort with seed 42:

```bash
blood-sugar generate
```

Choose a different seed and output file:

```bash
blood-sugar generate --seed 2026 --output data/raw/cohort_2026.csv
```

Generate a custom 60-patient cohort:

```bash
blood-sugar generate --healthy 36 --prediabetes 16 --diabetes 8 \
  --output data/raw/custom_cohort.csv
```

### Analyze an existing dataset

```bash
blood-sugar analyze \
  --input data/raw/custom_cohort.csv \
  --output-dir outputs/custom_analysis
```

The input must follow the documented CSV schema. Validation happens before
metrics or reports are generated.

### Generate and analyze in one command

Use the default paths, group distribution, and seed:

```bash
blood-sugar run-all
```

Or customize the complete run:

```bash
blood-sugar run-all \
  --raw-output data/raw/screening_cohort.csv \
  --output-dir outputs/screening_cohort \
  --seed 100 \
  --healthy 30 --prediabetes 10 --diabetes 5
```

### Use the generator from Python

```python
from blood_sugar_analysis import generate_dataset

measurements = generate_dataset(seed=42)
print(measurements.head())
measurements.to_csv("data/raw/my_measurements.csv", index=False)
```

Custom group sizes are supplied as a dictionary:

```python
from blood_sugar_analysis import generate_dataset

measurements = generate_dataset(
    group_counts={
        "Healthy": 30,
        "Prediabetes-like": 10,
        "Diabetes-like": 5,
    },
    seed=100,
)
```

The public analysis functions can also be composed independently:

```python
from blood_sugar_analysis import (
    calculate_patient_metrics,
    classify_responses,
    validate_and_clean,
)

cleaned = validate_and_clean(measurements)
metric_input = cleaned[["patient_id", "time_min", "glucose_mg_dl"]]
metrics = calculate_patient_metrics(metric_input)
classified = classify_responses(metrics)
```

Only measurement columns enter the metric and classification stages, keeping
the hidden simulated group unavailable to the classifier.

## Dataset

The long-format CSV has one row per patient and time point:

| Column | Meaning |
|---|---|
| `patient_id` | Anonymous stable identifier |
| `age_years` | Simulated age |
| `sex` | Simulated biological sex metadata |
| `bmi_kg_m2` | Body mass index |
| `ground_truth_group` | Hidden simulated group, used only after classification |
| `meal_carbohydrates_g` | Standardized meal carbohydrate amount |
| `exercise_minutes_24h` | Exercise in the preceding 24 hours |
| `sleep_hours` | Previous sleep duration |
| `time_min` | Minutes after the meal |
| `glucose_mg_dl` | Simulated glucose measurement |

Validation requires complete time series, unique patient/time pairs,
consistent metadata, finite values, and biologically plausible ranges. Invalid
values fail with a clear error; the software does not silently impute them.

## Analysis design

Per-patient metrics include fasting, peak and time-to-peak glucose, excursion,
absolute and percentage recovery, mean, population standard deviation, total
trapezoidal AUC, and incremental AUC above fasting.

The transparent educational classifier uses fasting and 120-minute values:

- Diabetes-like: fasting at least 126 or 120-minute glucose at least 200 mg/dL.
- Prediabetes-like: otherwise, fasting at least 100 but below 126, or 120-minute glucose at least 140 but below 200 mg/dL.
- Healthy: all remaining responses.

These thresholds are reference-inspired teaching rules. A mixed-meal response
is not a clinical oral glucose tolerance test, and diagnosis requires validated
testing and professional interpretation.

Ground truth is deliberately excluded from the classifier interface. It is
joined afterward to calculate a confusion matrix, accuracy, balanced accuracy,
and per-group precision and recall.

## Running the complete project

From any configured environment, the normal workflow is:

```bash
pytest
blood-sugar run-all
```

Successful execution prints the generated artifact locations:

```text
Analysis complete:
  cleaned_measurements: outputs/cleaned_measurements.csv
  patient_metrics: outputs/patient_metrics.csv
  figures: outputs/figures
  patient_reports: outputs/reports/patients
  overall_report: outputs/reports/overall_report.md
```

With seed 42, the current model produces 45 patients and 180 measurements. A
representative run has a mean fasting glucose of 100.0 mg/dL, mean peak glucose
of 160.7 mg/dL, overall classifier accuracy of 97.8%, and balanced accuracy of
97.2%. These values describe artificial data and can change if the seed or
generation model changes.

Open `outputs/reports/overall_report.md` for the cohort summary, or open a file
under `outputs/reports/patients` for an individual patient report.

## Outputs

`blood-sugar run-all` creates:

- `data/raw/synthetic_measurements.csv`
- `outputs/cleaned_measurements.csv`
- `outputs/patient_metrics.csv`
- Cohort and per-patient PNG figures under `outputs/figures`
- Ground-truth-free patient reports under `outputs/reports/patients`
- `outputs/reports/overall_report.md`

Generated data and outputs are ignored by Git and can always be recreated from
the seed.

## Project structure

```text
.devcontainer/                   Container and VS Code configuration
src/blood_sugar_analysis/
├── schema.py                    Shared columns, groups, times, and disclaimer
├── generator.py                 Reproducible synthetic cohort generation
├── validation.py                Strict CSV validation and canonical sorting
├── analysis.py                  Patient metrics, classification, and flags
├── evaluation.py                Confusion matrix and performance metrics
├── visualization.py             Patient and cohort PNG plots
├── reporting.py                 Patient and overall Markdown reports
├── pipeline.py                  End-to-end workflow orchestration
├── cli.py                       Command-line argument handling
├── __init__.py                  Public Python API
└── __main__.py                  Python module entry point
tests/                           Unit and end-to-end tests
data/raw/                        Reproducible generated CSV input
outputs/                         Generated tables, figures, and reports
```

### Architecture and data flow

The package separates scientific calculations from input/output concerns:

```text
CLI or Python API
       │
       ▼
Synthetic generator ──► raw CSV
       │
       ▼
Strict validation ──► cleaned measurements
       │
       ▼
Metric calculation ──► educational classification
       │                         │
       │                         ▼
       │                 ground-truth evaluation
       ▼                         │
Visualizations ◄─────────────────┘
       │
       ▼
Patient reports + overall report
```

- **Schema and generation:** `schema.py` defines the shared data contract;
  `generator.py` creates measurements that satisfy it.
- **Validation boundary:** `validation.py` checks both generated and external
  CSV files. Downstream modules can assume complete, typed, consistently
  ordered measurements.
- **Analysis boundary:** `analysis.py` receives patient ID, time, and glucose,
  then calculates metrics and predictions without hidden labels.
- **Evaluation boundary:** `evaluation.py` is the only stage that joins
  predictions back to simulated ground truth.
- **Presentation layer:** visualization and reporting consume results without
  changing the underlying measurements.
- **Orchestration layer:** `pipeline.py` connects the modules, while `cli.py`
  translates command-line arguments into pipeline calls.

This separation keeps functions small, testable, and reusable. A future web or
notebook interface could call the same pipeline without rewriting the numerical
analysis.

## Limitations and future work

- The data distributions are designed for a study project and are not fitted
  to clinical patient-level data.
- Four measurements cannot capture continuous glucose dynamics.
- Metadata associations are simulated and cannot support causal conclusions.
- A future version could calibrate generation against an appropriately
  anonymized dataset, model repeat visits, or add interactive/HTML reports.

## Medical disclaimer

All patients and measurements are artificial. Results are for education and
software demonstration only and must not be used for diagnosis, treatment, or
clinical decisions.
