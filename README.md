# Knee radiographs and MRI-defined bone marrow lesions

Research code for a cross-sectional study using the [Osteoarthritis Initiative (OAI)](https://nda.nih.gov/oai). The analysis asks whether information in screening knee radiographs helps identify tibiofemoral bone marrow lesions on enrollment MRI beyond conventional radiographic grading.

**Research use only.** The repository contains source code, field mappings and synthetic tests. It excludes OAI records, images, derived crops, participant assignments, review decisions, model weights, individual predictions and study output files. The study contains no independent external validation cohort.

## Start with the synthetic tests

Use Python 3.12. Run the following commands in the repository directory. These checks use synthetic inputs and require no NIH account or model weights.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python audit/test_audit.py
python -m unittest discover -s tests -p 'test_pipeline.py' -v
```

For the full suite, use a separate environment with the development dependencies. The lock files record the study environments. Platform-specific packages may require a compatible build. Node.js enables the JavaScript checks.

```sh
python3.12 -m venv .venv-dev
. .venv-dev/bin/activate
python -m pip install -r requirements-dev.lock
python -m unittest discover -s tests -q
```

The optional macOS review app uses Swift and WebKit. With the Apple command line developer tools installed, run `python tests/viewer/check_app.py` to exercise it with synthetic images.

## Outcome definitions

| Outcome | Rule across the ten tibiofemoral MOAKS subregions |
| --- | --- |
| Bone marrow lesion (BML) | At least one size grade of 2 or 3. A negative knee can have smaller lesions. |
| Predominantly noncystic BML | Size grade ≥2 and noncystic fraction grade 3 in the **same** subregion. With no qualifying positive, missing composition in a large lesion leaves the label unknown. |

Some modules use `dominant` or `BME proxy` for the second outcome. This is an MRI composition measure. It cannot establish histologic marrow edema. Matched comparisons require both outcomes to be known. The KL 0–1 analyses are exploratory.

## Where to find the methods

| Stage | Entry points |
| --- | --- |
| Release validation, knee linkage and feasibility | [Reader](oai/reader.py), [cohort assembly](oai/cohort.py), [pipeline](oai/run.py), [outcome audit](audit/audit.py) |
| MRI composition and regional outcomes | [Noncystic grading](oai/noncystic_verify.py), [regional labels](oai/regional_labels.py), [combined labels](oai/combined_labels.py) |
| Radiograph checks and crop extraction | [Film checks](oai/cohort_image_qc.py), [knee crops](oai/crop_cohort.py), [regional crops](oai/regional_crops.py), [review app](viewer/) |
| Participant partitions and conventional predictors | [Nested folds](oai/development_folds.py), [repeated splits](oai/repeat_folds.py), [additional radiographic grades](oai/expanded_data.py) |
| Image models | [Fine-tuning](oai/tune_model.py), [multitask training](oai/multitask.py), [regional models](oai/regional_fit.py), [feature fusion](oai/combined_fit.py) |
| Held-out evaluation | [Paired comparisons](oai/combined_compare.py), [prediction audit](oai/combined_audit.py), [performance](oai/paper_performance.py), [statistics](oai/paper_stats.py) |

Both knees of each participant stay together. Inner folds support model selection. Outer folds supply held-out predictions. Leave-one-site-out evaluation holds out an entire OAI recruitment site. Within-KL AUROC compares positive and negative knees of the same Kellgren–Lawrence grade. Participant-level resampling keeps a person's knees together.

## Working with authorized OAI data

Follow the [input guide](docs/download.md) and keep the study root outside the Git checkout and any synced directory. The code treats screening radiographs and enrollment MRI as distinct encounters. For an authorized study root with the required tables under `data/raw/`, run the following from the repository with the core environment active.

```sh
umask 077
study_root="/path/to/approved/local/study"
python inventory.py "$study_root/data/raw"
python -m oai.run --root "$study_root" --run baseline04
```

Use a fresh run name for each ingestion. The report at `outputs/<run>/feasibility.md` describes pre-image eligibility or missing inputs. Row-level tables remain under `private/<run>/`. Review all outputs for disclosure risk before sharing. Never put participant identifiers, images, signed URLs, secrets or logs in issues or commits.

### Reproduction limits

The analytical modules preserve the study's release checks, cohort counts, fixed stage names and human review requirements. Later stages reference `baseline04` and the original sequence of development runs. They require compatible local archives, quality-control records, splits and fitted checkpoints. Review confirmations apply only to the exact reviewed queue. Do not reuse them for new images or treat study-specific report text as evidence of a new review.

The analysis used ConvNeXt Tiny and includes platform-specific Apple Metal code. The public copy omits manuscript production and local notes, and adapts report wording, documentation paths and the code snapshot list. It cannot recreate the private frozen snapshot from a fresh checkout. The synthetic suite checks program behavior independently of those artifacts.
