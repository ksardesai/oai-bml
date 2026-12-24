# OAI inputs and access

Obtain access through the [NIH OAI portal](https://nda.nih.gov/oai) and its [query and download page](https://nda.nih.gov/oai/query-download). Review the applicable data-use terms and institutional requirements before working with records. Keep original archives and matching manuals in approved storage outside Git.

## Native baseline tables

The [reader](../oai/reader.py) checks table names, header fields and versions. The names below identify members of the source archives. ZIP package names may differ across releases. Do not combine different formats of the same read.

| Table | Version | Role |
| --- | --- | --- |
| `kMRI_SQ_MOAKS_BICL00.sas7bdat` | 0.3 | Central baseline MRI size and composition grades |
| `kXR_SQ_BU00.sas7bdat` | 0.9 | Central radiographic grades |
| `AllClinical00.txt` | 0.2.3 | Baseline clinical variables |
| `Enrollees.txt` | 25 | Enrollment characteristics and site |
| `MeasInventory.csv` | 11 | Measurement inventory |
| `Xray00.txt` | 0.2.3 | Screening radiograph metadata |
| `MRI00.txt` | 0.2.4 | Enrollment MRI metadata |

The release maps for [MRI](release_mri.csv), [radiographs](release_xray.csv) and [clinical and inventory data](release_clinical.csv) identify native column names. [Query fields](fields.csv) describe a separate export convention. Check the corresponding manuals before adapting the mappings. See the [central image assessment overview](https://nda.nih.gov/static/docs/ImageAssessmentDataOverview.pdf) and [OAI documentation](https://nda.nih.gov/oai/study_documentation).

## Reproduction notes

1. Keep each source archive intact under the study root in `data/raw/`. The reader also recognizes individual table files for ingestion. Later validation checks specific archive members and their hashes.
2. Run [the pre-image feasibility analysis](../README.md#working-with-authorized-oai-data). Check linkage, repeat readings, dates, discordance and exclusions before image acquisition. A missing or conflicting match requires review.
3. The noncystic grading check requires the original `kMRI_SQ_MOAKS_BICL_Descrip.pdf`, `kMRI_SQ_MOAKS_BICL00_Contents.pdf` and `kMRI_SQ_MOAKS_BICL00_Stats.pdf` from the matching MRI archive in `private/mri_docs/`. Place the corresponding text extractions next to them with the suffix `.pdf.txt`. The additional longitudinal audit uses Poppler's `pdftotext` on PATH.
4. Use the authorized screening radiograph source and confirm exam type, side, linkage, readability, hardware and crop placement locally. An approved crop alone cannot establish eligibility. The optional NDA transfer utility has a separate environment described in `requirements-nda.lock`.
5. Use an approved study root throughout. Some legacy review helpers default to `~/OAI_BML_local`. Check each entry point before use. Keep study files, computed features, local review decisions and checkpoints private.
