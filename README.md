# The African Microbiome Gap

Code and figures accompanying the paper **The African Microbiome Gap: A Missing Foundation for Reliable Clinical AI** (NeurIPS 2026, Africa in AI Affinity Group — *Roots & Reach*).

This repository is the **reviewer release**: analysis code, paper figures, and lightweight summary tables. It does **not** include the manuscript LaTeX sources or the full ENA download cache (tens of GB).

## Table of Contents
- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Figures](#figures)
- [Requirements](#requirements)
- [Reproducing the Archive Survey](#reproducing-the-archive-survey)
- [Reproducing the Clinical-Readiness Funnel](#reproducing-the-clinical-readiness-funnel)
- [HIV Transfer Evaluation](#hiv-transfer-evaluation)
- [16S Processing Pipeline](#16s-processing-pipeline)
- [Raw Results](#raw-results)
- [Getting Help](#getting-help)
- [Citation](#citation)

## Overview

We quantify Africa's share of the public human gut metagenome record, apply a six-gate clinical-readiness funnel to African archive studies, and test whether an HIV serostatus classifier trained on genus-level relative abundance transfers from the United States to Africa.

**Three measurements**

1. **Literature / archive survey** — PubMed screen + ENA `human gut metagenome` (taxon 408170) country and depth tallies.
2. **Clinical-readiness funnel** — six sequential gates from African residence to reusable labelled data.
3. **HIV transfer test** — multi-cohort 16S → genus models; within-US LOSO vs US→Africa transfer.

## Repository Structure

```
AfricanMicrobiomeGap
├── Figures/                 # Paper figures (PNG + PDF)
├── scripts/                 # PubMed, ENA survey, funnel, figure code
├── pipeline/                # Nextflow + DADA2 → Greengenes genus tables
├── hiv_transfer/            # Leave-one-site-out and cross-cohort ML
├── data/                    # Lightweight summary tables (not full ENA cache)
├── RawResults/              # Headline transfer metrics
├── requirements.txt
└── README.md
```

## Figures

### Clinical-readiness funnel

Of 125 African archive studies, only 1 survives all six gates (0.8% retention).

![Clinical-readiness funnel](Figures/funnel.png)

### Selection flow (PubMed ↔ ENA)

![PRISMA-style selection flow](Figures/prisma.png)

### African share of the public gut metagenome record

![ENA archive geography and depth](Figures/ena_archive.png)

### Growth of the public gut metagenome record

![ENA growth over time](Figures/ena_growth.png)

HIV transfer figures will be added after submission.
## Requirements

```sh
# clone this repository, then:
cd AfricanMicrobiomeGap
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Optional (archive re-download and 16S reprocessing):

- Network access to the ENA Portal API
- Nextflow + Docker/Singularity for `pipeline/`
- R with `dada2` for genus tables

## Reproducing the Archive Survey

```sh
# Fetch (or use cached) ENA runs under taxon 408170 and write country tallies
python3 scripts/ena_survey.py

# Headline numbers are summarised in:
#   data/ena_summary.json
#   data/ena_country_counts.csv
#   data/ena_africa_studies.csv
```

The full sample-attribute cache is **not** shipped here. Re-run `scripts/ena_metadata.py` if you need sample-level XML attributes.

## Reproducing the Clinical-Readiness Funnel

```sh
# Rebuild studies.csv, audit trail, funnel macros, and funnel figure
python3 scripts/build_ena_gated_studies.py --figures

# Gate definitions live in scripts/gates.py (single source of truth)
# Summary: data/ENA_GATED_ANALYSIS.md
```

Gate order: (1) African-resident cohort → (2) defined clinical population → (3) drug exposure recorded → (4) clinical outcome recorded → (5) longitudinal pre/post treatment → (6) public data + modelling-adequate metadata.

## HIV Transfer Evaluation

Requires precomputed genus relative-abundance tables (reprocessed V4 DADA2 / Greengenes 13.8, plus published Rocafort/Armstrong tables). Paths are configured inside the evaluation scripts.

```sh
# Final leave-one-site-out + US→Africa / Europe transfer study
python3 hiv_transfer/final_loso_transfer_study.py

# Headline write-up shipped for reviewers:
#   RawResults/FINAL_LOSO.md
```

**Headline AUROC ranges (four model families)**

| Setting | AUROC |
| --- | --- |
| Within US (cross-validation) | 0.79–0.80 |
| Within US (LOSO) | 0.68–0.73 |
| Within Africa (LOSO) | 0.55–0.59 |
| US → Botswana | 0.55–0.57 |
| US → Uganda | 0.20–0.25 |
| Nigeria (all HIV−), fraction called HIV+ | 0.95 |

## 16S Processing Pipeline

Portable per-sample Nextflow workflow: filter/trim → DADA2 ASVs → Greengenes 13.8 taxonomy → genus relative abundance.

```sh
# See pipeline/main.nf and pipeline/bin/dada2_genus.R
```

## Raw Results

| File | Contents |
| --- | --- |
| `RawResults/FINAL_LOSO.md` | LOSO + transfer tables and interpretation |
| `RawResults/summary.json` | Machine-readable headline metrics |
| `RawResults/contrasts.json` | Per-contrast AUROC / score placement |
| `data/ENA_GATED_ANALYSIS.md` | Funnel pass counts and field tallies |
| `data/studies.csv` | Extraction table for African ENA studies |

## Getting Help

Please raise questions through the review system for this submission.

## Citation

If you use this code or figures, please cite the accompanying paper (NeurIPS 2026 Africa in AI Affinity Group). BibTeX will be added on acceptance.
