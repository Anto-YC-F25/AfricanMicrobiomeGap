# Data (lightweight reviewer pack)

This folder ships **summary tables and macros only**. It does not include the full ENA run cache or sample-attribute XML dumps.

| File | Description |
| --- | --- |
| `ena_summary.json` | Headline archive counts (Africa share, countries, depth) |
| `ena_country_counts.csv` | Runs / samples / studies by country |
| `ena_africa_studies.csv` | African study list (gate-1 denominator) |
| `studies.csv` | Eleven-field extraction table for the funnel |
| `ena_gated_study_audit.csv` | Per-study gate pass/fail |
| `ENA_GATED_ANALYSIS.md` | Human-readable funnel summary |
| `search_query.txt` | Exact PubMed query string |
| `*_numbers.tex` | LaTeX macros quoted in the paper |

To rebuild from ENA, run `scripts/ena_survey.py` and `scripts/build_ena_gated_studies.py` (requires network and local cache under `data/ena/`).
