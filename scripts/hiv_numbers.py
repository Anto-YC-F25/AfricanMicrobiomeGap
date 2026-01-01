#!/usr/bin/env python3
"""Emit hiv_numbers.tex from the transfer evaluation JSONs.

Sources (must agree with the figure and the prose):
  - ml_deep_transfer/deep_transfer.json  — full pairwise matrix + controls
  - ml_final_loso/summary.json           — true US / Africa leave-one-site-out
  - ml_final_loso/us_loso_svm.json       — SVM US LOSO (completes four-model set)
  - ml_us_focus/contrasts.json           — MSM / heterosexual US → Africa
  - hiv_transfer Day-3 metrics           — Armstrong Boston MSM strata CVs

    python scripts/hiv_numbers.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEEP = REPO / "experiments" / "hiv_abundance" / "results" / "ml_deep_transfer" / "deep_transfer.json"
FINAL = REPO / "experiments" / "hiv_abundance" / "results" / "ml_final_loso" / "summary.json"
SVM_LOSO = REPO / "experiments" / "hiv_abundance" / "results" / "ml_final_loso" / "us_loso_svm.json"
FOCUS = REPO / "experiments" / "hiv_abundance" / "results" / "ml_us_focus" / "contrasts.json"
DAY3 = REPO / "experiments" / "hiv_transfer" / "results" / "day3_metrics.csv"
LABELS = REPO / "experiments" / "hiv_transfer" / "data" / "labels.csv"
OUT = REPO / "hiv_numbers.tex"

MODELS = ["rf", "l1", "hgb", "svm"]
PRIMARY = "rf"


def fmt(x: float | None, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "--"
    return f"{float(x):.{nd}f}"


def latex_int(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def main() -> int:
    d = json.loads(DEEP.read_text())
    by = {c["name"]: c for c in d["contrasts"] if not c.get("skipped")}
    sm = d["summary"]["by_model"]
    inv = d["inventory"]
    final = json.loads(FINAL.read_text())
    svm_loso = json.loads(SVM_LOSO.read_text()) if SVM_LOSO.exists() else {}
    focus = {c["name"]: c for c in json.loads(FOCUS.read_text()) if not c.get("skipped")}

    def c(name: str) -> dict:
        return by.get(name, {})

    def auroc(name: str) -> float | None:
        return c(name).get("auroc")

    def rng(vals: list[float | None]) -> tuple[float, float]:
        v = [float(x) for x in vals if x is not None and x == x]
        return (min(v), max(v)) if v else (float("nan"), float("nan"))

    COHORTS = ["aurora", "san_diego", "boston", "amsterdam", "botswana", "uganda"]
    US_SET, AF_SET = {"aurora", "san_diego", "boston"}, {"botswana", "uganda"}

    def matrix(model: str) -> dict[tuple[str, str], float]:
        out = {}
        for k, v in by.items():
            if not k.startswith("matrix_") or not k.endswith(f"_{model}"):
                continue
            tr, te = k[len("matrix_") :].rsplit(f"_{model}", 1)[0].split("_to_")
            a = v.get("auroc")
            if isinstance(a, float) and a == a:
                out[(tr, te)] = a
        return out

    def blocks(model: str) -> dict[str, float]:
        cells = matrix(model)

        def mean(pairs):
            vals = [cells[p] for p in pairs if p in cells]
            return sum(vals) / len(vals) if vals else float("nan")

        return {
            "diag": mean([(x, x) for x in COHORTS]),
            "within_us": mean([(a, b) for a in US_SET for b in US_SET if a != b]),
            "cross": mean(
                [
                    (a, b)
                    for a in COHORTS
                    for b in COHORTS
                    if a != b
                    and not (a in US_SET and b in US_SET)
                    and not (a in AF_SET and b in AF_SET)
                ]
            ),
        }

    blk = {m: blocks(m) for m in MODELS}
    diag_rf = [matrix(PRIMARY)[(x, x)] for x in COHORTS if (x, x) in matrix(PRIMARY)]

    # True leave-one-US-site-out means (train on remaining US, test held-out).
    us_loso_means = {
        m: final[m]["us_loso_mean"] for m in ("rf", "l1", "hgb") if m in final
    }
    if svm_loso:
        us_loso_means["svm"] = float(svm_loso["mean"])
    us_loso_lo, us_loso_hi = rng(list(us_loso_means.values()))

    af_loso_means = [final[m]["africa_loso_mean"] for m in ("rf", "l1", "hgb", "svm") if m in final]
    # Africa LOSO only defined for models in final (no svm there); use deep within_africa for svm.
    af_loso_all = list(af_loso_means) + [sm["svm"]["within_africa_mean_auroc"]]
    af_loso_lo, af_loso_hi = rng(af_loso_all)

    rows = list(csv.DictReader(LABELS.open()))

    def share(cohort: str, col: str, value: str) -> float:
        sub = [r for r in rows if r["cohort"] == cohort and r.get(col) not in ("", None)]
        return 100.0 * sum(1 for r in sub if r[col] == value) / len(sub) if sub else float("nan")

    comp = {
        "boston_female": share("boston", "sex", "female"),
        "boston_msm": share("boston", "msm", "1"),
        "botswana_female": share("botswana", "sex", "female"),
        "uganda_female": share("uganda_2", "sex", "female"),
    }

    # Day-3 Armstrong Boston MSM stratum CVs (RF).
    day3 = list(csv.DictReader(DAY3.open())) if DAY3.exists() else []

    def day3_auroc(experiment: str, train: str, test: str, model: str = "random_forest") -> float:
        for r in day3:
            if (
                r.get("experiment") == experiment
                and r.get("train") == train
                and r.get("test") == test
                and r.get("model") == model
            ):
                try:
                    return float(r["auroc"])
                except (KeyError, ValueError):
                    return float("nan")
        return float("nan")

    boston_het_cv = day3_auroc("msm_sensitivity", "boston_heterosexual", "boston_oof")
    boston_msm_cv = day3_auroc("msm_sensitivity", "boston_msm_only", "boston_oof")
    boston_het_bw = day3_auroc("msm_sensitivity", "boston_heterosexual", "botswana")
    boston_het_ug = day3_auroc("msm_sensitivity", "boston_heterosexual", "uganda_2")
    boston_msm_bw = day3_auroc("msm_sensitivity", "boston_msm_only", "botswana")
    boston_msm_ug = day3_auroc("msm_sensitivity", "boston_msm_only", "uganda_2")

    # Multi-study MSM / hetero US train → Africa (RF primary from us_focus).
    hetero_bw = focus.get("us_hetero_to_botswana_rf", {}).get("auroc")
    hetero_ug = focus.get("us_hetero_to_uganda_rf", {}).get("auroc")
    hetero_nga = focus.get("us_hetero_to_nigeria_healthy_rf", {}).get("called_pos_05")
    msm_bw = focus.get("us_msm_to_botswana_rf", {}).get("auroc")
    msm_ug = focus.get("us_msm_to_uganda_rf", {}).get("auroc")

    within_us = [sm[m]["within_us_mean_auroc"] for m in MODELS]
    within_ams = [sm[m]["within_amsterdam_auroc"] for m in MODELS]
    us_eu = [sm[m]["us_to_amsterdam_auroc"] for m in MODELS]
    us_af = [sm[m]["us_to_africa_mean_auroc"] for m in MODELS]
    within_af = [sm[m]["within_africa_mean_auroc"] for m in MODELS]
    eu_us = rng([auroc(f"amsterdam_to_us_batch_{m}") for m in MODELS])

    # Prefer true US LOSO for the US→US block quoted in the results table.
    block_us_lo, block_us_hi = us_loso_lo, us_loso_hi

    lines = [
        "% Generated by scripts/hiv_numbers.py. Do not edit.",
        "% Regenerate with: python scripts/hiv_numbers.py",
        "",
        "% --- cohort inventory ---",
        f"\\newcommand{{\\hivSamples}}{{{latex_int(inv['n_batch'] + inv['n_armstrong'])}}}",
        f"\\newcommand{{\\hivReprocessed}}{{{latex_int(inv['n_batch'])}}}",
        f"\\newcommand{{\\hivTables}}{{{inv['n_armstrong']}}}",
        f"\\newcommand{{\\hivGenera}}{{{inv['n_genera']}}}",
        f"\\newcommand{{\\hivGenusOverlap}}{{{inv['genus_overlap']}}}",
        "\\newcommand{\\hivCohorts}{eight}",
        "\\newcommand{\\hivMatrixCohorts}{six}",
        "\\newcommand{\\hivCountries}{six}",
        f"\\newcommand{{\\hivNUS}}{{{latex_int(c('us_batch_cv_rf').get('n', 0))}}}",
        f"\\newcommand{{\\hivNUSall}}{{{latex_int(c('us_all_cv_rf').get('n', 0))}}}",
        f"\\newcommand{{\\hivNAms}}{{{c('ams_cv_rf').get('n', 0)}}}",
        f"\\newcommand{{\\hivNZim}}{{{c('us_all_to_zimbabwe_plwh_rf').get('n', 0)}}}",
        f"\\newcommand{{\\hivNNga}}{{{c('us_all_to_nigeria_healthy_rf').get('n', 0)}}}",
        "",
        "% --- headline AUROC ranges across the four models ---",
        f"\\newcommand{{\\hivWithinUSlo}}{{{fmt(min(within_us))}}}",
        f"\\newcommand{{\\hivWithinUShi}}{{{fmt(max(within_us))}}}",
        f"\\newcommand{{\\hivUSLosoLo}}{{{fmt(us_loso_lo)}}}",
        f"\\newcommand{{\\hivUSLosoHi}}{{{fmt(us_loso_hi)}}}",
        f"\\newcommand{{\\hivWithinAmsLo}}{{{fmt(min(within_ams))}}}",
        f"\\newcommand{{\\hivWithinAmsHi}}{{{fmt(max(within_ams))}}}",
        f"\\newcommand{{\\hivUSEUlo}}{{{fmt(min(us_eu))}}}",
        f"\\newcommand{{\\hivUSEUhi}}{{{fmt(max(us_eu))}}}",
        f"\\newcommand{{\\hivEUUSlo}}{{{fmt(eu_us[0])}}}",
        f"\\newcommand{{\\hivEUUShi}}{{{fmt(eu_us[1])}}}",
        f"\\newcommand{{\\hivUSAFlo}}{{{fmt(min(us_af))}}}",
        f"\\newcommand{{\\hivUSAFhi}}{{{fmt(max(us_af))}}}",
        f"\\newcommand{{\\hivWithinAFlo}}{{{fmt(min(within_af))}}}",
        f"\\newcommand{{\\hivWithinAFhi}}{{{fmt(max(within_af))}}}",
        f"\\newcommand{{\\hivAfricaLosoLo}}{{{fmt(af_loso_lo)}}}",
        f"\\newcommand{{\\hivAfricaLosoHi}}{{{fmt(af_loso_hi)}}}",
        "",
        "% --- block means / leave-one-site-out ---",
        f"\\newcommand{{\\hivDiagLo}}{{{fmt(min(diag_rf))}}}",
        f"\\newcommand{{\\hivDiagHi}}{{{fmt(max(diag_rf))}}}",
        f"\\newcommand{{\\hivBlockDiagLo}}{{{fmt(min(b['diag'] for b in blk.values()))}}}",
        f"\\newcommand{{\\hivBlockDiagHi}}{{{fmt(max(b['diag'] for b in blk.values()))}}}",
        # US→US row in Table~\ref{tab:hiv}: true leave-one-site-out, not pairwise mean.
        f"\\newcommand{{\\hivBlockUSlo}}{{{fmt(block_us_lo)}}}",
        f"\\newcommand{{\\hivBlockUShi}}{{{fmt(block_us_hi)}}}",
        f"\\newcommand{{\\hivBlockPairUSlo}}{{{fmt(min(b['within_us'] for b in blk.values()))}}}",
        f"\\newcommand{{\\hivBlockPairUShi}}{{{fmt(max(b['within_us'] for b in blk.values()))}}}",
        f"\\newcommand{{\\hivBlockCrossLo}}{{{fmt(min(b['cross'] for b in blk.values()))}}}",
        f"\\newcommand{{\\hivBlockCrossHi}}{{{fmt(max(b['cross'] for b in blk.values()))}}}",
        f"\\newcommand{{\\hivUgandaDiag}}{{{fmt(matrix(PRIMARY).get(('uganda', 'uganda')))}}}",
        f"\\newcommand{{\\hivUgandaToAurora}}{{{fmt(matrix(PRIMARY).get(('uganda', 'aurora')))}}}",
        f"\\newcommand{{\\hivAuroraToUganda}}{{{fmt(matrix(PRIMARY).get(('aurora', 'uganda')))}}}",
        "",
        "% --- primary model (random forest) point estimates ---",
        f"\\newcommand{{\\hivRFwithinUS}}{{{fmt(sm[PRIMARY]['within_us_mean_auroc'])}}}",
        f"\\newcommand{{\\hivRFUSLoso}}{{{fmt(us_loso_means.get('rf'))}}}",
        f"\\newcommand{{\\hivRFwithinAms}}{{{fmt(sm[PRIMARY]['within_amsterdam_auroc'])}}}",
        f"\\newcommand{{\\hivRFusEU}}{{{fmt(sm[PRIMARY]['us_to_amsterdam_auroc'])}}}",
        f"\\newcommand{{\\hivRFusAF}}{{{fmt(sm[PRIMARY]['us_to_africa_mean_auroc'])}}}",
        f"\\newcommand{{\\hivRFusCV}}{{{fmt(auroc('us_batch_cv_rf'))}}}",
        f"\\newcommand{{\\hivRFusAllCV}}{{{fmt(auroc('us_all_cv_rf'))}}}",
        f"\\newcommand{{\\hivRFusBW}}{{{fmt(auroc('us_all_to_botswana_rf'))}}}",
        f"\\newcommand{{\\hivRFusUG}}{{{fmt(auroc('us_all_to_uganda_rf'))}}}",
        "",
        "% --- pipeline control ---",
        f"\\newcommand{{\\hivUSBoston}}{{{fmt(auroc('us_batch_to_boston_rf'))}}}",
        f"\\newcommand{{\\hivUSAmsSamePipe}}{{{fmt(auroc('us_batch_to_amsterdam_rf'))}}}",
        f"\\newcommand{{\\hivBostonUganda}}{{{fmt(auroc('boston_to_uganda_rf'))}}}",
        f"\\newcommand{{\\hivBostonBotswana}}{{{fmt(auroc('boston_to_botswana_rf'))}}}",
        "",
        "% --- Amsterdam risk-group stratification ---",
        f"\\newcommand{{\\hivAmsPooled}}{{{fmt(sm[PRIMARY]['within_amsterdam_auroc'])}}}",
        f"\\newcommand{{\\hivAmsMSM}}{{{fmt(sm[PRIMARY]['ams_msm_cv_auroc'])}}}",
        f"\\newcommand{{\\hivAmsNonMSM}}{{{fmt(sm[PRIMARY]['ams_nonmsm_cv_auroc'])}}}",
        "",
        "% --- MSM sensitivity (US train without MSM; RF) ---",
        f"\\newcommand{{\\hivHeteroToBW}}{{{fmt(hetero_bw)}}}",
        f"\\newcommand{{\\hivHeteroToUG}}{{{fmt(hetero_ug)}}}",
        f"\\newcommand{{\\hivHeteroNgaFP}}{{{fmt(hetero_nga)}}}",
        f"\\newcommand{{\\hivMsmToBW}}{{{fmt(msm_bw)}}}",
        f"\\newcommand{{\\hivMsmToUG}}{{{fmt(msm_ug)}}}",
        f"\\newcommand{{\\hivBostonHetCV}}{{{fmt(boston_het_cv)}}}",
        f"\\newcommand{{\\hivBostonMsmCV}}{{{fmt(boston_msm_cv)}}}",
        f"\\newcommand{{\\hivBostonHetBW}}{{{fmt(boston_het_bw)}}}",
        f"\\newcommand{{\\hivBostonHetUG}}{{{fmt(boston_het_ug)}}}",
        f"\\newcommand{{\\hivBostonMsmBW}}{{{fmt(boston_msm_bw)}}}",
        f"\\newcommand{{\\hivBostonMsmUG}}{{{fmt(boston_msm_ug)}}}",
        "",
        "% --- specificity on single-arm African cohorts ---",
        f"\\newcommand{{\\hivNgaFPus}}{{{fmt(c('us_all_to_nigeria_healthy_rf').get('fp_rate_05'))}}}",
        f"\\newcommand{{\\hivNgaFPams}}{{{fmt(c('amsterdam_to_nigeria_healthy_rf').get('fp_rate_05'))}}}",
        f"\\newcommand{{\\hivZimPosUS}}{{{fmt(c('us_all_to_zimbabwe_plwh_rf').get('fp_rate_05'))}}}",
        "",
        "% --- cohort composition ---",
        f"\\newcommand{{\\hivBostonFemale}}{{{comp['boston_female']:.0f}\\%}}",
        f"\\newcommand{{\\hivBostonMSM}}{{{comp['boston_msm']:.0f}\\%}}",
        f"\\newcommand{{\\hivBotswanaFemale}}{{{comp['botswana_female']:.0f}\\%}}",
        f"\\newcommand{{\\hivUgandaFemale}}{{{comp['uganda_female']:.0f}\\%}}",
        "",
        "% --- calibration ---",
        f"\\newcommand{{\\hivECEwithin}}{{{fmt(c('us_batch_cv_rf').get('ece'))}}}",
        f"\\newcommand{{\\hivECEafrica}}{{{fmt(c('us_all_to_uganda_rf').get('ece'))}}}",
        "",
    ]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    means_s = ", ".join(f"{k}={fmt(v)}" for k, v in us_loso_means.items())
    print(f"US LOSO range {fmt(us_loso_lo)}--{fmt(us_loso_hi)}  ({means_s})")
    print(
        f"US→AF {fmt(min(us_af))}--{fmt(max(us_af))}  "
        f"hetero→UG {fmt(hetero_ug)}  "
        f"ngaFP {fmt(c('us_all_to_nigeria_healthy_rf').get('fp_rate_05'))}→{fmt(hetero_nga)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
