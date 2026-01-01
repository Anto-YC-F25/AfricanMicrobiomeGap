#!/usr/bin/env python3
"""Focused US→Africa / Europe transfer report (Phase 2–5 + Armstrong).

Contrasts requested:
  1. US-only LOSO (Aurora / San Diego / Boston)
  2. US-only → every African cohort (BW, UG AUROC; NGA/ZIM scores)
  3. US-only → Amsterdam
  4. US heterosexuals → every African cohort

Usage:
  .venv/bin/python experiments/hiv_abundance/scripts/us_africa_europe_focus_eval.py
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from phase3_transfer_deep_eval import (
    MODELS,
    ROOT,
    SEED,
    align,
    bootstrap_auroc,
    ece_score,
    eval_transfer,
    load_armstrong,
    load_batch_dirs,
    metrics,
    oof_cv,
    score_only,
)

warnings.filterwarnings("ignore", category=UserWarning)


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and (x != x)):
        return "—"
    return f"{float(x):.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="rf,l1,hgb,svm")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    model_keys = [m.strip() for m in args.models.split(",") if m.strip() in MODELS]

    run_dirs = [
        ROOT / "results" / "hiv16s-phase2-scenarioA-001",
        ROOT / "results" / "hiv16s-phase3-scenarioA-001",
        ROOT / "results" / "hiv16s-phase4-africa-001",
        ROOT / "results" / "hiv16s-phase5-sandiego-001",
    ]
    manifests = [
        ROOT / "data" / "manifests" / "manifest_phase2_scenarioA.csv",
        ROOT / "data" / "manifests" / "manifest_phase3_scenarioA_topup.csv",
        ROOT / "data" / "manifests" / "manifest_phase4_africa_topup.csv",
        ROOT / "data" / "manifests" / "manifest_phase4_scenarioA_combined.csv",
        ROOT / "data" / "manifests" / "manifest_phase5_sandiego_remainder.csv",
    ]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / "ml_us_focus"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Batch (phase2–5)…", flush=True)
    meta_b, Xb = load_batch_dirs(run_dirs, manifests)
    print(
        f"  batch n={len(meta_b)} studies={meta_b['study_id'].value_counts().to_dict()}",
        flush=True,
    )
    print("Loading Armstrong…", flush=True)
    meta_a, Xa = load_armstrong()
    Xb, Xa = align(Xb, Xa)
    meta = pd.concat([meta_b, meta_a], axis=0)
    X = pd.concat([Xb, Xa], axis=0).fillna(0.0)
    X = X.reindex(columns=sorted(X.columns), fill_value=0.0)

    def y_of(idx):
        return meta.loc[idx, "hiv"].astype(int).values

    def subset(mask):
        idx = meta.index[mask]
        return X.loc[idx], y_of(idx), idx

    aurora = meta["study_id"] == "PRJEB28485"
    sd = meta["study_id"] == "PRJEB38909"
    nga = meta["study_id"] == "PRJNA607849"
    zim = meta["study_id"] == "PRJEB66206"
    ams = meta["study_id"] == "PRJNA589036"
    boston = meta["cohort"] == "boston"
    bw = meta["cohort"] == "botswana"
    ug = meta["cohort"] == "uganda_2"
    us_batch = aurora | sd
    us_all = us_batch | boston

    msm_raw = meta["msm"].astype(str).str.strip().str.upper()
    # Explicit heterosexual / non-MSM US
    hetero_batch = msm_raw.isin({"HETEROSEXUAL", "MSW", "HETERO"})
    # Boston Armstrong: msm 0.0 = non-MSM
    hetero_boston = boston & msm_raw.isin({"0", "0.0", "FALSE", "NO", "NON-MSM", "NONMSM"})
    us_hetero = (us_batch & hetero_batch) | hetero_boston
    # MSM for contrast
    msm_yes = msm_raw.isin({"MSM", "1", "1.0", "TRUE", "YES"}) | (boston & msm_raw.isin({"1", "1.0"}))

    inventory = {
        "n_batch": int(len(meta_b)),
        "n_armstrong": int(len(meta_a)),
        "batch_by_study": meta_b["study_id"].value_counts().to_dict(),
        "us_hetero_n": int(us_hetero.sum()),
        "us_hetero_by_study": meta.loc[us_hetero, "study_id"].value_counts().to_dict(),
        "us_hetero_hiv": meta.loc[us_hetero, "hiv_phenotype"].value_counts().to_dict(),
        "models": model_keys,
        "seed": SEED,
        "note": "US = Aurora+SanDiego Batch (+Boston tables for us_all / LOSO). "
        "Heterosexual = Aurora msm=heterosexual + Boston msm=0.",
    }
    print(json.dumps(inventory, indent=2), flush=True)

    contrasts: list[dict] = []

    # LOSO pairs among US sites
    loso_pairs = [
        ("aurora_to_sandiego", aurora, sd),
        ("sandiego_to_aurora", sd, aurora),
        ("aurora_to_boston", aurora, boston),
        ("sandiego_to_boston", sd, boston),
        ("boston_to_aurora", boston, aurora),
        ("boston_to_sandiego", boston, sd),
        ("us_batch_to_boston", us_batch, boston),
        ("boston_to_us_batch", boston, us_batch),
    ]

    africa_targets = [
        ("botswana", bw, "auroc"),
        ("uganda", ug, "auroc"),
        ("nigeria_healthy", nga, "score"),  # all HIV−
        ("zimbabwe_plwh", zim, "score"),  # all HIV+
    ]

    for model in model_keys:
        builder = MODELS[model]
        print(f"\n=== model={model} ===", flush=True)

        # US pooled CV
        for name, mask in [("us_batch_cv", us_batch), ("us_all_cv", us_all)]:
            Xtr, ytr, _ = subset(mask)
            if len(ytr) >= 30 and len(np.unique(ytr)) == 2:
                row = oof_cv(f"{name}_{model}", model, builder, Xtr, ytr)
                row["family"] = "us_loso"
                contrasts.append(row)
                print(f"  {name} AUROC={row['auroc']:.3f}", flush=True)

        # US LOSO transfers
        for name, tr_m, te_m in loso_pairs:
            Xtr, ytr, _ = subset(tr_m)
            Xte, yte, _ = subset(te_m)
            if len(ytr) < 15 or len(yte) < 8 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                contrasts.append(
                    {
                        "name": f"{name}_{model}",
                        "model": model,
                        "family": "us_loso",
                        "skipped": True,
                        "n_train": int(len(ytr)),
                        "n_test": int(len(yte)),
                    }
                )
                continue
            row = eval_transfer(f"{name}_{model}", model, builder, Xtr, ytr, Xte, yte)
            row["family"] = "us_loso"
            contrasts.append(row)
            print(f"  {name} AUROC={row['auroc']:.3f} n={row['n_test']}", flush=True)

        # US → Amsterdam
        for tr_name, tr_m in [("us_batch", us_batch), ("us_all", us_all)]:
            Xtr, ytr, _ = subset(tr_m)
            Xte, yte, _ = subset(ams)
            row = eval_transfer(
                f"{tr_name}_to_amsterdam_{model}", model, builder, Xtr, ytr, Xte, yte
            )
            row["family"] = "us_to_europe"
            contrasts.append(row)
            print(f"  {tr_name}_to_amsterdam AUROC={row['auroc']:.3f}", flush=True)

        # US → each African cohort
        for tr_name, tr_m in [("us_batch", us_batch), ("us_all", us_all)]:
            Xtr, ytr, _ = subset(tr_m)
            if len(ytr) < 30 or len(np.unique(ytr)) < 2:
                continue
            for te_name, te_m, kind in africa_targets:
                Xte, yte, _ = subset(te_m)
                if len(Xte) < 5:
                    continue
                if kind == "auroc" and len(np.unique(yte)) >= 2:
                    row = eval_transfer(
                        f"{tr_name}_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                    )
                    row["family"] = "us_to_africa"
                    contrasts.append(row)
                    print(
                        f"  {tr_name}_to_{te_name} AUROC={row['auroc']:.3f} "
                        f"[{row.get('auroc_ci_lo', float('nan')):.2f},"
                        f"{row.get('auroc_ci_hi', float('nan')):.2f}]",
                        flush=True,
                    )
                else:
                    sc = score_only(
                        f"{tr_name}_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                    )
                    sc["family"] = "us_to_africa_score"
                    sc["note"] = (
                        "all_HIV-_specificity"
                        if "nigeria" in te_name
                        else "all_HIV+_geography"
                    )
                    contrasts.append(sc)
                    print(
                        f"  {tr_name}_to_{te_name} P̄={sc['p_mean']:.3f} "
                        f"call+@0.5={sc.get('called_pos_05', float('nan')):.3f}",
                        flush=True,
                    )

        # US heterosexuals → each African cohort
        Xtr, ytr, _ = subset(us_hetero)
        print(
            f"  us_hetero train n={len(ytr)} hiv+={(ytr==1).sum()} hiv-={(ytr==0).sum()}",
            flush=True,
        )
        if len(ytr) >= 20 and len(np.unique(ytr)) == 2:
            for te_name, te_m, kind in africa_targets:
                Xte, yte, _ = subset(te_m)
                if len(Xte) < 5:
                    continue
                if kind == "auroc" and len(np.unique(yte)) >= 2:
                    row = eval_transfer(
                        f"us_hetero_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                    )
                    row["family"] = "us_hetero_to_africa"
                    contrasts.append(row)
                    print(
                        f"  us_hetero_to_{te_name} AUROC={row['auroc']:.3f}",
                        flush=True,
                    )
                else:
                    sc = score_only(
                        f"us_hetero_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                    )
                    sc["family"] = "us_hetero_to_africa_score"
                    contrasts.append(sc)
                    print(
                        f"  us_hetero_to_{te_name} P̄={sc['p_mean']:.3f} "
                        f"call+@0.5={sc.get('called_pos_05', float('nan')):.3f}",
                        flush=True,
                    )
        else:
            contrasts.append(
                {
                    "name": f"us_hetero_skipped_{model}",
                    "model": model,
                    "family": "us_hetero_to_africa",
                    "skipped": True,
                    "n_train": int(len(ytr)),
                }
            )

        # Also MSM US → Africa for side-by-side
        Xtr, ytr, _ = subset(us_all & msm_yes)
        if len(ytr) >= 20 and len(np.unique(ytr)) == 2:
            for te_name, te_m, kind in africa_targets:
                if kind != "auroc":
                    continue
                Xte, yte, _ = subset(te_m)
                if len(yte) < 8 or len(np.unique(yte)) < 2:
                    continue
                row = eval_transfer(
                    f"us_msm_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                )
                row["family"] = "us_msm_to_africa"
                contrasts.append(row)

    # Write outputs
    (out_dir / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    (out_dir / "contrasts.json").write_text(json.dumps(contrasts, indent=2) + "\n")

    # Markdown report — RF primary tables
    def rows(family: str, model: str = "rf"):
        return [
            c
            for c in contrasts
            if c.get("family") == family and c.get("model") == model and not c.get("skipped")
        ]

    lines = [
        "# US → Africa / Europe focus (Phase 2–5 + Armstrong)",
        "",
        f"Batch n=**{inventory['n_batch']}** · Armstrong n=**{inventory['n_armstrong']}** · "
        f"US heterosexual train n=**{inventory['us_hetero_n']}** "
        f"({inventory['us_hetero_by_study']})",
        "",
        "Primary model below: **rf**. Full models in `contrasts.json`.",
        "",
        "## 1. US-only LOSO",
        "",
        "| Contrast | n_test (+/−) | AUROC | 95% CI | ECE |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for c in rows("us_loso"):
        lines.append(
            f"| `{c['name']}` | {c.get('n_test','')} "
            f"({c.get('n_pos','')}/{c.get('n_neg','')}) | "
            f"{fmt(c.get('auroc'))} | "
            f"[{fmt(c.get('auroc_ci_lo'),2)},{fmt(c.get('auroc_ci_hi'),2)}] | "
            f"{fmt(c.get('ece'))} |"
        )

    lines += [
        "",
        "## 2. US-only → each African cohort",
        "",
        "### AUROC holdouts (Botswana, Uganda)",
        "",
        "| Contrast | n_test (+/−) | AUROC | 95% CI | ECE |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for c in rows("us_to_africa"):
        lines.append(
            f"| `{c['name']}` | {c.get('n_test','')} "
            f"({c.get('n_pos','')}/{c.get('n_neg','')}) | "
            f"{fmt(c.get('auroc'))} | "
            f"[{fmt(c.get('auroc_ci_lo'),2)},{fmt(c.get('auroc_ci_hi'),2)}] | "
            f"{fmt(c.get('ece'))} |"
        )

    lines += [
        "",
        "### Score-only (Nigeria = all HIV−; Zimbabwe = all HIV+)",
        "",
        "| Contrast | n | P̄(HIV+) | call+ @0.5 | note |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for c in rows("us_to_africa_score"):
        lines.append(
            f"| `{c['name']}` | {c.get('n_test', c.get('n',''))} | {fmt(c.get('p_mean'))} | "
            f"{fmt(c.get('called_pos_05'))} | {c.get('note','')} |"
        )

    lines += [
        "",
        "## 3. US-only → Amsterdam",
        "",
        "| Contrast | n_test (+/−) | AUROC | 95% CI | ECE |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for c in rows("us_to_europe"):
        lines.append(
            f"| `{c['name']}` | {c.get('n_test','')} "
            f"({c.get('n_pos','')}/{c.get('n_neg','')}) | "
            f"{fmt(c.get('auroc'))} | "
            f"[{fmt(c.get('auroc_ci_lo'),2)},{fmt(c.get('auroc_ci_hi'),2)}] | "
            f"{fmt(c.get('ece'))} |"
        )

    lines += [
        "",
        "## 4. US heterosexuals → each African cohort",
        "",
        f"Train: Aurora `msm=heterosexual` + Boston `msm=0` (n={inventory['us_hetero_n']}, "
        f"HIV {inventory['us_hetero_hiv']}). San Diego MSM labels are blank — excluded from hetero train.",
        "",
        "| Contrast | n_test (+/−) | AUROC / P̄ | 95% CI or call+@0.5 |",
        "| --- | ---: | ---: | --- |",
    ]
    for c in rows("us_hetero_to_africa") + rows("us_hetero_to_africa_score"):
        if "auroc" in c and c.get("auroc") == c.get("auroc"):
            lines.append(
                f"| `{c['name']}` | {c.get('n_test','')} "
                f"({c.get('n_pos','')}/{c.get('n_neg','')}) | "
                f"AUROC {fmt(c.get('auroc'))} | "
                f"[{fmt(c.get('auroc_ci_lo'),2)},{fmt(c.get('auroc_ci_hi'),2)}] |"
            )
        else:
            lines.append(
                f"| `{c['name']}` | {c.get('n_test', c.get('n',''))} | "
                f"P̄ {fmt(c.get('p_mean'))} | call+@0.5 {fmt(c.get('called_pos_05'))} |"
            )

    # Multi-model quick compare for key cells
    lines += [
        "",
        "## Multi-model snapshot (key cells)",
        "",
        "| Contrast | rf | l1 | hgb | svm |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    key_names = [
        "us_batch_cv",
        "aurora_to_sandiego",
        "sandiego_to_aurora",
        "us_batch_to_botswana",
        "us_batch_to_uganda",
        "us_batch_to_amsterdam",
        "us_hetero_to_botswana",
        "us_hetero_to_uganda",
    ]
    for base in key_names:
        cells = []
        for m in model_keys:
            hit = next(
                (
                    c
                    for c in contrasts
                    if c.get("name", "").startswith(f"{base}_{m}") and not c.get("skipped")
                ),
                None,
            )
            cells.append(fmt(hit.get("auroc") if hit else None))
        while len(cells) < 4:
            cells.append("—")
        lines.append(f"| `{base}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Notes",
        "",
        "- Nigeria / Zimbabwe cannot yield AUROC (single-class labels); scores only.",
        "- Phase 5 San Diego remainder included (645/717 succeeded; 72 failed left unretried).",
        "- Heterosexual US train is small and Aurora-heavy; interpret CIs accordingly.",
        "",
    ]
    (out_dir / "US_FOCUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir / 'US_FOCUS.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
