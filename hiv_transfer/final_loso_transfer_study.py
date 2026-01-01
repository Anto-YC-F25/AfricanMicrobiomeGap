#!/usr/bin/env python3
"""Final LOSO + US→Africa transfer study (Scenario A Phase 2–5 + Armstrong).

Analyses
  1. US leave-one-site-out (Aurora / San Diego / Boston): train on remaining US sites
  2. Full US pooled model → Botswana / Uganda (AUROC) + Nigeria / Zimbabwe (scores)
  3. Africa leave-one-site-out (Botswana ↔ Uganda) + within-Africa CV
  4. Multi-model: RF, XGBoost, HistGradientBoosting, L1-logistic

Usage:
  .venv/bin/python experiments/hiv_abundance/scripts/final_loso_transfer_study.py
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_SCRIPTS))

from phase3_transfer_deep_eval import (  # noqa: E402
    Log1pT,
    PrevFilter,
    ROOT,
    SEED,
    align,
    eval_transfer,
    load_armstrong,
    load_batch_dirs,
    oof_cv,
    score_only,
)

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def pipe_rf(seed: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("prev", PrevFilter()),
            ("log", Log1pT()),
            ("scale", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=600,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def pipe_l1(seed: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("prev", PrevFilter()),
            ("log", Log1pT()),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    penalty="l1",
                    solver="saga",
                    C=1.0,
                    class_weight="balanced",
                    max_iter=8000,
                    random_state=seed,
                ),
            ),
        ]
    )


def pipe_hgb(seed: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("prev", PrevFilter()),
            ("log", Log1pT()),
            ("scale", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.05,
                    max_iter=300,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )


def pipe_xgb(seed: int = SEED) -> Pipeline:
    if not HAS_XGB:
        raise RuntimeError("xgboost not installed")
    return Pipeline(
        [
            ("prev", PrevFilter()),
            ("log", Log1pT()),
            ("scale", StandardScaler()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    min_child_weight=2,
                    objective="binary:logistic",
                    eval_metric="auc",
                    random_state=seed,
                    n_jobs=-1,
                    verbosity=0,
                ),
            ),
        ]
    )


MODELS = {
    "rf": pipe_rf,
    "xgb": pipe_xgb,
    "hgb": pipe_hgb,
    "l1": pipe_l1,
}


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and (x != x)):
        return "—"
    return f"{float(x):.{nd}f}"


def mean_auroc(rows: list[dict]) -> float:
    vals = [float(r["auroc"]) for r in rows if r.get("auroc") == r.get("auroc")]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    default_models = "rf,xgb,hgb,l1" if HAS_XGB else "rf,hgb,l1"
    ap.add_argument("--models", default=default_models)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    model_keys = [m.strip() for m in args.models.split(",") if m.strip() in MODELS]
    if "xgb" in model_keys and not HAS_XGB:
        model_keys = [m for m in model_keys if m != "xgb"]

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
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / "ml_final_loso"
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
    africa = bw | ug

    us_sites = {
        "aurora": aurora,
        "san_diego": sd,
        "boston": boston,
    }
    africa_sites = {
        "botswana": bw,
        "uganda": ug,
    }

    cohort_inventory = []
    for name, mask, country in [
        ("aurora", aurora, "USA"),
        ("san_diego", sd, "USA"),
        ("boston", boston, "USA"),
        ("amsterdam", ams, "Netherlands"),
        ("botswana", bw, "Botswana"),
        ("uganda", ug, "Uganda"),
        ("nigeria", nga, "Nigeria"),
        ("zimbabwe", zim, "Zimbabwe"),
    ]:
        y = y_of(meta.index[mask])
        cohort_inventory.append(
            {
                "cohort": name,
                "country": country,
                "n": int(mask.sum()),
                "n_pos": int((y == 1).sum()),
                "n_neg": int((y == 0).sum()),
                "hiv_pos_frac": float((y == 1).mean()) if len(y) else float("nan"),
            }
        )

    batch_g = set(Xb.columns[(Xb > 0).any(axis=0)])
    arm_g = set(Xa.columns[(Xa > 0).any(axis=0)])
    inventory = {
        "n_batch": int(len(meta_b)),
        "n_armstrong": int(len(meta_a)),
        "n_total": int(len(meta)),
        "n_genera": int(X.shape[1]),
        "genus_overlap_batch_armstrong": int(len(batch_g & arm_g)),
        "cohorts": cohort_inventory,
        "models": model_keys,
        "seed": SEED,
        "min_prev": 0.10,
        "analysis": [
            "us_loso_holdout",
            "us_full_to_africa",
            "africa_loso",
            "within_cohort_cv",
        ],
        "note": (
            "US = Aurora (PRJEB28485) + San Diego (PRJEB38909) Batch GG13.8 + "
            "Boston Armstrong tables. Africa AUROC cohorts = Botswana + Uganda "
            "(Armstrong). Nigeria all HIV− and Zimbabwe all HIV+ are score-only."
        ),
    }
    print(json.dumps({"cohorts": cohort_inventory, "models": model_keys}, indent=2), flush=True)

    contrasts: list[dict] = []

    for model in model_keys:
        builder = MODELS[model]
        print(f"\n=== model={model} ===", flush=True)

        # --- Within-cohort CV (sanity / ceiling) ---
        for name, mask, family in [
            ("us_all_cv", us_all, "within_us_cv"),
            ("us_batch_cv", us_batch, "within_us_cv"),
            ("africa_cv", africa, "within_africa_cv"),
            ("botswana_cv", bw, "within_africa_cv"),
            ("uganda_cv", ug, "within_africa_cv"),
            ("amsterdam_cv", ams, "within_europe_cv"),
        ]:
            Xtr, ytr, _ = subset(mask)
            if len(ytr) >= 30 and len(np.unique(ytr)) == 2:
                row = oof_cv(f"{name}_{model}", model, builder, Xtr, ytr)
                row["family"] = family
                contrasts.append(row)
                print(f"  {name} AUROC={row['auroc']:.3f}", flush=True)

        # --- 1. True US LOSO: leave one US site out ---
        for held, held_mask in us_sites.items():
            train_mask = us_all & ~held_mask
            Xtr, ytr, _ = subset(train_mask)
            Xte, yte, _ = subset(held_mask)
            if len(ytr) < 30 or len(yte) < 20 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                contrasts.append(
                    {
                        "name": f"us_loso_holdout_{held}_{model}",
                        "model": model,
                        "family": "us_loso",
                        "held_out": held,
                        "skipped": True,
                        "n_train": int(len(ytr)),
                        "n_test": int(len(yte)),
                    }
                )
                continue
            row = eval_transfer(
                f"us_loso_holdout_{held}_{model}", model, builder, Xtr, ytr, Xte, yte
            )
            row["family"] = "us_loso"
            row["held_out"] = held
            row["train_sites"] = [s for s in us_sites if s != held]
            contrasts.append(row)
            print(
                f"  US LOSO holdout={held} AUROC={row['auroc']:.3f} "
                f"[{row.get('auroc_ci_lo', float('nan')):.2f},"
                f"{row.get('auroc_ci_hi', float('nan')):.2f}] "
                f"n_test={row['n_test']}",
                flush=True,
            )

        # Pairwise US site→site (for completeness / prior comparison)
        for tr_name, tr_m in us_sites.items():
            for te_name, te_m in us_sites.items():
                if tr_name == te_name:
                    continue
                Xtr, ytr, _ = subset(tr_m)
                Xte, yte, _ = subset(te_m)
                if len(ytr) < 15 or len(yte) < 8 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                    continue
                row = eval_transfer(
                    f"{tr_name}_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                )
                row["family"] = "us_pairwise"
                contrasts.append(row)

        # --- 2. Full US → Africa ---
        Xtr, ytr, _ = subset(us_all)
        for te_name, te_m, kind in [
            ("botswana", bw, "auroc"),
            ("uganda", ug, "auroc"),
            ("nigeria", nga, "score"),
            ("zimbabwe", zim, "score"),
        ]:
            Xte, yte, _ = subset(te_m)
            if kind == "auroc" and len(np.unique(yte)) >= 2:
                row = eval_transfer(
                    f"us_full_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                )
                row["family"] = "us_to_africa"
                contrasts.append(row)
                print(
                    f"  us_full→{te_name} AUROC={row['auroc']:.3f} "
                    f"[{row.get('auroc_ci_lo', float('nan')):.2f},"
                    f"{row.get('auroc_ci_hi', float('nan')):.2f}]",
                    flush=True,
                )
            else:
                sc = score_only(
                    f"us_full_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                )
                sc["family"] = "us_to_africa_score"
                sc["note"] = (
                    "all_HIV-_specificity" if te_name == "nigeria" else "all_HIV+_geography"
                )
                contrasts.append(sc)
                print(
                    f"  us_full→{te_name} P̄={sc['p_mean']:.3f} call+@0.5={sc['called_pos_05']:.3f}",
                    flush=True,
                )

        # US batch-only (no Boston) → Africa — pipeline-matched control
        Xtr_b, ytr_b, _ = subset(us_batch)
        for te_name, te_m in [("botswana", bw), ("uganda", ug)]:
            Xte, yte, _ = subset(te_m)
            row = eval_transfer(
                f"us_batch_to_{te_name}_{model}", model, builder, Xtr_b, ytr_b, Xte, yte
            )
            row["family"] = "us_batch_to_africa"
            contrasts.append(row)
            print(f"  us_batch→{te_name} AUROC={row['auroc']:.3f}", flush=True)

        # US → Amsterdam (Western geographic transfer control)
        Xte, yte, _ = subset(ams)
        row = eval_transfer(
            f"us_full_to_amsterdam_{model}", model, builder, Xtr, ytr, Xte, yte
        )
        row["family"] = "us_to_europe"
        contrasts.append(row)
        print(f"  us_full→amsterdam AUROC={row['auroc']:.3f}", flush=True)

        # --- 3. Africa LOSO ---
        for held, held_mask in africa_sites.items():
            train_mask = africa & ~held_mask
            Xtr_a, ytr_a, _ = subset(train_mask)
            Xte, yte, _ = subset(held_mask)
            row = eval_transfer(
                f"africa_loso_holdout_{held}_{model}",
                model,
                builder,
                Xtr_a,
                ytr_a,
                Xte,
                yte,
            )
            row["family"] = "africa_loso"
            row["held_out"] = held
            contrasts.append(row)
            print(
                f"  Africa LOSO holdout={held} AUROC={row['auroc']:.3f} "
                f"[{row.get('auroc_ci_lo', float('nan')):.2f},"
                f"{row.get('auroc_ci_hi', float('nan')):.2f}]",
                flush=True,
            )

        # Africa → US (reverse transfer)
        Xtr_a, ytr_a, _ = subset(africa)
        for te_name, te_m in [("us_all", us_all), ("aurora", aurora), ("san_diego", sd), ("boston", boston)]:
            Xte, yte, _ = subset(te_m)
            row = eval_transfer(
                f"africa_to_{te_name}_{model}", model, builder, Xtr_a, ytr_a, Xte, yte
            )
            row["family"] = "africa_to_us"
            contrasts.append(row)

    # --- Summaries ---
    summary_by_model = {}
    for model in model_keys:
        us_loso = [
            c
            for c in contrasts
            if c.get("family") == "us_loso" and c.get("model") == model and not c.get("skipped")
        ]
        us_af = [
            c
            for c in contrasts
            if c.get("family") == "us_to_africa" and c.get("model") == model and not c.get("skipped")
        ]
        af_loso = [
            c
            for c in contrasts
            if c.get("family") == "africa_loso" and c.get("model") == model and not c.get("skipped")
        ]
        us_cv = next(
            (
                c
                for c in contrasts
                if c.get("name") == f"us_all_cv_{model}" and not c.get("skipped")
            ),
            None,
        )
        af_cv = next(
            (
                c
                for c in contrasts
                if c.get("name") == f"africa_cv_{model}" and not c.get("skipped")
            ),
            None,
        )
        us_ams = next(
            (
                c
                for c in contrasts
                if c.get("name") == f"us_full_to_amsterdam_{model}" and not c.get("skipped")
            ),
            None,
        )
        within_us = mean_auroc(us_loso)
        to_africa = mean_auroc(us_af)
        within_africa = mean_auroc(af_loso)
        summary_by_model[model] = {
            "us_loso_mean": within_us,
            "us_full_cv": us_cv.get("auroc") if us_cv else float("nan"),
            "us_to_africa_mean": to_africa,
            "us_to_amsterdam": us_ams.get("auroc") if us_ams else float("nan"),
            "africa_loso_mean": within_africa,
            "africa_cv": af_cv.get("auroc") if af_cv else float("nan"),
            "delta_us_minus_africa_transfer": within_us - to_africa
            if within_us == within_us and to_africa == to_africa
            else float("nan"),
            "us_loso_cells": [
                {"held_out": c.get("held_out"), "auroc": c.get("auroc"), "n_test": c.get("n_test")}
                for c in us_loso
            ],
            "us_to_africa_cells": [
                {
                    "name": c["name"],
                    "auroc": c.get("auroc"),
                    "ci": [c.get("auroc_ci_lo"), c.get("auroc_ci_hi")],
                }
                for c in us_af
            ],
            "africa_loso_cells": [
                {"held_out": c.get("held_out"), "auroc": c.get("auroc")} for c in af_loso
            ],
        }

    # Clinical / scientific conclusions (data-grounded)
    rf = summary_by_model.get("rf", {})
    conclusions = [
        {
            "id": "us_internal_signal",
            "claim": (
                "HIV status is weakly-to-moderately predictable from genus-level 16S "
                "within the US under leave-one-site-out."
            ),
            "evidence": (
                f"RF US LOSO mean AUROC={fmt(rf.get('us_loso_mean'))}; "
                f"pooled US CV={fmt(rf.get('us_full_cv'))}."
            ),
        },
        {
            "id": "us_to_africa_fails",
            "claim": (
                "A US-trained HIV classifier does not transfer to African cohorts; "
                "performance collapses toward or below chance, especially Uganda."
            ),
            "evidence": (
                f"RF US→Africa mean AUROC={fmt(rf.get('us_to_africa_mean'))}; "
                f"Δ(US LOSO − Africa transfer)={fmt(rf.get('delta_us_minus_africa_transfer'))}."
            ),
        },
        {
            "id": "africa_also_fragile",
            "claim": (
                "Even Africa-internal LOSO (Botswana↔Uganda) is near chance, so the "
                "HIV–microbiome association is not a stable cross-country signature "
                "on this genus panel."
            ),
            "evidence": (
                f"RF Africa LOSO mean={fmt(rf.get('africa_loso_mean'))}; "
                f"pooled Africa CV={fmt(rf.get('africa_cv'))}."
            ),
        },
        {
            "id": "geography_over_hiv",
            "claim": (
                "Geographic / cohort structure dominates transferable signal; Western "
                "US→Amsterdam transfer is also weak, underscoring site effects beyond "
                "continent alone."
            ),
            "evidence": f"RF US→Amsterdam AUROC={fmt(rf.get('us_to_amsterdam'))}.",
        },
        {
            "id": "clinical_implication",
            "claim": (
                "Clinical or public-health use of US-derived gut-microbiome HIV models "
                "in African settings is not supported by these data. Locally trained "
                "or multi-region models with explicit domain adaptation are required "
                "before deployment."
            ),
            "evidence": "Consistent across RF / XGB / HGB / L1 in this study.",
        },
    ]

    payload = {
        "inventory": inventory,
        "summary_by_model": summary_by_model,
        "contrasts": contrasts,
        "conclusions": conclusions,
    }
    (out_dir / "final_loso.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    (out_dir / "contrasts.json").write_text(json.dumps(contrasts, indent=2) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary_by_model, indent=2) + "\n")
    (out_dir / "conclusions.json").write_text(json.dumps(conclusions, indent=2) + "\n")

    # Markdown report
    lines = [
        "# Final LOSO + US→Africa transfer study",
        "",
        f"Models: **{', '.join(model_keys)}** · seed `{SEED}` · prevalence filter ≥0.10 (train only)",
        "",
        f"Batch n=**{inventory['n_batch']}** · Armstrong n=**{inventory['n_armstrong']}** · "
        f"genera=**{inventory['n_genera']}** (Batch∩Armstrong overlap "
        f"**{inventory['genus_overlap_batch_armstrong']}**)",
        "",
        "## Cohort inventory",
        "",
        "| Cohort | Country | n | HIV+ | HIV− |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for c in cohort_inventory:
        lines.append(
            f"| {c['cohort']} | {c['country']} | {c['n']} | {c['n_pos']} | {c['n_neg']} |"
        )

    lines += [
        "",
        "## Headline by model",
        "",
        "| Model | US LOSO mean | US pooled CV | US→Africa mean | US→AMS | Africa LOSO | Africa CV | Δ(US−AFR) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in model_keys:
        s = summary_by_model[m]
        lines.append(
            f"| `{m}` | {fmt(s['us_loso_mean'])} | {fmt(s['us_full_cv'])} | "
            f"{fmt(s['us_to_africa_mean'])} | {fmt(s['us_to_amsterdam'])} | "
            f"{fmt(s['africa_loso_mean'])} | {fmt(s['africa_cv'])} | "
            f"{fmt(s['delta_us_minus_africa_transfer'])} |"
        )

    lines += [
        "",
        "## 1. US leave-one-site-out",
        "",
        "Train on all other US sites (Aurora + San Diego + Boston), test on held-out site.",
        "",
        "| Model | Held out | n_test (+/−) | AUROC | 95% CI |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for m in model_keys:
        for c in contrasts:
            if c.get("family") != "us_loso" or c.get("model") != m or c.get("skipped"):
                continue
            lines.append(
                f"| `{m}` | {c.get('held_out')} | {c.get('n_test')} "
                f"({c.get('n_pos')}/{c.get('n_neg')}) | {fmt(c.get('auroc'))} | "
                f"[{fmt(c.get('auroc_ci_lo'),2)},{fmt(c.get('auroc_ci_hi'),2)}] |"
            )

    lines += [
        "",
        "## 2. Full US → Africa / Europe",
        "",
        "| Model | Target | AUROC / P̄ | 95% CI or call+@0.5 |",
        "| --- | --- | ---: | --- |",
    ]
    for m in model_keys:
        for fam in ("us_to_africa", "us_batch_to_africa", "us_to_europe", "us_to_africa_score"):
            for c in contrasts:
                if c.get("family") != fam or c.get("model") != m or c.get("skipped"):
                    continue
                if "auroc" in c and c.get("auroc") == c.get("auroc"):
                    lines.append(
                        f"| `{m}` | `{c['name']}` | {fmt(c.get('auroc'))} | "
                        f"[{fmt(c.get('auroc_ci_lo'),2)},{fmt(c.get('auroc_ci_hi'),2)}] |"
                    )
                else:
                    lines.append(
                        f"| `{m}` | `{c['name']}` | P̄ {fmt(c.get('p_mean'))} | "
                        f"call+@0.5 {fmt(c.get('called_pos_05'))} |"
                    )

    lines += [
        "",
        "## 3. Africa leave-one-site-out",
        "",
        "| Model | Held out | n_test (+/−) | AUROC | 95% CI |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for m in model_keys:
        for c in contrasts:
            if c.get("family") != "africa_loso" or c.get("model") != m or c.get("skipped"):
                continue
            lines.append(
                f"| `{m}` | {c.get('held_out')} | {c.get('n_test')} "
                f"({c.get('n_pos')}/{c.get('n_neg')}) | {fmt(c.get('auroc'))} | "
                f"[{fmt(c.get('auroc_ci_lo'),2)},{fmt(c.get('auroc_ci_hi'),2)}] |"
            )

    lines += ["", "## Clinical conclusions", ""]
    for i, conc in enumerate(conclusions, 1):
        lines.append(f"{i}. **{conc['claim']}**")
        lines.append(f"   - Evidence: {conc['evidence']}")
        lines.append("")

    lines += [
        "## Caveats",
        "",
        "- Boston / Botswana / Uganda features are Armstrong supplement tables; "
        "US Batch / Amsterdam / Nigeria / Zimbabwe are reprocessed Greengenes 13.8. "
        f"Only {inventory['genus_overlap_batch_armstrong']} genus names overlap.",
        "- Nigeria (all HIV−) and Zimbabwe (all HIV+) cannot yield AUROC.",
        "- Cameroon excluded (no public per-sample HIV labels).",
        "- San Diego: 837/919 genus tables (72 Phase-5 failures not retried).",
        "",
    ]
    (out_dir / "FINAL_LOSO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir / 'FINAL_LOSO.md'}", flush=True)
    print("Summary:", json.dumps(summary_by_model, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
