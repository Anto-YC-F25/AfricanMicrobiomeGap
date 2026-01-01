#!/usr/bin/env python3
"""Deep multi-model site→site transfer analysis (Scenario A Phase 2+3 + Armstrong).

Models: RandomForest, L1-logistic, HistGradientBoosting, RBF-SVM (probability).
Contrasts: within-US LOSO / CV, US→Africa, within-Africa, EU (Amsterdam),
specificity (Nigeria healthy), geography scores (ZIM PLWH), MSM sensitivity,
bootstrap AUROC CIs, ECE calibration.

    .venv/bin/python experiments/hiv_abundance/scripts/phase3_transfer_deep_eval.py
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
ARM_L = REPO / "experiments" / "hiv_transfer" / "data" / "labels.csv"
ARM_X = REPO / "experiments" / "hiv_transfer" / "data" / "features_genus_rel.csv"
SEED = 20260807
MIN_PREV = 0.10
N_BOOT = 400


class Log1pT(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(np.asarray(X, dtype=float))


class PrevFilter(BaseEstimator, TransformerMixin):
    def __init__(self, min_prev: float = MIN_PREV):
        self.min_prev = min_prev
        self.keep_ = None

    def fit(self, X, y=None):
        prev = (np.asarray(X) > 0).mean(axis=0)
        self.keep_ = prev >= self.min_prev
        if self.keep_.sum() == 0:
            self.keep_ = np.ones(X.shape[1], dtype=bool)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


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


def pipe_svm(seed: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("prev", PrevFilter()),
            ("log", Log1pT()),
            ("scale", StandardScaler()),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=seed,
                ),
            ),
        ]
    )


MODELS = {
    "rf": pipe_rf,
    "l1": pipe_l1,
    "hgb": pipe_hgb,
    "svm": pipe_svm,
}


def load_genus_tsv(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            g = (row.get("genus") or "").strip()
            if not g or g in {"NA", "Unassigned"}:
                continue
            out[g] = out.get(g, 0.0) + float(row["rel_abundance"])
    s = sum(out.values())
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


COUNTRY_ISO = {
    "USA": "USA",
    "Nigeria": "NGA",
    "Zimbabwe": "ZWE",
    "Netherlands": "NLD",
}


def load_batch_dirs(
    run_dirs: list[Path], manifests: list[Path]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # sample_id → first matching genus path across runs
    genus_paths: dict[str, Path] = {}
    for rd in run_dirs:
        if not rd.is_dir():
            continue
        for gp in rd.glob("*/genus_relab.tsv"):
            genus_paths.setdefault(gp.parent.name, gp)

    rows_by_id: dict[str, dict] = {}
    for man in manifests:
        for r in csv.DictReader(man.open(encoding="utf-8")):
            rows_by_id[r["sample_id"]] = r

    feats: dict[str, dict[str, float]] = {}
    meta_rows = []
    for sid, gp in sorted(genus_paths.items()):
        r = rows_by_id.get(sid)
        if not r:
            continue
        feats[sid] = load_genus_tsv(gp)
        meta_rows.append(
            {
                "sample_id": sid,
                "subject_id": r.get("sample_accession") or sid,
                "study_id": r["study_accession"],
                "cohort": r.get("cohort") or r["study_accession"],
                "country_iso3": COUNTRY_ISO.get(r.get("country") or "", r.get("country") or ""),
                "region": r.get("region") or "",
                "hiv": "1" if r["hiv"] == "HIV+" else "0",
                "hiv_phenotype": r["hiv"],
                "sex": (r.get("sex") or "").lower(),
                "msm": (r.get("msm") or "").upper(),
                "role": r.get("role") or "",
                "source": "batch_gg138",
                "notes": r.get("notes") or "",
            }
        )
    meta = pd.DataFrame(meta_rows).set_index("sample_id")
    genera = sorted({g for d in feats.values() for g in d})
    X = pd.DataFrame(0.0, index=meta.index, columns=genera)
    for sid, d in feats.items():
        for g, v in d.items():
            X.loc[sid, g] = v
    return meta, X


def load_armstrong() -> tuple[pd.DataFrame, pd.DataFrame]:
    lab = pd.read_csv(ARM_L).set_index("sample_id")
    X = pd.read_csv(ARM_X).set_index("sample_id")
    lab = lab.loc[X.index].copy()
    lab["role"] = lab["cohort"].map(
        {
            "boston": "us_tables_boston",
            "botswana": "africa_hiv_holdout_bw",
            "uganda_2": "africa_hiv_holdout_ug",
        }
    )
    lab["source"] = "armstrong_tables"
    lab["study_id"] = lab["cohort"].map(
        {"boston": "armstrong_boston", "botswana": "armstrong_botswana", "uganda_2": "armstrong_uganda"}
    )
    lab["msm"] = lab.get("msm", pd.Series(index=lab.index, dtype=object)).fillna("").astype(str)
    drop = [c for c in X.columns if c in {"NA", "Unassigned", "Unknown"}]
    X = X.drop(columns=drop, errors="ignore")
    return lab, X


def align(*Xs: pd.DataFrame) -> list[pd.DataFrame]:
    cols = sorted(set().union(*(set(X.columns) for X in Xs)))
    return [X.reindex(columns=cols, fill_value=0.0) for X in Xs]


def metrics(y, p) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    out = {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "auroc": float("nan"),
        "auprc": float("nan"),
        "brier": float("nan"),
        "p_mean": float(p.mean()) if len(p) else float("nan"),
        "fp_rate_05": float(((p >= 0.5) & (y == 0)).sum() / max((y == 0).sum(), 1)),
    }
    if len(np.unique(y)) >= 2 and len(y) >= 5:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        out["brier"] = float(brier_score_loss(y, p))
    return out


def bootstrap_auroc(y, p, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    if len(np.unique(y)) < 2:
        return {"auroc_ci_lo": float("nan"), "auroc_ci_hi": float("nan")}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], p[idx]
        if len(np.unique(yy)) < 2:
            continue
        vals.append(roc_auc_score(yy, pp))
    if not vals:
        return {"auroc_ci_lo": float("nan"), "auroc_ci_hi": float("nan")}
    return {
        "auroc_ci_lo": float(np.percentile(vals, 2.5)),
        "auroc_ci_hi": float(np.percentile(vals, 97.5)),
    }


def ece_score(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    if len(y) < 10 or len(np.unique(y)) < 2:
        return float("nan")
    try:
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    except ValueError:
        return float("nan")
    # approximate ECE with equal-weight bins from calibration_curve
    return float(np.mean(np.abs(frac_pos - mean_pred)))


def disjoin(Xtr, ytr, Xte):
    """Drop training rows that also appear in the test set.

    Stratified training masks (e.g. non-MSM US) are subsets of pooled masks
    (e.g. all of San Diego), so an unguarded pair trains and tests on the same
    samples and reports a near-perfect AUROC.
    """
    overlap = Xtr.index.intersection(Xte.index)
    if len(overlap) == 0:
        return Xtr, ytr, 0
    keep = ~Xtr.index.isin(overlap)
    return Xtr.loc[keep], np.asarray(ytr)[keep], int(len(overlap))


def eval_transfer(name: str, model: str, builder, Xtr, ytr, Xte, yte) -> dict:
    Xtr, ytr, n_overlap = disjoin(Xtr, ytr, Xte)
    if len(np.unique(ytr)) < 2 or len(ytr) < 15:
        return {
            "name": name,
            "model": model,
            "skipped": True,
            "reason": "train_exhausted_after_disjoining",
            "n_overlap_removed": n_overlap,
        }
    pipe = builder()
    pipe.fit(Xtr.values, ytr)
    p = pipe.predict_proba(Xte.values)[:, 1]
    m = metrics(yte, p)
    m.update(bootstrap_auroc(yte, p))
    m["ece"] = ece_score(yte, p)
    m["name"] = name
    m["model"] = model
    m["n_train"] = int(len(ytr))
    m["n_test"] = int(len(yte))
    m["n_overlap_removed"] = n_overlap
    return m


def oof_cv(name: str, model: str, builder, X, y) -> dict:
    pipe = builder()
    cv = StratifiedKFold(n_splits=min(5, int(np.bincount(y).min())), shuffle=True, random_state=SEED)
    if cv.get_n_splits() < 2:
        return {"name": name, "model": model, "skipped": True, "reason": "too_few_per_class"}
    p = cross_val_predict(pipe, X.values, y, cv=cv, method="predict_proba")[:, 1]
    m = metrics(y, p)
    m.update(bootstrap_auroc(y, p))
    m["ece"] = ece_score(y, p)
    m["name"] = name
    m["model"] = model
    return m


def score_only(name: str, model: str, builder, Xtr, ytr, Xte, yte_dummy) -> dict:
    Xtr, ytr, _ = disjoin(Xtr, ytr, Xte)
    pipe = builder()
    pipe.fit(Xtr.values, ytr)
    p = pipe.predict_proba(Xte.values)[:, 1]
    return {
        "name": name,
        "model": model,
        "n": int(len(p)),
        "n_pos": int(np.asarray(yte_dummy).sum()) if yte_dummy is not None else None,
        "p_mean": float(p.mean()),
        "p_median": float(np.median(p)),
        "fp_rate_05": float((p >= 0.5).mean()),
        "fp_rate_07": float((p >= 0.7).mean()),
        "called_pos_05": float((p >= 0.5).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--models", default="rf,l1,hgb,svm")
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
        ROOT / "data" / "manifests" / "manifest_phase3_scenarioA_combined.csv",
        ROOT / "data" / "manifests" / "manifest_phase4_africa_topup.csv",
        ROOT / "data" / "manifests" / "manifest_phase4_scenarioA_combined.csv",
        ROOT / "data" / "manifests" / "manifest_phase5_sandiego_remainder.csv",
    ]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / "ml_deep_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Batch…", flush=True)
    meta_b, Xb = load_batch_dirs(run_dirs, manifests)
    print(f"  batch n={len(meta_b)} studies={meta_b['study_id'].value_counts().to_dict()}", flush=True)
    print("Loading Armstrong…", flush=True)
    meta_a, Xa = load_armstrong()
    Xb, Xa = align(Xb, Xa)
    meta = pd.concat([meta_b, meta_a], axis=0)
    X = pd.concat([Xb, Xa], axis=0).fillna(0.0)
    cols = sorted(X.columns)
    X = X.reindex(columns=cols, fill_value=0.0)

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
    africa_hiv = bw | ug

    # MSM masks (Batch Aurora/AMS may have msm; Armstrong may encode differently)
    msm_yes = meta["msm"].astype(str).str.upper().isin({"MSM", "1", "TRUE", "YES"})
    # for Boston/Armstrong tables, msm column if present as 0/1
    if "msm" in meta.columns:
        msm_yes = msm_yes | (meta["msm"].astype(str).isin({"1", "1.0"}))

    batch_g = set(Xb.columns[(Xb > 0).any(axis=0)])
    arm_g = set(Xa.columns[(Xa > 0).any(axis=0)])

    inventory = {
        "n_batch": int(len(meta_b)),
        "n_armstrong": int(len(meta_a)),
        "n_total": int(len(meta)),
        "n_genera": int(X.shape[1]),
        "genus_overlap": int(len(batch_g & arm_g)),
        "batch_by_study": meta_b["study_id"].value_counts().to_dict(),
        "batch_by_hiv": meta_b["hiv_phenotype"].value_counts().to_dict(),
        "models": model_keys,
        "phase3_partial": bool((ROOT / "results" / "hiv16s-phase3-scenarioA-001").exists()),
    }

    contrasts: list[dict] = []
    transfer_pairs = [
        ("aurora_to_sd", aurora, sd, "within_us"),
        ("sd_to_aurora", sd, aurora, "within_us"),
        ("us_batch_to_boston", us_batch, boston, "within_us"),
        ("boston_to_us_batch", boston, us_batch, "within_us"),
        ("aurora_to_boston", aurora, boston, "within_us"),
        ("sd_to_boston", sd, boston, "within_us"),
        ("boston_to_aurora", boston, aurora, "within_us"),
        ("boston_to_sd", boston, sd, "within_us"),
        ("us_all_to_botswana", us_all, bw, "us_to_africa"),
        ("us_all_to_uganda", us_all, ug, "us_to_africa"),
        ("us_batch_to_botswana", us_batch, bw, "us_to_africa"),
        ("us_batch_to_uganda", us_batch, ug, "us_to_africa"),
        ("boston_to_botswana", boston, bw, "us_to_africa"),
        ("boston_to_uganda", boston, ug, "us_to_africa"),
        ("botswana_to_uganda", bw, ug, "within_africa"),
        ("uganda_to_botswana", ug, bw, "within_africa"),
        ("us_all_to_amsterdam", us_all, ams, "us_to_europe"),
        ("us_batch_to_amsterdam", us_batch, ams, "us_to_europe"),
        ("us_all_to_ams_msm", us_all, ams & msm_yes, "us_to_europe_strat"),
        ("us_all_to_ams_nonmsm", us_all, ams & ~msm_yes, "us_to_europe_strat"),
        ("amsterdam_to_us_batch", ams, us_batch, "europe_to_us"),
        ("amsterdam_to_botswana", ams, bw, "europe_to_africa"),
        ("amsterdam_to_uganda", ams, ug, "europe_to_africa"),
    ]

    # Full pairwise cohort matrix. The hand-picked pairs above answer the
    # pre-registered questions; the matrix lets a reader see every cell,
    # including the ones that happen to favour us.
    cohort_masks = [
        ("aurora", aurora),
        ("san_diego", sd),
        ("boston", boston),
        ("amsterdam", ams),
        ("botswana", bw),
        ("uganda", ug),
    ]

    for model in model_keys:
        builder = MODELS[model]
        print(f"\n=== model={model} ===", flush=True)

        for tr_name, tr_mask in cohort_masks:
            Xtr, ytr, _ = subset(tr_mask)
            if len(ytr) < 30 or len(np.unique(ytr)) < 2:
                continue
            row = oof_cv(f"matrix_{tr_name}_to_{tr_name}_{model}", model, builder, Xtr, ytr)
            row["family"] = "matrix"
            contrasts.append(row)
            for te_name, te_mask in cohort_masks:
                if te_name == tr_name:
                    continue
                Xte, yte, _ = subset(te_mask)
                if len(yte) < 8 or len(np.unique(yte)) < 2:
                    continue
                row = eval_transfer(
                    f"matrix_{tr_name}_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
                )
                row["family"] = "matrix"
                contrasts.append(row)
            print(f"  matrix row {tr_name} done", flush=True)

        # Within-US CV
        Xtr, ytr, _ = subset(us_batch)
        if len(np.unique(ytr)) == 2 and len(ytr) >= 30:
            contrasts.append(oof_cv(f"us_batch_cv_{model}", model, builder, Xtr, ytr))
            print(f"  us_batch_cv auroc={contrasts[-1].get('auroc')}", flush=True)

        Xtr, ytr, _ = subset(us_all)
        if len(np.unique(ytr)) == 2 and len(ytr) >= 30:
            contrasts.append(oof_cv(f"us_all_cv_{model}", model, builder, Xtr, ytr))

        # Amsterdam is the only non-US cohort with both arms in our own pipeline,
        # so it carries the risk-group stratification that separates an HIV signal
        # from a sexual-behaviour signal.
        for cv_name, cv_mask in [
            ("ams_cv", ams),
            ("ams_msm_cv", ams & msm_yes),
            ("ams_nonmsm_cv", ams & ~msm_yes),
        ]:
            Xtr, ytr, _ = subset(cv_mask)
            if len(ytr) >= 30 and len(np.unique(ytr)) == 2 and np.bincount(ytr).min() >= 5:
                row = oof_cv(f"{cv_name}_{model}", model, builder, Xtr, ytr)
                row["family"] = "within_amsterdam"
                contrasts.append(row)
                print(f"  {cv_name} auroc={row.get('auroc')}", flush=True)

        for name, tr_m, te_m, family in transfer_pairs:
            Xtr, ytr, _ = subset(tr_m)
            Xte, yte, _ = subset(te_m)
            if len(ytr) < 15 or len(yte) < 8 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                contrasts.append(
                    {
                        "name": f"{name}_{model}",
                        "model": model,
                        "family": family,
                        "skipped": True,
                        "n_train": int(len(ytr)),
                        "n_test": int(len(yte)),
                    }
                )
                continue
            row = eval_transfer(f"{name}_{model}", model, builder, Xtr, ytr, Xte, yte)
            row["family"] = family
            contrasts.append(row)
            print(
                f"  {name} AUROC={row['auroc']:.3f} "
                f"[{row.get('auroc_ci_lo', float('nan')):.2f},{row.get('auroc_ci_hi', float('nan')):.2f}] "
                f"n={row['n_test']}",
                flush=True,
            )

        # Specificity / geography scores. Nigeria is all HIV− and Zimbabwe all HIV+,
        # so neither admits an AUROC; we can only ask where the scores land.
        # us_batch and ams share our pipeline with them, so those two training sets
        # carry no cross-pipeline confound.
        for tr_m, tr_lab in [(us_all, "us_all"), (us_batch, "us_batch"), (ams, "amsterdam")]:
            Xtr, ytr, _ = subset(tr_m)
            if len(ytr) < 30 or len(np.unique(ytr)) < 2:
                continue
            for te_m, lab, note in [
                (nga, "nigeria_healthy", "specificity_all_HIV-"),
                (zim, "zimbabwe_plwh", "geography_PLWH_only"),
            ]:
                Xte, yte, _ = subset(te_m)
                if len(Xte) < 5:
                    continue
                sc = score_only(f"{tr_lab}_to_{lab}_{model}", model, builder, Xtr, ytr, Xte, yte)
                sc["note"] = note
                sc["family"] = "specificity" if "nigeria" in lab else "geography"
                contrasts.append(sc)

        # MSM sensitivity: train heterosexual-ish (non-MSM) US if enough labels
        # Use Aurora+AMS msm fields + Boston if coded
        us_msm = us_all & msm_yes
        us_non = us_all & ~msm_yes
        # only meaningful if both classes in each
        for train_name, tr_m, te_name, te_m in [
            ("us_msm", us_msm, "botswana", bw),
            ("us_nonmsm", us_non, "botswana", bw),
            ("us_msm", us_msm, "uganda", ug),
            ("us_nonmsm", us_non, "uganda", ug),
            ("us_msm", us_msm, "us_holdout_sd", sd),
            ("us_nonmsm", us_non, "us_holdout_sd", sd),
        ]:
            Xtr, ytr, _ = subset(tr_m)
            Xte, yte, _ = subset(te_m)
            if len(ytr) < 20 or len(np.unique(ytr)) < 2 or len(yte) < 8:
                contrasts.append(
                    {
                        "name": f"{train_name}_to_{te_name}_{model}",
                        "model": model,
                        "family": "msm_sensitivity",
                        "skipped": True,
                        "n_train": int(len(ytr)),
                        "n_test": int(len(yte)),
                    }
                )
                continue
            row = eval_transfer(
                f"{train_name}_to_{te_name}_{model}", model, builder, Xtr, ytr, Xte, yte
            )
            row["family"] = "msm_sensitivity"
            contrasts.append(row)

    # Summaries across models
    def pick(family: str, model: str | None = None) -> list[dict]:
        out = []
        for c in contrasts:
            if c.get("skipped"):
                continue
            if c.get("family") != family:
                continue
            if model and c.get("model") != model:
                continue
            if "auroc" in c and c["auroc"] == c["auroc"]:
                out.append(c)
        return out

    def mean_auroc(rows: list[dict]) -> float | None:
        vals = [r["auroc"] for r in rows]
        return float(np.mean(vals)) if vals else None

    summary = {"by_model": {}, "headline": {}}
    for model in model_keys:
        within = pick("within_us", model)
        africa = pick("us_to_africa", model)
        # prefer us_all_to_* for africa mean
        africa_pref = [
            r
            for r in africa
            if r["name"].startswith("us_all_to_botswana") or r["name"].startswith("us_all_to_uganda")
        ]
        within_mean = mean_auroc(within)
        africa_mean = mean_auroc(africa_pref) if africa_pref else mean_auroc(africa)
        w_africa = pick("within_africa", model)
        eu = pick("us_to_europe", model)
        nga_rows = [
            c
            for c in contrasts
            if c.get("model") == model and c.get("name", "").startswith("us_all_to_nigeria_healthy")
        ]
        within_ams = pick("within_amsterdam", model)
        ams_pooled = [r for r in within_ams if r["name"].startswith("ams_cv")]
        summary["by_model"][model] = {
            "within_amsterdam_auroc": (ams_pooled[0]["auroc"] if ams_pooled else None),
            "ams_msm_cv_auroc": next(
                (r["auroc"] for r in within_ams if r["name"].startswith("ams_msm_cv")), None
            ),
            "ams_nonmsm_cv_auroc": next(
                (r["auroc"] for r in within_ams if r["name"].startswith("ams_nonmsm_cv")), None
            ),
            "delta_within_minus_europe": (
                float(within_mean - mean_auroc(eu))
                if within_mean is not None and mean_auroc(eu) is not None
                else None
            ),
            "within_us_mean_auroc": within_mean,
            "us_to_africa_mean_auroc": africa_mean,
            "delta_within_minus_africa": (
                float(within_mean - africa_mean)
                if within_mean is not None and africa_mean is not None
                else None
            ),
            "within_africa_mean_auroc": mean_auroc(w_africa),
            "us_to_amsterdam_auroc": mean_auroc(eu),
            "nigeria_fp_05": nga_rows[0].get("fp_rate_05") if nga_rows else None,
            "nigeria_p_mean": nga_rows[0].get("p_mean") if nga_rows else None,
            "n_within_contrasts": len(within),
            "n_africa_contrasts": len(africa_pref) or len(africa),
        }

    # Headline uses RF as primary, L1/HGB/SVM as replication
    rf = summary["by_model"].get("rf", {})
    deltas = [
        summary["by_model"][m].get("delta_within_minus_africa")
        for m in model_keys
        if summary["by_model"][m].get("delta_within_minus_africa") is not None
    ]
    summary["headline"] = {
        "primary_model": "rf",
        "within_us_mean_auroc_rf": rf.get("within_us_mean_auroc"),
        "us_to_africa_mean_auroc_rf": rf.get("us_to_africa_mean_auroc"),
        "delta_rf": rf.get("delta_within_minus_africa"),
        "L1_pass_rf": bool(
            rf.get("within_us_mean_auroc")
            and rf["within_us_mean_auroc"] >= 0.60
            and rf.get("delta_within_minus_africa") is not None
            and rf["delta_within_minus_africa"] >= 0.10
        ),
        "L2_replicates_across_models": bool(
            len(deltas) >= 2 and all(d is not None and d >= 0.10 for d in deltas)
        ),
        "deltas_all_models": {m: summary["by_model"][m].get("delta_within_minus_africa") for m in model_keys},
    }

    results = {
        "inventory": inventory,
        "summary": summary,
        "contrasts": contrasts,
    }
    (out_dir / "deep_transfer.json").write_text(json.dumps(results, indent=2) + "\n")

    # Markdown report
    lines = [
        "# Deep site→site transfer analysis (Scenario A)",
        "",
        f"Batch GG13.8 samples: **{inventory['n_batch']}** · Armstrong tables: **{inventory['n_armstrong']}** · genera: **{inventory['n_genera']}** (name overlap Batch∩Armstrong **{inventory['genus_overlap']}**)",
        "",
        f"Batch by study: `{inventory['batch_by_study']}`",
        "",
        f"Models: **{', '.join(model_keys)}** · seed `{SEED}` · prevalence filter ≥{MIN_PREV} on train only · bootstrap AUROC CIs (n={N_BOOT})",
        "",
        "## Headline (RF primary)",
        "",
        f"- Within-US mean AUROC: **{(rf.get('within_us_mean_auroc') or float('nan')):.3f}**",
        f"- US→Africa mean AUROC (BW+UG): **{(rf.get('us_to_africa_mean_auroc') or float('nan')):.3f}**",
        f"- Δ (within − Africa): **{(rf.get('delta_within_minus_africa') if rf.get('delta_within_minus_africa') is not None else float('nan')):.3f}**",
        f"- L1 gate (within≥0.60 & Δ≥0.10): **{summary['headline']['L1_pass_rf']}**",
        f"- L2 replicate (all models Δ≥0.10): **{summary['headline']['L2_replicates_across_models']}**",
        "",
        "## Per-model summary",
        "",
        "| Model | Within-US mean | Within-AMS | US→AMS | US→Africa | Within-Africa | AMS MSM / non-MSM | NGA FP@0.5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in model_keys:
        s = summary["by_model"][m]

        def fmt(x):
            return f"{x:.3f}" if isinstance(x, float) and x == x else "—"

        lines.append(
            f"| `{m}` | {fmt(s.get('within_us_mean_auroc'))} | {fmt(s.get('within_amsterdam_auroc'))} | "
            f"{fmt(s.get('us_to_amsterdam_auroc'))} | {fmt(s.get('us_to_africa_mean_auroc'))} | "
            f"{fmt(s.get('within_africa_mean_auroc'))} | "
            f"{fmt(s.get('ams_msm_cv_auroc'))} / {fmt(s.get('ams_nonmsm_cv_auroc'))} | "
            f"{fmt(s.get('nigeria_fp_05'))} |"
        )

    lines += [
        "",
        "## Transfer matrix (all models)",
        "",
        "| Contrast | Model | Family | n_test (+/−) | AUROC | 95% CI | ECE |",
        "| --- | --- | --- | ---: | ---: | --- | ---: |",
    ]
    for c in contrasts:
        if c.get("skipped") or "auroc" not in c:
            continue
        if c.get("family") in {"specificity", "geography", "matrix"}:
            continue
        a = c.get("auroc")
        if not (isinstance(a, float) and a == a):
            continue
        lo, hi = c.get("auroc_ci_lo"), c.get("auroc_ci_hi")
        ci = (
            f"[{lo:.2f},{hi:.2f}]"
            if isinstance(lo, float) and lo == lo
            else "—"
        )
        ece = c.get("ece")
        ece_s = f"{ece:.3f}" if isinstance(ece, float) and ece == ece else "—"
        lines.append(
            f"| `{c['name']}` | {c['model']} | {c.get('family','')} | "
            f"{c.get('n_test', c.get('n'))} ({c.get('n_pos')}/{c.get('n_neg')}) | "
            f"{a:.3f} | {ci} | {ece_s} |"
        )

    cohort_order = ["aurora", "san_diego", "boston", "amsterdam", "botswana", "uganda"]
    for model in model_keys:
        cells = {
            (c["name"].split("_to_")[0].replace("matrix_", ""), c["name"].split("_to_")[1].rsplit(f"_{model}", 1)[0]): c.get("auroc")
            for c in contrasts
            if c.get("family") == "matrix" and c.get("model") == model and not c.get("skipped")
        }
        if not cells:
            continue
        lines += [
            "",
            f"## Full transfer matrix — `{model}` (rows train, columns test; diagonal is within-cohort CV)",
            "",
            "| train \\ test | " + " | ".join(cohort_order) + " |",
            "| --- | " + " | ".join(["---:"] * len(cohort_order)) + " |",
        ]
        for tr in cohort_order:
            row = [f"| `{tr}` "]
            for te in cohort_order:
                v = cells.get((tr, te))
                s = f"{v:.3f}" if isinstance(v, float) and v == v else "—"
                if tr == te and s != "—":
                    s = f"**{s}**"
                row.append(f"| {s} ")
            lines.append("".join(row) + "|")

    lines += [
        "",
        "## Specificity / geography scores",
        "",
        "| Contrast | Model | n | P̄(HIV+) | FP/call+ @0.5 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for c in contrasts:
        if c.get("family") not in {"specificity", "geography"}:
            continue
        lines.append(
            f"| `{c['name']}` | {c['model']} | {c.get('n')} | {c.get('p_mean', float('nan')):.3f} | "
            f"{c.get('fp_rate_05', c.get('called_pos_05', float('nan'))):.2f} |"
        )

    lines += [
        "",
        "## How to read this",
        "",
        "1. **Within-cohort rows** (`*_cv`) say whether an HIV± genus signal is learnable at all inside one cohort.",
        "2. **Within-US rows** say whether that signal survives a change of site inside one country.",
        "3. **`us_to_europe` is the decisive control.** Amsterdam is balanced, V4, and processed by *our* pipeline, whereas Boston arrives as a foreign table. If US→Boston (cross-pipeline) beats US→Amsterdam (same-pipeline), pipeline cannot be the explanation for a transfer failure.",
        "4. **`us_to_europe_strat` and `ams_*_cv`** separate an HIV signal from a risk-group signal: if the pooled Amsterdam AUROC exceeds the MSM-only AUROC, part of the pooled signal is sexual-behaviour composition rather than HIV.",
        "5. **Nigeria and Zimbabwe admit no AUROC** because Nigeria is entirely HIV− and Zimbabwe entirely HIV+. They can only show where scores land: a high `FP/call+` on Nigeria means healthy Africans are being called positive.",
        "6. **AUROC below 0.5** is not merely uninformative; it means the ranking is systematically inverted on that target.",
        "",
        "_Caveat: Armstrong Africa/Boston are table-merged into Greengenes genus space; Batch US/ZIM/NGA/AMS are reprocessed. Residual pipeline effects remain, which is why point 3 above matters._",
        "",
        f"Artifacts: `{out_dir / 'deep_transfer.json'}`",
        "",
    ]
    (out_dir / "DEEP_TRANSFER.md").write_text("\n".join(lines))
    print("\n".join(lines[:80]))
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
