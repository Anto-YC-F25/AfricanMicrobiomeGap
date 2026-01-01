#!/usr/bin/env python3
"""Merge genus_relab.tsv tables + labels; train multi-US → Ghana HIV RF AUROC."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_labels(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return {r["sample_id"]: r for r in csv.DictReader(fh)}


def load_genus(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            g = row.get("genus") or row.get("Genus")
            if not g:
                continue
            out[g] = float(row.get("rel_abundance") or 0.0)
    return out


def matrix_from_results(results_dir: Path, labels: dict[str, dict]):
    samples = []
    genera = set()
    tables = {}
    for sid, meta in labels.items():
        p = results_dir / sid / "genus_relab.tsv"
        if not p.exists():
            continue
        tab = load_genus(p)
        if not tab:
            continue
        tables[sid] = tab
        genera.update(tab)
        samples.append(sid)
    genera = sorted(genera)
    X = np.zeros((len(samples), len(genera)), dtype=float)
    y = np.array([1 if labels[s]["hiv"] == "HIV+" else 0 for s in samples])
    study = np.array([labels[s]["study_accession"] for s in samples])
    region = np.array([labels[s]["region"] for s in samples])
    msm = np.array([labels[s].get("msm") or "" for s in samples])
    for i, s in enumerate(samples):
        for j, g in enumerate(genera):
            X[i, j] = tables[s].get(g, 0.0)
    return samples, genera, X, y, study, region, msm


def auroc_safe(y_true, y_score) -> float:
    from sklearn.metrics import roc_auc_score
    if len(set(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def train_eval(X, y, study, region, msm, seed: int = 42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    west = region == "west"
    africa = region == "africa"
    out = {"n_west": int(west.sum()), "n_africa": int(africa.sum()), "n_features": int(X.shape[1])}

    if west.sum() >= 10 and len(set(y[west])) == 2:
        clf = RandomForestClassifier(
            n_estimators=500, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        scores = cross_val_predict(clf, X[west], y[west], cv=cv, method="predict_proba")[:, 1]
        out["west_cv_auroc"] = auroc_safe(y[west], scores)

        clf.fit(X[west], y[west])
        if africa.sum() and len(set(y[africa])) == 2:
            pred = clf.predict_proba(X[africa])[:, 1]
            out["west_to_ghana_auroc"] = auroc_safe(y[africa], pred)

        # leave-one-US-study-out
        loo = {}
        for st in sorted(set(study[west])):
            tr = west & (study != st)
            te = west & (study == st)
            if tr.sum() < 8 or te.sum() < 5 or len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            c = RandomForestClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
            )
            c.fit(X[tr], y[tr])
            loo[st] = auroc_safe(y[te], c.predict_proba(X[te])[:, 1])
        out["leave_one_us_study_out"] = loo

        # MSM sensitivity on western if available
        msm_mask = west & np.array([m in {"MSM", "msm", "Yes", "yes", "1", "TRUE", "True"} for m in msm])
        non = west & np.array([m in {"non-MSM", "No", "no", "0", "FALSE", "False", "MSW"} for m in msm])
        if msm_mask.sum() >= 8 and non.sum() >= 8 and len(set(y[non])) == 2:
            c = RandomForestClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
            )
            c.fit(X[non], y[non])
            if len(set(y[msm_mask])) == 2:
                out["train_nonMSM_test_MSM_auroc"] = auroc_safe(
                    y[msm_mask], c.predict_proba(X[msm_mask])[:, 1]
                )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    labels = load_labels(args.labels)
    samples, genera, X, y, study, region, msm = matrix_from_results(args.results_dir, labels)
    print(f"matrix n={len(samples)} p={len(genera)} pos={int(y.sum())} neg={int((1-y).sum())}")
    metrics = train_eval(X, y, study, region, msm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_samples": len(samples),
        "n_genera": len(genera),
        "samples": samples,
        "metrics": metrics,
        "note": "placeholder_asv taxonomy until SILVA — interpret as pipeline dry-run if tax_method is placeholder",
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    # also write matrix
    mat = args.out.with_suffix(".matrix.csv")
    with mat.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "hiv", "study_accession", "region"] + genera)
        for i, s in enumerate(samples):
            w.writerow([s, "HIV+" if y[i] else "HIV-", study[i], region[i]] + list(X[i]))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
