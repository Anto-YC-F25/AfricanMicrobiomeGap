#!/usr/bin/env python3
"""Emit per-sample summary.json for hiv16s (extends platform summary.schema.json)."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-id", required=True)
    ap.add_argument("--run-id", default=os.environ.get("RUN_ID", "run-001"))
    ap.add_argument("--pipeline-name", default="hiv16s")
    ap.add_argument("--pipeline-version", default="0.1.0")
    ap.add_argument("--genus-tsv", required=True)
    ap.add_argument("--dada-json", required=True)
    ap.add_argument("--fastp-json", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dada = load_json(Path(args.dada_json))
    fastp = load_json(Path(args.fastp_json)) if args.fastp_json else {}

    n_genera = 0
    genus_path = Path(args.genus_tsv)
    if genus_path.is_file():
        with genus_path.open(encoding="utf-8") as fh:
            n_genera = max(0, sum(1 for _ in fh) - 1)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "sample_id": args.sample_id,
        "run_id": args.run_id,
        "status": "success",
        "pipeline": {
            "name": args.pipeline_name,
            "version": args.pipeline_version,
        },
        "refs": {
            "version": os.environ.get("TAX_DB_VERSION")
            or os.environ.get("SILVA_VERSION")
            or dada.get("tax_db")
            or "unset"
        },
        "qc": {
            "fastp": {
                "total_reads": fastp.get("summary", {}).get("before_filtering", {}).get("total_reads"),
                "total_bases": fastp.get("summary", {}).get("before_filtering", {}).get("total_bases"),
            },
            "dada2": {
                "reads_in": dada.get("reads_in"),
                "reads_out": dada.get("reads_out"),
                "n_asv": dada.get("n_asv"),
                "tax_method": dada.get("tax_method"),
                "tax_db": dada.get("tax_db"),
            },
        },
        "metrics": {
            "n_genera": n_genera,
            "top_genus": dada.get("top_genus"),
            "top_genus_rel": dada.get("top_genus_rel"),
            "genus_relab_tsv": "genus_relab.tsv",
            "seqtab_rds": dada.get("seqtab_rds"),
            "asv_taxonomy_tsv": dada.get("asv_taxonomy_tsv"),
            "paired": dada.get("paired"),
        },
        "runtime": {
            "started_at": os.environ.get("PIPELINE_STARTED_AT"),
            "finished_at": now,
            "elapsed_seconds": None,
        },
        "compute": {
            "threads": int(os.environ.get("THREADS", "4")),
            "platform": "local",
        },
        "created_at": now,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] wrote {args.out} genera={n_genera}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
