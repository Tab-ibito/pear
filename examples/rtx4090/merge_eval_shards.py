#!/usr/bin/env python3
"""Merges evaluation JSONL records from multiple independent 1-GPU shard runs into one unified summary."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(step: int, records: list[dict]) -> dict:
    scores = defaultdict(list)
    for record in records:
        scores[record["data_source"]].append(float(record["score"]))
    all_scores = [float(r["score"]) for r in records]
    return {
        "step": step,
        "episodes": len(records),
        "score": sum(all_scores) / len(all_scores) if all_scores else 0.0,
        "by_data_source": {
            source: {"episodes": len(vals), "score": sum(vals) / len(vals)}
            for source, vals in sorted(scores.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl_files", nargs="+", type=Path, help="Shard eval_<step>.jsonl files to merge")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for merged jsonl and summary")
    parser.add_argument("--step", type=int, default=0, help="Step number in output filenames")
    args = parser.parse_args()

    seen_uids = set()
    records = []
    for path in args.jsonl_files:
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (record.get("data_source"), json.dumps(record.get("extra_fields", {}).get("episode", {}).get("env_args"), sort_keys=True), record.get("uid"))
                if key not in seen_uids:
                    seen_uids.add(key)
                    records.append(record)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged_jsonl = args.out_dir / f"eval_{args.step}.jsonl"
    merged_summary = args.out_dir / f"eval_{args.step}_summary.json"
    with merged_jsonl.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    summary = summarize(args.step, records)
    merged_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
