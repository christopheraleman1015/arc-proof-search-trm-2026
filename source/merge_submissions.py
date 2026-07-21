#!/usr/bin/env python3
"""Merge TRM intuition with the exact proof-search candidate and validate it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def valid_grid(grid) -> bool:
    return (
        isinstance(grid, list)
        and 1 <= len(grid) <= 30
        and isinstance(grid[0], list)
        and 1 <= len(grid[0]) <= 30
        and all(isinstance(row, list) and len(row) == len(grid[0]) for row in grid)
        and all(type(cell) is int and 0 <= cell <= 9 for row in grid for cell in row)
    )


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--trm", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tasks, trm, proof = load(args.challenge), load(args.trm), load(args.proof)
    if set(trm) != set(tasks) or set(proof) != set(tasks):
        raise ValueError("candidate task IDs do not match the challenge")

    merged = {}
    for task_id, task in tasks.items():
        if len(trm[task_id]) != len(task["test"]) or len(proof[task_id]) != len(task["test"]):
            raise ValueError(f"wrong candidate count for {task_id}")
        merged[task_id] = []
        for trm_row, proof_row in zip(trm[task_id], proof[task_id]):
            neural = trm_row.get("attempt_1")
            symbolic = proof_row.get("attempt_1")
            neural_second = trm_row.get("attempt_2")
            if not valid_grid(neural):
                neural = symbolic
            if not valid_grid(symbolic) or symbolic == neural:
                symbolic = neural_second
            if not valid_grid(neural) or not valid_grid(symbolic):
                raise ValueError(f"no two valid attempts for {task_id}")
            merged[task_id].append({"attempt_1": neural, "attempt_2": symbolic})

    args.output.write_text(json.dumps(merged, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {args.output} with {len(merged)} tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
