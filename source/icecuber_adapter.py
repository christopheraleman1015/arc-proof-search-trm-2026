"""Adapter and ensemble policy for the MIT-licensed Icecuber ARC solver."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from arc_proof_search import Grid, as_grid, freeze, solve_task, synthesize


def parse_compact_grid(encoded: str) -> Grid:
    rows = [row for row in encoded.strip().split("|") if row]
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"Invalid Icecuber grid: {encoded!r}")
    return as_grid([[int(cell) for cell in row] for row in rows])


def collect_icecuber_answers(
    output_directory: str | Path,
    depth: int = 2,
) -> dict[tuple[str, int], list[tuple[float, Grid]]]:
    answers: dict[tuple[str, int], list[tuple[float, Grid]]] = {}
    pattern = f"answer_*_{depth}.csv"
    for path in Path(output_directory).glob(pattern):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) < 2:
            continue
        task_id, test_index_text = lines[0].rsplit("_", 1)
        key = (task_id, int(test_index_text))
        candidates: list[tuple[float, Grid]] = []
        seen: set[tuple] = set()
        for line in lines[1:]:
            encoded, score_text = line.rsplit(maxsplit=1)
            grid = parse_compact_grid(encoded)
            signature = freeze(grid)
            if signature in seen:
                continue
            seen.add(signature)
            candidates.append((float(score_text), grid))
        candidates.sort(key=lambda item: item[0], reverse=True)
        answers[key] = candidates
    return answers


def choose_ensemble_predictions(
    task_id: str,
    task: dict,
    icecuber_answers: dict[tuple[str, int], list[tuple[float, Grid]]],
) -> tuple[list[dict[str, list[list[int]]]], list[str]]:
    """Use exact local proofs first; otherwise preserve Icecuber's top two."""
    symbolic_candidates = synthesize(task)
    symbolic_predictions, symbolic_explanations = solve_task(
        task, candidates=symbolic_candidates
    )
    has_exact_proof = any(candidate.exact for candidate in symbolic_candidates)
    outputs: list[dict[str, list[list[int]]]] = []
    explanations: list[str] = []

    for test_index, pair in enumerate(task["test"]):
        ranked: list[tuple[str, Grid]] = []
        if has_exact_proof:
            ranked.append((f"symbolic:{symbolic_explanations[0]}", symbolic_predictions[0][test_index]))
        ranked.extend(
            (f"icecuber:{score:.6f}", grid)
            for score, grid in icecuber_answers.get((task_id, test_index), [])
        )
        if not has_exact_proof:
            ranked.extend(
                (f"symbolic:{explanation}", prediction[test_index])
                for explanation, prediction in zip(
                    symbolic_explanations, symbolic_predictions
                )
            )

        selected: list[tuple[str, Grid]] = []
        seen: set[tuple] = set()
        for source, grid in ranked:
            signature = freeze(grid)
            if signature in seen:
                continue
            seen.add(signature)
            selected.append((source, grid))
            if len(selected) == 2:
                break
        while len(selected) < 2:
            selected.append(("fallback:identity", as_grid(pair["input"])))

        outputs.append(
            {
                "attempt_1": selected[0][1].astype(int).tolist(),
                "attempt_2": selected[1][1].astype(int).tolist(),
            }
        )
        explanations.extend([selected[0][0], selected[1][0]])
    return outputs, explanations


def make_ensemble_submission(
    challenge_path: str | Path,
    icecuber_output_directory: str | Path,
    output_path: str | Path = "submission.json",
) -> dict:
    with Path(challenge_path).open("r", encoding="utf-8") as handle:
        challenges = json.load(handle)
    icecuber_answers = collect_icecuber_answers(icecuber_output_directory)
    submission = {
        task_id: choose_ensemble_predictions(task_id, task, icecuber_answers)[0]
        for task_id, task in challenges.items()
    }
    with Path(output_path).open("w", encoding="utf-8") as handle:
        json.dump(submission, handle, separators=(",", ":"))
    return submission


def score_policies(
    task_directory: str | Path,
    icecuber_output_directory: str | Path,
) -> dict[str, dict[str, int | float]]:
    ice_answers = collect_icecuber_answers(icecuber_output_directory)
    policies = {
        "symbolic_top2": [0, 0],
        "icecuber_top2": [0, 0],
        "icecuber1_symbolic1": [0, 0],
        "proof_first_ensemble": [0, 0],
    }
    for path in sorted(Path(task_directory).glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        task_id = path.stem
        symbolic_candidates = synthesize(task)
        symbolic, _ = solve_task(task, candidates=symbolic_candidates)
        ensemble, _ = choose_ensemble_predictions(task_id, task, ice_answers)
        for test_index, pair in enumerate(task["test"]):
            target = as_grid(pair["output"])
            ice = [grid for _, grid in ice_answers.get((task_id, test_index), [])]
            attempts = {
                "symbolic_top2": [prediction[test_index] for prediction in symbolic[:2]],
                "icecuber_top2": ice[:2],
                "icecuber1_symbolic1": ice[:1] + [symbolic[0][test_index]],
                "proof_first_ensemble": [
                    as_grid(ensemble[test_index]["attempt_1"]),
                    as_grid(ensemble[test_index]["attempt_2"]),
                ],
            }
            for policy, grids in attempts.items():
                policies[policy][0] += int(any(np.array_equal(grid, target) for grid in grids))
                policies[policy][1] += 1
    return {
        policy: {
            "correct": values[0],
            "total": values[1],
            "accuracy": values[0] / values[1] if values[1] else 0.0,
        }
        for policy, values in policies.items()
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks")
    parser.add_argument("icecuber_output")
    arguments = parser.parse_args()
    print(json.dumps(score_policies(arguments.tasks, arguments.icecuber_output), indent=2))
