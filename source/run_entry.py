"""Offline Kaggle entry point for the ARC Prize 2026 proof-search ensemble."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


COMPETITION_NAMES = (
    "arc-agi-2_test_challenges.json",
    "arc-agi_test_challenges.json",
    "test_challenges.json",
)


def find_challenge_file(input_root: Path) -> Path:
    for name in COMPETITION_NAMES:
        matches = list(input_root.rglob(name))
        if matches:
            return matches[0]
    for path in input_root.rglob("*.json"):
        if "test" not in path.name.lower() or "challenge" not in path.name.lower():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data and all(
            isinstance(task, dict) and "train" in task and "test" in task
            for task in data.values()
        ):
            return path
    raise FileNotFoundError("Could not locate the ARC-AGI-2 test challenge JSON")


def find_source_root(search_roots: list[Path]) -> Path:
    for root in search_roots:
        for path in [root, *root.rglob("arc_proof_search.py")]:
            candidate = path.parent if path.is_file() else path
            if (
                (candidate / "arc_proof_search.py").is_file()
                and (candidate / "third_party" / "icecuber" / "Makefile").is_file()
            ):
                return candidate
    raise FileNotFoundError("Could not locate the attached proof-search source bundle")


def prepare_icecuber_tasks(challenges: dict, directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    total_outputs = 0
    for task_id, task in challenges.items():
        (directory / f"{task_id}.json").write_text(
            json.dumps(task, separators=(",", ":")), encoding="utf-8"
        )
        total_outputs += len(task["test"])
    return total_outputs


def compile_icecuber(ice_root: Path) -> None:
    subprocess.run(
        ["make", "-j", str(max(1, os.cpu_count() or 1))],
        cwd=ice_root,
        check=True,
    )


def run_icecuber(ice_root: Path, sample_directory_name: str, count: int) -> None:
    environment = os.environ.copy()
    environment["ARC_SAMPLE_DIR"] = sample_directory_name
    environment["ARC_EVAL_MODE"] = "1"

    def run_one(index: int) -> tuple[int, int]:
        log_path = ice_root / "output" / f"task_{index}.log"
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                [str(ice_root / "run"), str(index), "2"],
                cwd=ice_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=180,
                check=False,
            )
        return index, result.returncode

    failures = []
    workers = min(8, max(1, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_one, index) for index in range(count)]
        for completed, future in enumerate(as_completed(futures), start=1):
            try:
                index, return_code = future.result()
                if return_code:
                    failures.append(index)
            except (subprocess.TimeoutExpired, OSError):
                failures.append(-1)
            if completed % 25 == 0 or completed == count:
                print(f"Icecuber: {completed}/{count} outputs complete", flush=True)
    if failures:
        print(f"Icecuber failures/timeouts: {len(failures)}; symbolic fallbacks remain active")


def validate_submission(challenges: dict, submission: dict) -> None:
    if set(submission) != set(challenges):
        raise ValueError("Submission task IDs do not match challenge task IDs")
    for task_id, task in challenges.items():
        rows = submission[task_id]
        if len(rows) != len(task["test"]):
            raise ValueError(f"Wrong output count for {task_id}")
        for row in rows:
            if set(row) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"Wrong attempt keys for {task_id}")
            for grid in row.values():
                if not grid or not grid[0] or len(grid) > 30 or len(grid[0]) > 30:
                    raise ValueError(f"Invalid grid shape for {task_id}")
                if any(len(line) != len(grid[0]) for line in grid):
                    raise ValueError(f"Non-rectangular grid for {task_id}")
                if any(not 0 <= cell <= 9 for line in grid for cell in line):
                    raise ValueError(f"Invalid color for {task_id}")


def main() -> None:
    started = time.time()
    kaggle = Path("/kaggle")
    input_root = Path(os.environ.get("ARC_INPUT_ROOT", kaggle / "input"))
    working = Path(os.environ.get("ARC_WORKING_ROOT", kaggle / "working"))
    local_root = Path(__file__).resolve().parent
    source_root = find_source_root([local_root, input_root])
    challenge_path = find_challenge_file(input_root)
    challenges = json.loads(challenge_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(challenges)} tasks from {challenge_path}")

    runtime_root = working / "proof_search_runtime"
    if runtime_root.exists():
        shutil.rmtree(runtime_root)
    shutil.copytree(source_root, runtime_root, ignore=shutil.ignore_patterns(
        ".git", "ARC-AGI-2", "training-sample-*", "*.zip", "__pycache__",
        "store", "obj", "run", "output", "*.out", "*.err"
    ))
    sys.path.insert(0, str(runtime_root))

    ice_root = runtime_root / "third_party" / "icecuber"
    sample_name = "evaluation_arc2026"
    sample_directory = ice_root / "dataset" / sample_name
    output_count = prepare_icecuber_tasks(challenges, sample_directory)
    (ice_root / "output").mkdir(exist_ok=True)
    compile_icecuber(ice_root)
    run_icecuber(ice_root, sample_name, output_count)

    from icecuber_adapter import make_ensemble_submission

    output_path = working / "submission.json"
    submission = make_ensemble_submission(
        challenge_path, ice_root / "output", output_path
    )
    validate_submission(challenges, submission)
    print(f"Wrote and validated {output_path}")
    print(f"Total runtime: {time.time() - started:.1f} seconds")


if __name__ == "__main__":
    main()
