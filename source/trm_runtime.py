#!/usr/bin/env python3
"""Offline ARC Prize 2026 runner for the MIT Tiny Recursive Model.

The runtime adapts the public TRM training entry point for Kaggle's offline
environment, test-time trains on augmented demonstrations, and emits the
standard two-attempt submission.  The pretrained checkpoint is supplied as a
separate public Kaggle input and is never bundled into this source archive.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


CHALLENGE_NAMES = (
    "arc-agi-2_test_challenges.json",
    "arc-agi_test_challenges.json",
    "test_challenges.json",
)


def find_challenge(input_root: Path) -> Path:
    explicit = os.environ.get("ARC_CHALLENGE_FILE")
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise FileNotFoundError(path)

    for name in CHALLENGE_NAMES:
        matches = sorted(input_root.rglob(name))
        if matches:
            return matches[0]
    for path in sorted(input_root.rglob("*.json")):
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
    raise FileNotFoundError("ARC-AGI-2 test challenge JSON not found")


def find_checkpoint(input_root: Path) -> Path:
    explicit = os.environ.get("TRM_CHECKPOINT")
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise FileNotFoundError(path)

    preferred = ("step_220708", "step_723914")
    for name in preferred:
        matches = sorted(input_root.rglob(name))
        if matches:
            return matches[0]
    matches = sorted(input_root.rglob("step_*"))
    files = [path for path in matches if path.is_file()]
    if files:
        return files[-1]
    raise FileNotFoundError(
        "TRM checkpoint not found. Attach cpmpml/arc-prize-trm-031 or set TRM_CHECKPOINT."
    )


def validate_tasks(path: Path) -> int:
    tasks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("challenge file must contain a non-empty task object")
    for task_id, task in tasks.items():
        if not isinstance(task, dict) or not task.get("train") or not task.get("test"):
            raise ValueError(f"invalid task {task_id}")
    return len(tasks)


def patch_trm_source(source: Path, runtime: Path) -> Path:
    if runtime.exists():
        shutil.rmtree(runtime)
    shutil.copytree(source, runtime, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    entry = runtime / "pretrain.py"
    text = entry.read_text(encoding="utf-8")

    required = {
        "import wandb": "# wandb disabled for the offline competition runtime",
        "from adam_atan2 import AdamATan2": (
            "from adam_atan2_pytorch import AdamAtan2"
        ),
        "AdamATan2(": "AdamAtan2(",
        "AdamAtan2(\n                model.parameters(),\n                lr=0,": (
            "AdamAtan2(\n                model.parameters(),\n                lr=config.lr,"
        ),
        "if config.checkpoint_path is None or wandb.run is None:": (
            "if config.checkpoint_path is None:"
        ),
        "wandb.run.log_code(config.checkpoint_path)": (
            "print(f'Runtime source saved in {config.checkpoint_path}')"
        ),
        "wandb.finish()": "pass",
    }
    for old, new in required.items():
        if old not in text:
            raise RuntimeError(f"TRM patch anchor missing: {old}")
        text = text.replace(old, new)

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("wandb.init("):
            lines.append(f"{line[:len(line) - len(line.lstrip())]}print('offline TRM run')")
        elif stripped.startswith("wandb.log("):
            lines.append(f"{line[:len(line) - len(line.lstrip())]}pass  # wandb log disabled")
        else:
            lines.append(line)
    entry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return entry


def build_dataset(runtime: Path, challenge: Path, data_root: Path, num_aug: int) -> Path:
    raw_root = data_root / "raw"
    dataset_root = data_root / "arc2test"
    raw_root.mkdir(parents=True, exist_ok=True)
    copied = raw_root / "arc-agi_test_challenges.json"
    shutil.copy2(challenge, copied)

    command = [
        sys.executable,
        "-m",
        "dataset.build_arc_dataset",
        "--input-file-prefix",
        str(raw_root / "arc-agi"),
        "--output-dir",
        str(dataset_root),
        "--subsets",
        "test",
        "--test-set-name",
        "test",
        "--num-aug",
        str(num_aug),
    ]
    subprocess.run(command, cwd=runtime, check=True)
    return dataset_root


def training_command(
    entry: Path,
    dataset_root: Path,
    checkpoint: Path,
    output_root: Path,
    epochs: int,
    world_size: int,
) -> list[str]:
    return [
        "torchrun",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={world_size}",
        "--rdzv_backend=c10d",
        "--rdzv_endpoint=localhost:0",
        str(entry),
        "arch=trm",
        f"data_paths=[{dataset_root}]",
        "arch.L_layers=2",
        "arch.H_cycles=4",
        "arch.L_cycles=4",
        "arch.halt_max_steps=10",
        "freeze_weights=False",
        f"+load_checkpoint={checkpoint}",
        f"+checkpoint_path={output_root}",
        f"eval_interval={epochs}",
        f"epochs={epochs}",
        "global_batch_size=128",
        "ema=True",
        "lr_warmup_steps=200",
        "lr=0.0001",
    ]


def validate_submission(path: Path, challenge: Path) -> None:
    tasks = json.loads(challenge.read_text(encoding="utf-8"))
    submission = json.loads(path.read_text(encoding="utf-8"))
    if set(submission) != set(tasks):
        raise ValueError("submission task IDs do not match the challenge")
    for task_id, task in tasks.items():
        rows = submission[task_id]
        if len(rows) != len(task["test"]):
            raise ValueError(f"wrong output count for {task_id}")
        for row in rows:
            if set(row) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"wrong attempt keys for {task_id}")
            for grid in row.values():
                if not isinstance(grid, list) or not grid or not grid[0]:
                    raise ValueError(f"empty grid for {task_id}")
                if len(grid) > 30 or len(grid[0]) > 30:
                    raise ValueError(f"oversized grid for {task_id}")
                if any(len(line) != len(grid[0]) for line in grid):
                    raise ValueError(f"non-rectangular grid for {task_id}")
                if any(type(cell) is not int or not 0 <= cell <= 9 for line in grid for cell in line):
                    raise ValueError(f"invalid color for {task_id}")


def latest_submission(output_root: Path) -> Path:
    matches = list(output_root.rglob("submission.json"))
    if not matches:
        raise FileNotFoundError(f"TRM produced no submission below {output_root}")
    return max(matches, key=lambda path: path.stat().st_mtime_ns)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    kaggle = Path("/kaggle")
    input_root = Path(os.environ.get("ARC_INPUT_ROOT", kaggle / "input"))
    working = Path(os.environ.get("ARC_WORKING_ROOT", kaggle / "working"))
    source_root = Path(__file__).resolve().parent
    trm_source = source_root / "third_party" / "TinyRecursiveModels"
    if not (trm_source / "pretrain.py").is_file():
        raise FileNotFoundError(f"bundled TRM source not found at {trm_source}")

    challenge = find_challenge(input_root)
    checkpoint = find_checkpoint(input_root)
    task_count = validate_tasks(challenge)
    epochs = int(os.environ.get("TRM_EPOCHS", "4000"))
    world_size = int(os.environ.get("TRM_WORLD_SIZE", "4"))
    num_aug = int(os.environ.get("TRM_NUM_AUG", "128"))
    if epochs <= 0 or world_size <= 0 or num_aug <= 0:
        raise ValueError("TRM_EPOCHS, TRM_WORLD_SIZE, and TRM_NUM_AUG must be positive")

    runtime = working / "trm_runtime"
    entry = patch_trm_source(trm_source, runtime)
    print(f"TRM tasks: {task_count}; checkpoint: {checkpoint}")
    if args.dry_run:
        dataset_root = working / "trm_data" / "arc2test"
        command = training_command(
            entry, dataset_root, checkpoint, working / "trm_output", epochs, world_size
        )
        print("DRY RUN:", " ".join(map(str, command)))
        return 0

    data_root = working / "trm_data"
    dataset_root = build_dataset(runtime, challenge, data_root, num_aug)
    output_root = working / "trm_output"
    command = training_command(entry, dataset_root, checkpoint, output_root, epochs, world_size)
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "8")
    subprocess.run(command, cwd=runtime, env=environment, check=True)

    generated = latest_submission(output_root)
    destination = working / "trm_submission.json"
    shutil.copy2(generated, destination)
    validate_submission(destination, challenge)
    print(f"Wrote and validated {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
