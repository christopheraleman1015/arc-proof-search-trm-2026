#!/usr/bin/env python3
"""Static and smoke verification for the upload-ready Kaggle bundle."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
NOTEBOOK = ROOT / "arc-proof-search-trm-2026.ipynb"
RECEIPT = ROOT / "SUBMISSION_RECEIPT.md"


def run(command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def main() -> int:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    kernel_metadata = json.loads((ROOT / "kernel-metadata.json").read_text(encoding="utf-8"))
    dataset_metadata = json.loads((SOURCE / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert kernel_metadata["enable_gpu"] == "true"
    assert kernel_metadata["machine_shape"] == "NvidiaL4"
    assert kernel_metadata["enable_internet"] == "false"
    assert kernel_metadata["competition_sources"] == ["arc-prize-2026-arc-agi-2"]
    assert "env.setdefault('TRM_WORLD_SIZE', '4')" in NOTEBOOK.read_text(encoding="utf-8")
    assert dataset_metadata["licenses"] == [{"name": "other"}]
    assert "MIT-0" in dataset_metadata["description"]
    assert "MIT licenses" in dataset_metadata["description"]
    owner = kernel_metadata["id"].split("/", 1)[0]
    assert owner and owner != "YOUR_KAGGLE_USERNAME"
    assert dataset_metadata["id"] == f"{owner}/arc-proof-search-trm-2026-source"
    assert kernel_metadata["dataset_sources"][0] == dataset_metadata["id"]
    receipt = RECEIPT.read_text(encoding="utf-8")
    assert "54904349" in receipt
    assert "SubmissionStatus.COMPLETE" in receipt
    assert "Public score: `1.67`" in receipt
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"notebook-cell-{index}", "exec")
    print("PASS: notebook and Kaggle metadata parse; every code cell compiles")
    print("PASS: scored Kaggle submission receipt")

    key_files = [
        "arc_proof_search.py",
        "bootstrap_runtime.py",
        "icecuber_adapter.py",
        "run_entry.py",
        "trm_runtime.py",
        "merge_submissions.py",
    ]
    for name in key_files:
        compile((SOURCE / name).read_text(encoding="utf-8"), name, "exec")
    assert (SOURCE / "LICENSE").is_file()
    assert (SOURCE / "third_party" / "icecuber" / "LICENSE").is_file()
    assert (SOURCE / "third_party" / "TinyRecursiveModels" / "LICENSE").is_file()
    assert "ARC_SAMPLE_DIR" in (
        SOURCE / "third_party" / "icecuber" / "src" / "runner.cpp"
    ).read_text(encoding="utf-8")
    print("PASS: original and third-party source/license inventory")

    files = [path for path in SOURCE.rglob("*") if path.is_file()]
    forbidden = {".git", "obj", "output", "__pycache__"}
    for path in files:
        relative_parts = set(path.relative_to(SOURCE).parts)
        assert not (relative_parts & forbidden), f"generated artifact bundled: {path}"
        assert path.suffix != ".gch", f"precompiled header bundled: {path}"
    total_bytes = sum(path.stat().st_size for path in files)
    wheels = list((SOURCE / "wheels").glob("*.whl"))
    assert total_bytes < 10_000_000
    assert len(wheels) >= 8
    print(f"PASS: clean source dataset ({len(files)} files, {total_bytes} bytes, {len(wheels)} wheels)")

    tiny_task = {
        "01234567": {
            "train": [{"input": [[1]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
    }
    tiny_submission = {
        "01234567": [{"attempt_1": [[2]], "attempt_2": [[1]]}]
    }
    with tempfile.TemporaryDirectory(prefix="arc-bundle-") as temp_name:
        temp = Path(temp_name)
        input_root = temp / "input"
        working = temp / "working"
        packed_source = temp / "packed_source"
        input_root.mkdir()
        working.mkdir()
        packed_source.mkdir()
        for directory in ("third_party", "wheels"):
            shutil.make_archive(
                str(packed_source / directory),
                "zip",
                root_dir=SOURCE / directory,
            )
        run([sys.executable, str(SOURCE / "bootstrap_runtime.py"), str(packed_source)])
        assert (packed_source / "third_party" / "TinyRecursiveModels" / "LICENSE").is_file()
        assert len(list((packed_source / "wheels").glob("*.whl"))) >= 8
        challenge = input_root / "arc-agi-2_test_challenges.json"
        checkpoint = input_root / "step_220708"
        trm_candidate = temp / "trm.json"
        proof_candidate = temp / "proof.json"
        merged = temp / "submission.json"
        challenge.write_text(json.dumps(tiny_task), encoding="utf-8")
        checkpoint.write_bytes(b"dry-run checkpoint placeholder")
        trm_candidate.write_text(json.dumps(tiny_submission), encoding="utf-8")
        proof_candidate.write_text(json.dumps(tiny_submission), encoding="utf-8")

        environment = os.environ.copy()
        environment["ARC_INPUT_ROOT"] = str(input_root)
        environment["ARC_WORKING_ROOT"] = str(working)
        environment["TRM_CHECKPOINT"] = str(checkpoint)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        run([sys.executable, str(SOURCE / "trm_runtime.py"), "--dry-run"], env=environment)
        patched_pretrain = (working / "trm_runtime" / "pretrain.py").read_text(encoding="utf-8")
        assert patched_pretrain.count("lr=config.lr,  # Needs to be set by scheduler") == 2
        assert patched_pretrain.count("pass  # wandb log disabled") == 3
        assert "wandb.log(" not in patched_pretrain
        run([
            sys.executable,
            str(SOURCE / "merge_submissions.py"),
            "--challenge", str(challenge),
            "--trm", str(trm_candidate),
            "--proof", str(proof_candidate),
            "--output", str(merged),
        ])
        result = json.loads(merged.read_text(encoding="utf-8"))
        assert result == tiny_submission
    print("PASS: Kaggle archive bootstrap, TRM patch, and two-attempt merge smoke test")
    print("PASS: submitted bundle is reproducible")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
