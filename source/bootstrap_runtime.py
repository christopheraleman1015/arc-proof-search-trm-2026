#!/usr/bin/env python3
"""Restore source directories archived by the Kaggle dataset uploader."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


REQUIRED_DIRECTORIES = ("third_party", "wheels")


def restore_archived_directories(root: Path) -> None:
    for name in REQUIRED_DIRECTORIES:
        destination = root / name
        archive = root / f"{name}.zip"
        if not destination.is_dir() and archive.is_file():
            shutil.unpack_archive(archive, destination)
        if not destination.is_dir():
            raise FileNotFoundError(f"missing Kaggle source directory: {destination}")


if __name__ == "__main__":
    restore_archived_directories(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
