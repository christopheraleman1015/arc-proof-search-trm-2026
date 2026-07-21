# ARC Proof Search 2026

Reproducible ARC Prize 2026 ARC-AGI-2 entry combining exact program search with
a Tiny Recursive Model test-time training pipeline.

## Current Results

- Symbolic-only development: 8/216 exact outputs (3.70%).
- Icecuber top-two development: 70/216 exact outputs (32.41%).
- Proof-first ensemble development: 71/216 exact outputs (32.87%).
- Untouched ARC-AGI-2 public evaluation rehearsal: 1/120 exact tasks (0.83%).
- The neural component uses the independently verified TRM method/checkpoint
  family. ARC Prize reports 6.2% on ARC-AGI-2 public evaluation for its verified
  TRM reproduction. That score is background provenance, not a claimed score
  for this unsubmitted ensemble.

The low public rehearsal score is kept visible to prevent accidental benchmark
inflation from the easier development set.

## Entry

`submission_bundle` contains the final internet-disabled Kaggle notebook,
source dataset, offline dependency wheels, licenses, and verification script.
The notebook first writes a complete symbolic fallback, then runs four-GPU TRM
adaptation and merges the two independent attempts.

Run `python submission_bundle/verify_bundle.py` to verify the upload artifact.

An actual competition upload requires a Kaggle account that has accepted the
ARC Prize 2026 rules. The placeholder account slug in both metadata files must
be replaced at that point.

## License

Original code is MIT-0. Bundled third-party code retains its MIT license. See
`submission_bundle/source/THIRD_PARTY_NOTICES.md`.
