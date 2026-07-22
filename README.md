# ARC Proof Search + TRM 2026

Open, reproducible ARC Prize 2026 ARC-AGI-2 entry combining a Tiny Recursive
Model with an independent exact program-search attempt.

The notebook is designed for Kaggle's four-L4, internet-disabled evaluation.
It writes a complete symbolic fallback first, adapts TRM to the hidden puzzle
demonstrations, and then emits exactly two validated output grids per test.

## Honest Benchmarks

- Official ARC Prize 2026 ARC-AGI-2 submission: 1.67 public score
  (submission `54904349`, completed July 22, 2026).
- Symbolic-only development: 8/216 exact outputs (3.70%).
- Icecuber top-two development: 70/216 exact outputs (32.41%).
- Proof-first ensemble development: 71/216 exact outputs (32.87%).
- Untouched ARC-AGI-2 public evaluation rehearsal: 1/120 exact tasks (0.83%).
- ARC Prize independently reproduced the TRM method at 6.2% on public
  ARC-AGI-2. This is method provenance, not a claimed score for this ensemble.

## Verify

```text
python verify_bundle.py
```

The verifier checks notebook syntax, metadata, offline wheels, source and
license inventory, the TRM runtime patch, and the final two-attempt merge.

## Kaggle Entry

The submitted notebook is
https://www.kaggle.com/code/christopherdaleman/arc-proof-search-trm-2026 and
the public source dataset is
https://www.kaggle.com/datasets/christopherdaleman/arc-proof-search-trm-2026-source.
See `SUBMISSION_RECEIPT.md` for the scored-entry audit.

Original code is MIT-0. Bundled TRM and Icecuber components retain their MIT
licenses. See `source/THIRD_PARTY_NOTICES.md`.
