# ARC Proof Search + TRM 2026 Source

Offline source bundle for an ARC Prize 2026 ARC-AGI-2 Kaggle notebook.

The entry uses two independent attempts:

1. A Tiny Recursive Model pretrained checkpoint, adapted to each hidden puzzle
   through augmented demonstration training.
2. An exact program-search candidate from the original proof DSL and the
   MIT-licensed Icecuber enumerator.

`run_entry.py` produces and validates the symbolic submission.
`trm_runtime.py` produces and validates the neural submission.
`merge_submissions.py` preserves the neural first attempt and uses the symbolic
candidate as the second attempt when it is distinct.

## Reproducibility

- Original symbolic development slice: 8/216 outputs in the top two.
- Icecuber development slice: 70/216 outputs in the top two.
- Proof-first ensemble development slice: 71/216 outputs in the top two.
- Untouched ARC-AGI-2 public evaluation rehearsal: 1/120 tasks.
- ARC Prize's independently reproduced TRM result: 6.2% on ARC-AGI-2 public
  evaluation. This is a provenance benchmark for the method/checkpoint family,
  not a claimed score for this unsubmitted 2026 ensemble.

The notebook uses no internet during evaluation and emits exactly two valid
grids for every hidden test input. See `THIRD_PARTY_NOTICES.md` for provenance.

## License

Original entry code is MIT-0. Bundled third-party components retain their MIT
licenses. The separately attached TRM checkpoint dataset is CC0.
