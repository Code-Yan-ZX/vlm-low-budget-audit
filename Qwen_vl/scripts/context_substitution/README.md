# Context substitution experiment

The protocol is `docs/context_substitution_prereg.md`. This experiment tests one
fixed input-only selection, native DeepStack/mRoPE, independently updated
low-resolution context, and matched sparse/mixed/zero/wrong-context controls.
It does not train or claim a new SOTA method.

Run from any directory:

```bash
CUDA_VISIBLE_DEVICES=0 bash /media/disk2/YZX/research/EADP/Qwen_vl/scripts/context_substitution/run.sh
```

The default output is `Qwen_vl/outputs/context_substitution/run_20261116/`.
`status.json` records live state. `gates.json` must pass before any formal QA.
`results.sqlite` commits each call. `screen_decision.json` is frozen before
conditional confirmation. `report.md` and `report.json` record results and
limitations. Changing frozen code requires a new run, with the prior attempt
preserved. Deterministic untrained inference has no training-seed replication.
