# Independent historical-reference path fix

This directory is a CPU analysis overlay for `run_20261119`. It preserves every live/frozen source file, original database, and existing output. It does not load a model, start/restart a worker, or change the GPU queue.

The frozen report requests `hawk_full/run_20261118/results.sqlite`; the actual historical database is `results.sqlite3`. `report_v2.py` imports the unchanged frozen report under its full `scripts.rres_repair` package name and redirects only that exact historical database request. Native metrics, pairing, bootstrap, latency aggregation, matching rules, and checkpoint selection are unchanged.

## Compatibility checked before scoring

Both databases expose compatible `records` and `attempts` columns. The old payloads contain actual `prompt`, `image_path`, `text`, and `output_token_ids` fields. Across all 24,795 historical Full/HAWK/Rres QA records, dataset/parent/prompt/image_path match the new frozen 8,265-question manifest; text is a string and output IDs are arrays. No field aliases, relaxed identity matching, or migration are needed.

`report_v2.py` repeats schema, count, payload-type and input-identity checks. Preflight does not open `targets_private.json`, import the scorer, or compute benchmark scores. The initial audit was performed while the new worker was still training; it is not a completed result report.

## Commands

Use the CPU analysis environment. No `PYTHONPATH` setup is needed: the wrapper selects this run's executable snapshot when scoring is explicitly requested.

Preflight only, safe while the worker is running:

```bash
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python -B /media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_repair/run_20261119/cpu_analysis_20261120/history_reference_fix/report_v2.py
```

After all five arms finish their official QA and timings, run the complete CPU analysis:

```bash
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python -B /media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_repair/run_20261119/cpu_analysis_20261120/history_reference_fix/report_v2.py --analyze
```

The complete command requires all 41,325 main QA, all 720 fixed-length timing records with their registered dataset/arm/cap counts, four complete training summaries in `trained_freeze.json`, and no active `started` generation attempt. Completeness describes durable inference/training data; an unrelated failure of the worker's own later analysis does not erase complete raw data.

Only when an explicitly partial analysis is wanted:

```bash
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python -B /media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_repair/run_20261119/cpu_analysis_20261120/history_reference_fix/report_v2.py --analyze --allow-partial
```

This permission is not implied by a preflight request. Partial runs are marked in `execution.json` and `PARTIAL_ANALYSIS.txt`; the frozen scorer reports full-arm scores only when its registered denominator is complete. This overlay does not turn a prefix into a complete benchmark result.

## Output and failure records

Each invocation creates a new `invocations/<UTC timestamp>_<PID>/` directory. It writes `preflight.json` and `execution.json` there. Failures retain the exception and traceback in `execution.json`, including a refusal to score incomplete data without explicit partial permission.

When scoring is requested, a local `input_view/` contains symlinks to the original input-only `data`, `training`, and `results.sqlite`. The frozen reporter opens SQLite read-only and reads these inputs; its `analysis/` output directory is an ordinary new directory inside the invocation. The three result files are therefore:

- `input_view/analysis/report.json`
- `input_view/analysis/scores.json`
- `input_view/analysis/report.md`

Nothing is written to the original run's `analysis/`, historical outputs, or source snapshot. Every invocation records the exact frozen report SHA-256. Historical Full/HAWK remain cross-run references, and the retained original limitations still apply.

The only scientific-data correction is the historical database filename. If later preflight discovers a different schema or input mismatch, stop and review it separately; do not weaken the frozen matching checks.

## Executed CPU validation

`validation.json` records successful static parsing, package-relative import, exact-path redirection, and a real incomplete-data refusal. The failed invocation referenced there is an intentional guard test, not a worker failure. No benchmark scoring was executed.

Read-only SQL returned the same 20 gate records and 20 qualified attempts through the real database path and a view containing only its database symlink; SQLite resolved both to the real database filename. A separate disposable CPU fixture additionally verified that a committed row still held in an uncheckpointed 12,392-byte WAL is visible through a database-only symlink. Its fixture and input-view audit remain under `wal_visibility_validation/`.

The run freeze SHA-256 remained `0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7`. Live/frozen source and original results were not edited. These validations establish the read/write plumbing; complete benchmark scoring remains a later explicit CPU invocation.
