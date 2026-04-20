# Experiments

## Controlled corruption benchmark

Run:

```bash
python scripts/run_corruption_benchmark.py \
  --per-class 15 \
  --output-dir experiments/corruption
```

Outputs:

```text
experiments/corruption/
├── summary.json
└── predictions.csv
```

These results describe only the labelled synthetic-corruption benchmark.

## Real trajectory analysis

Run:

```bash
python scripts/analyze_results.py \
  --input path/to/tau2/results.json \
  --output experiments/real_diagnostics.json \
  --failed-only
```

Do not merge controlled-corruption accuracy with real τ²-bench task success.

## Optional downstream retry study

A future API/local-model run can compare:

```text
baseline first attempt
blind retry
targeted retry using AgentDoctor instruction
```

Useful outcome measures:

- Pass@1 / retry success
- additional tool calls
- repeated-call rate
- token usage
- recovery rate by diagnosed failure type

No such score is claimed unless the benchmark is actually rerun.
