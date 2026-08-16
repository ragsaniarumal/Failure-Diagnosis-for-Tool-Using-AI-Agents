# AgentDoctor - Failure Diagnosis for Tool-Using AI Agents

**Structured failure diagnosis and targeted retry planning for tool-using AI agents**

AgentDoctor asks:

> **When an agent fails a tool-use task, can we identify what went wrong from its trajectory and give the next attempt a more useful retry instruction than "try again"?**

The project is designed around **τ²-bench-style conversational agent trajectories**, but the diagnostic core is standalone and does not require a frontier LLM.

## Motivation

A benchmark score tells us:

```text
task failed
```

but debugging needs something closer to:

```text
tool rejected invalid argument
        ↓
agent repeated same call three times
        ↓
hit step limit
```

Those failures need different recovery behavior.

AgentDoctor converts:

```text
trajectory
+ tool results
+ reward components
+ termination reason
        ↓
structured diagnosis
        ↓
targeted retry plan
```

## Important evaluation detail

For standard outcome-based τ²-bench tasks, a reference `evaluation_criteria.actions` sequence should not automatically be treated as a mandatory checklist.

The benchmark documentation explains that airline, retail and telecom commonly gate reward using final **DB** state and required **COMMUNICATE** information. The reference action trajectory can be replayed to construct the target state, while a different action sequence can still pass if it reaches the equivalent outcome.

AgentDoctor therefore diagnoses:

```text
DB reward = 0
→ final state mismatch
```

rather than:

```text
reference action absent
→ automatically wrong
```

unless **ACTION** explicitly gates the reward.

## Failure taxonomy

The base system detects:

| Failure | Signal |
|---|---|
| `tool_error` | Tool response contains a strong error signal |
| `repeated_tool_loop` | Same tool + arguments repeated at least 3 times |
| `step_limit` | Max-step termination |
| `db_state_mismatch` | DB reward component is zero |
| `no_tool_action_on_db_failure` | DB failed and no tool action was parsed |
| `missing_required_communication` | Communication reward is zero |
| `required_action_missing` | ACTION-gated reward is zero |
| `unsuccessful_user_stop` | User stop + zero final reward |
| `pass` | Available structured checks indicate success |
| `unclassified_failure` | Failure exists but structured evidence is insufficient |

A trajectory can receive multiple labels. One primary diagnosis is selected for retry planning.

## Example

Input:

```text
lookup_record(record_id="R-17")
→ Error: invalid account identifier

lookup_record(record_id="R-17")
→ Error: invalid account identifier

lookup_record(record_id="R-17")
→ Error: invalid account identifier

termination = max_steps
reward = 0
```

Diagnosis:

```text
primary: tool_error

secondary:
- repeated_tool_loop
- step_limit
```

Targeted retry:

```text
Return to the last successful state.
Read the rejected argument from the tool error.
Correct the argument or select the proper tool.
Do not repeat the identical failing tool signature.
```

That is more useful than:

```text
"Try the task again."
```

## Repository layout

```text
.
├── configs/
│   └── default.json
├── docs/
│   ├── methodology.md
│   └── limitations.md
├── experiments/
│   └── README.md
├── scripts/
│   ├── analyze_results.py
│   ├── make_example_results.py
│   └── run_corruption_benchmark.py
├── src/agentdoctor/
│   ├── schema.py
│   ├── adapters.py
│   ├── diagnose.py
│   ├── repair.py
│   ├── corruptions.py
│   ├── benchmark.py
│   └── reporting.py
├── app/
│   └── streamlit_app.py
└── tests/
```

## Installation

```bash
python -m pip install -e ".[dev]"
pytest -q
```

Optional dashboard:

```bash
python -m pip install -e ".[app]"
```

## Quick smoke run

Create synthetic τ²-style results:

```bash
python scripts/make_example_results.py \
  --output examples/results_sample.json
```

Analyze them:

```bash
python scripts/analyze_results.py \
  --input examples/results_sample.json \
  --output examples/diagnostics.json
```

## Controlled diagnostic benchmark

AgentDoctor includes a labelled corruption benchmark so that its failure classifier is measurable.

```bash
python scripts/run_corruption_benchmark.py \
  --per-class 15 \
  --output-dir experiments/corruption
```

It starts from successful synthetic tool trajectories and injects one known pattern from eight classes:

```text
clean pass
tool error
repeated loop
DB mismatch
missing communication
ACTION failure
DB failure with no tool action
step limit
```

The metric is:

```text
top-1 failure diagnosis accuracy
```

This is deliberately described as **synthetic corruption accuracy**, not real τ²-bench diagnostic accuracy.

A 120-example sanity run (15 examples × 8 controlled classes) produced **100% top-1 diagnosis accuracy**. That number is intentionally modest in meaning: the corruptions are generated from the same explicit failure definitions used to test the deterministic rule engine. It verifies implementation consistency, not generalization to natural agent failures. The exact output is stored in `experiments/corruption_sanity_summary.json`.

## Analyze real τ²-bench-style output

Text τ²-bench runs save their simulation data in `results.json`.

Point AgentDoctor at one result file or a directory:

```bash
python scripts/analyze_results.py \
  --input path/to/results.json \
  --output experiments/diagnostics.json \
  --failed-only
```

The adapter extracts common trajectory fields while tolerating several container layouts.

Because benchmark schemas can evolve, inspect a few normalized outputs when moving between τ²-bench versions.

## Targeted repair planning

Every diagnosis is converted into:

```text
objective
ordered repair actions
retry instruction
unsafe assumptions to avoid
```

For example, a communication-only failure tells the next attempt **not** to redo correct DB changes.

A DB mismatch tells it to correct the final state without blindly copying the reference trajectory.

An ACTION failure is treated differently because action matching is actually part of that task's reward gate.

## Optional downstream experiment

The most interesting follow-up is:

```text
failed first attempt
       ↓
 ┌─────┴─────────┐
blind retry   AgentDoctor retry
                   ↓
            failure-specific prompt
```

Then compare:

- retry success rate
- extra tool calls
- repeated-call rate
- recovery by failure type
- token usage

The repository does **not** invent those numbers. They require rerunning the actual agent/model.

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

It shows:

- primary diagnosis
- confidence
- all detected labels
- failed reward components
- supporting evidence
- parsed tool calls
- targeted retry plan

## Why not just ask another LLM to review the trace?

Current τ²-bench already includes an LLM conversation-review workflow.

AgentDoctor's base contribution is different:

```text
deterministic structured signals
+ evaluation-aware taxonomy
+ measurable corruption benchmark
+ reusable retry packet
```

An LLM reviewer can still be added later for failures left as `unclassified_failure`.

## Limitations

- Structured rules cannot detect every semantic policy violation.
- DB mismatch does not reveal the exact wrong field by itself.
- Repeated calls are sometimes legitimate.
- `user_stop` is inherently ambiguous.
- Synthetic corruption accuracy is not real-world diagnostic accuracy.
- Retry plans are recommendations until evaluated by rerunning the agent.

See [`docs/limitations.md`](docs/limitations.md).

## References

- Barres et al. — **τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment**
- τ²-bench public documentation — task evaluation, trajectory review and CLI reference
